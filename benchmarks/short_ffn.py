"""Compare native and Metal FFN training on inputs from archived TinyDecoder switches."""
import argparse
from array import array
from contextlib import nullcontext
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._matched_routes import MatchedRoutes, checked_steps, operator_implementation_hash
from benchmarks.compare_orchestration import initial_weights_hash
from benchmarks.report import effect


def switches(archive):
    """Resolve each old learner switch and its actual data and dispatch trace."""
    with gzip.open(archive, "rt") as stream:
        rows = [record for record in map(json.loads, stream) if record["kind"] == "run"]
    manifests = {r["run"]["seed"]: r["run"]["variable_batches"] for r in rows
                 if "variable_batches" in r["run"]}
    for record in rows:
        run = record["run"]
        if record["version"] == "old" and run["arm"] == "capture":
            for decision in run["matched"]["attribution"]["decisions"]:
                if decision["changed"] and decision["operator"] == "gelu_mlp" and decision["selected"] == "native":
                    yield run, manifests[run["seed"]], decision


def check_replay_source(package, run):
    implementation = operator_implementation_hash((package / "_torch_ops.py").read_bytes())
    if implementation != run["operator_implementation_sha256"]:
        raise ValueError("Operator implementation or eligibility differs from the archived training")
    for filename, expected in run["package_source_sha256"].items():
        if filename.startswith("_mps") and hashlib.sha256((package / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Kernel differs from archived {filename}")


def capture_layers(run, manifest, decision, text, device):
    import torch
    from benchmarks import tiny_decoder
    from benchmarks._variable_corpus import VariableCorpus
    from benchmarks.tiny_decoder import Training

    step = decision["first_used_step"]
    corpus = VariableCorpus(text, steps=step, seed=run["seed"])
    if corpus.manifest["steps"] != manifest["steps"][:step]:
        raise ValueError("Replay batch plan differs from the archived input prefix")
    session = Training(corpus, seed=run["seed"], device=device, dtype=torch.float32)
    if (initial_weights_hash(session.model) != run["initial_weights_sha256"]
            or tiny_decoder.model_source_sha256() != run["model_source_sha256"]):
        raise ValueError("Replay model or initial weights differ from the archive")
    trace = MatchedRoutes(device, session.optimizer, "dynamic", checked_steps(run), variable_lengths=True)
    layers = []
    original = tiny_decoder.gelu_mlp

    def capture(x, up, down):
        result = original(x, up, down)
        values = [x.detach(), up.detach().clone(), down.detach().clone()]
        layers.append(values)
        # Capture the true cotangent supplied by cross-entropy through the remaining
        # decoder blocks. Weights are cloned before AdamW mutates their storage.
        result.register_hook(lambda grad: values.append(grad.detach()))
        return result

    with trace.instrument():
        for n in range(1, step + 1):
            trace.begin(n)
            with patch.object(tiny_decoder, "gelu_mlp", capture) if n == step else nullcontext():
                session.step()
            trace.end()
            if n in run["external_sync_steps"]:
                torch.mps.synchronize()
    torch.mps.synchronize()
    if corpus.audit_consumed() != corpus.manifest["batches_sha256"]:
        raise ValueError("Actual batches differ from the archived input prefix")
    shape = (session.config.batch, decision["sequence_length"], session.config.width)
    if (len(layers) != session.config.layers or any(len(v) != 4 or v[0].shape != shape for v in layers)
            or [fused for name, fused in trace.calls if name == "gelu_mlp"] != [False] * len(layers)):
        raise ValueError("The archived native selection did not run on all four expected FFNs")
    return [([v.detach().requires_grad_(True) for v in values[:3]], values[3]) for values in layers]


def operator(inputs, fused):
    import torch
    from torch.nn import functional as F

    x, up, down = inputs
    if fused:
        return torch.ops.forest_p.mps_gelu_mlp.default(x, up, down)[0]
    return F.linear(F.gelu(F.linear(x, up)), down)


def validate(layers, *, double_reference):
    import torch
    from forest_p._mps_mlp import supports

    diagnostics = []
    digest = hashlib.sha256()
    outputs = ("output", "dx", "dup", "ddown")
    for inputs, dy in layers:
        if not supports(*inputs):
            raise ValueError("Captured tensors do not support the MPS kernel")
        host = [v.detach().cpu().contiguous() for v in (*inputs, dy)]
        norms = {}
        for name, value in zip(("x", "up", "down", "dy"), host):
            norm = value.double().norm().item()
            if not isfinite(norm) or norm <= 0:
                raise ValueError(f"Missing finite nonzero input for {name}")
            norms[name] = norm
            digest.update(array("f", value.reshape(-1).tolist()).tobytes())

        observed = {}
        for route, fused in (("native", False), ("fused", True)):
            output = operator(inputs, fused)
            outcome = (output.detach(), *torch.autograd.grad(output, inputs, dy))
            observed[route] = [t.cpu().double() for t in outcome]
        if double_reference:
            ref_inputs = [t.double().requires_grad_() for t in host[:3]]
            ref = operator(ref_inputs, False)
            observed["reference"] = [ref.detach(), *torch.autograd.grad(ref, ref_inputs, host[3].double())]
        target = observed.get("reference", observed["native"])
        discrepancies = {}
        for i, name in enumerate(outputs):
            a, b = observed["native"][i], observed["fused"][i]
            norms[name] = target[i].norm().item()
            if not isfinite(norms[name]) or norms[name] <= 0:
                raise ValueError(f"Missing finite nonzero reference for {name}")
            errors = {"max_abs_between_routes": (a-b).abs().max().item()}
            for route in ("native", "fused"):
                value = observed[route][i]
                if value.norm().item() <= 0:
                    raise ValueError(f"Zero {route} tensor for {name}")
                torch.testing.assert_close(value, target[i], rtol=3e-4, atol=2e-5)
                rel = (value-target[i]).norm().item() / norms[name]
                if not isfinite(rel) or rel > 3e-4:
                    raise ValueError(f"{route} relative L2 error for {name}: {rel}")
                errors[route + "_relative_l2"] = rel
            discrepancies[name] = errors
        diagnostics.append(dict(norms=norms, discrepancies=discrepancies))
    return dict(input_weights_and_cotangents_sha256=digest.hexdigest(), layers=diagnostics,
                reference="CPU float64" if double_reference else "MPS native float32")


def bundle(layers, fused, middle=None):
    import torch

    forwards = [operator(values, fused) for values, _ in layers]
    if middle is not None:
        middle.record()
    for output, (values, dy) in reversed(list(zip(forwards, layers))):
        torch.autograd.grad(output, values, dy)


def block(layers, fused, repeats):
    import torch

    start, end = [torch.mps.Event(enable_timing=True) for _ in range(2)]
    torch.mps.synchronize()
    begin = perf_counter()
    start.record()
    for _ in range(repeats):
        bundle(layers, fused)
    end.record()
    torch.mps.synchronize()
    wall_ms = (perf_counter() - begin) * 1000 / repeats
    return dict(wall_ms=wall_ms, device_ms=start.elapsed_time(end) / repeats)


def breakdown(layers, fused):
    import torch

    start, mid, end = [torch.mps.Event(enable_timing=True) for _ in range(3)]
    torch.mps.synchronize()
    start.record()
    bundle(layers, fused, mid)
    end.record()
    torch.mps.synchronize()
    return dict(forward_ms=start.elapsed_time(mid), backward_ms=mid.elapsed_time(end))


def compare(layers, blocks, repeats):
    for _ in range(3):
        for fused in (False, True):
            block(layers, fused, repeats)
    times, diagnostics = [], []
    for pair in range(blocks):
        order = (False, True) if pair % 2 == 0 else (True, False)
        times.append({("fused" if f else "native"): block(layers, f, repeats) for f in order})
    for pair in range(blocks):
        order = (False, True) if pair % 2 == 0 else (True, False)
        diagnostics.append({("fused" if f else "native"): breakdown(layers, f) for f in order})
    stats = {}
    for key, rows in (("wall_ms", times), ("device_ms", times),
                      ("forward_ms", diagnostics), ("backward_ms", diagnostics)):
        ratios = [r["fused"][key] / r["native"][key] for r in rows]
        stats[key] = dict(native=median(r["native"][key] for r in rows), fused=median(r["fused"][key] for r in rows),
                          native_throughput_change=effect(ratios), native_faster=sum(r > 1 for r in ratios))
    return dict(block_pairs=times, breakdown_pairs=diagnostics, summary=stats)


def main():
    import os
    # Disable automatic hooks during trace reconstruction; MatchedRoutes supplies
    # the exact archived route. This environment flag is read at forest_p import.
    os.environ["FOREST_P_STATIC_DISPATCH"] = "1"
    import forest_p
    from benchmarks.devices import metadata, select
    from benchmarks.train import checked_data

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--archive", type=Path, default=Path("docs/measurements/m5-tiny-length-reuse.jsonl.gz"))
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--validate-only", action="store_true", help="Run numerical checks including a CPU FP64 reference")
    cli.add_argument("--pairs", type=int, default=24)
    cli.add_argument("--repeats", type=int, default=6)
    args = cli.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.repeats < 1:
        cli.error("Use an even number of pairs >= 2 and at least one repeat")
    if args.output.exists():
        cli.error("--output already exists")
    device, _ = select("mps", "fp32", require_fast_path=True)
    meta = metadata(device)
    if meta["chip"] != "Apple M5":
        raise RuntimeError("This benchmark reproduces Apple M5 route decisions")
    meta.pop("forest_p_module", None)
    package = Path(forest_p.__file__).parent
    data = args.data.read_bytes()
    text = checked_data(data)
    results = []
    for run, manifest, decision in switches(args.archive):
        if run["corpus_sha256"] != hashlib.sha256(data).hexdigest():
            raise ValueError("Training data differs from archive")
        check_replay_source(package, run)
        layers = capture_layers(run, manifest, decision, text, device)
        result = dict(correctness=validate(layers, double_reference=args.validate_only))
        if not args.validate_only:
            result.update(compare(layers, args.pairs, args.repeats))
        step = decision["first_used_step"]
        result.update(seed=run["seed"], decision=decision, batch=manifest["steps"][step-1],
                      initial_weights_sha256=run["initial_weights_sha256"], archived_routes_sha256=run["matched"]["route_sha256"])
        results.append(result)
        print(run["seed"], result.get("summary", {}).get("wall_ms", "numerics checked"), flush=True)
    if not results:
        raise ValueError("No recorded GELU MLP switches to native found")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(dict(metadata=meta, pairs=args.pairs, repeats=args.repeats,
                       archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(), results=results,
                       time_unit="ms for four FFNs with full dx, dup, ddown",
                       interval="within-case paired block bootstrap"), out, allow_nan=False)


if __name__ == "__main__":
    main()
