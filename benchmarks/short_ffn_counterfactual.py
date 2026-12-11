"""Fork each historical switched update and change only its four GELU MLP routes."""

import argparse
from copy import copy, deepcopy
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from statistics import geometric_mean, median
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._matched_routes import MatchedRoutes, checked_steps, digest
from benchmarks.compare_orchestration import MAX_VALIDATION_LOSS_DIFFERENCE, initial_weights_hash
from benchmarks.report import effect
from benchmarks.short_ffn import check_replay_source, switches


def restore(source, target):
    # A live model.state_dict() aliases source storage. load_state_dict copies
    # model weights, but AdamW's same-device moment tensors must be cloned.
    target.model.load_state_dict(source.model.state_dict())
    target.optimizer.load_state_dict(deepcopy(source.optimizer.state_dict()))


def make_plan(run, manifest, decision):
    rows = checked_steps(run)
    altered = list(rows)
    first = decision["first_used_step"]
    width = decision["sequence_length"]
    visits = []
    for step in range(first, len(rows) + 1):
        if manifest["steps"][step - 1]["sequence_length"] != width:
            continue
        calls = rows[step - 1]["calls"]
        if [choice for name, choice in calls if name == "gelu_mlp"] != [False] * run["layers"]:
            raise ValueError("This switch did not retain the native MLP throughout its remaining visits")
        modified = [[name, True if name == "gelu_mlp" else choice] for name, choice in calls]
        altered[step - 1] = dict(rows[step - 1], calls=modified)
        visits.append(step)
    if not visits or visits[0] != first:
        raise ValueError("Archived first switch use does not match the batch stream")
    return rows, altered, visits


def train_step(session, trace, step):
    trace.begin(step)
    loss = session.step()
    trace.end()
    if trace.calls != trace.plan[step - 1]["calls"]:
        raise RuntimeError(f"Route divergence on step {step}")
    return loss


def timed_fork(reference, fork, plan, step, batch_hash):
    import torch
    from benchmarks._variable_corpus import _ids_hash

    restore(reference, fork)
    fork.corpus.consumed = step - 1
    fork.corpus._used = []
    trace = MatchedRoutes(fork.device, fork.optimizer, "dynamic", plan, variable_lengths=True)
    with trace.instrument():
        torch.mps.synchronize()
        start = perf_counter()
        loss = train_step(fork, trace, step)
        torch.mps.synchronize()
        elapsed = perf_counter() - start
    if _ids_hash(fork.corpus._used[0]) != batch_hash or not all(e.query() for e in trace.events):
        raise RuntimeError("Forked batch or GPU-event audit failed")
    if not isfinite(loss.item()):
        raise RuntimeError(f"Nonfinite loss at step {step}")
    return elapsed


def losses(session):
    from benchmarks._variable_validation import heldout_speech_loss

    for block in session.model.blocks:
        block.enabled = False
    result = dict(speech=heldout_speech_loss(session, session.corpus), original=session.validation())
    if not all(map(isfinite, result.values())):
        raise RuntimeError(f"Nonfinite validation loss: {result}")
    return result


def run_case(run, manifest, decision, text, device, pairs):
    import torch
    from benchmarks._variable_corpus import VariableCorpus
    from benchmarks.tiny_decoder import Training, model_source_sha256

    seed = run["seed"]
    native, fused, visits = make_plan(run, manifest, decision)
    corpus = VariableCorpus(text, steps=len(native), seed=seed)
    if corpus.manifest != manifest or run["model_source_sha256"] != model_source_sha256():
        raise ValueError("Archived corpus, batches or model source differ")
    reference, fork, suffix = [Training(c, seed=seed, device=device, dtype=torch.float32)
                               for c in (corpus, copy(corpus), copy(corpus))]
    if initial_weights_hash(reference.model) != run["initial_weights_sha256"]:
        raise ValueError("Initial weights differ from the archived training")
    trace = MatchedRoutes(device, reference.optimizer, "dynamic", native, variable_lengths=True)
    cases = []
    with trace.instrument():
        for step in range(1, len(native) + 1):
            if step in visits:
                batch = manifest["steps"][step - 1]
                if step == visits[0]:
                    restore(reference, suffix)
                    suffix.corpus.consumed = corpus.consumed
                    suffix.corpus._used = list(corpus._used)
                    # Warm each real path once on this checkpoint outside timing.
                    for plan in (native, fused):
                        timed_fork(reference, fork, plan, step, batch["batch_sha256"])
                durations = []
                for pair in range(pairs):
                    order = ("native", "fused") if (len(cases) + pair) % 2 == 0 else ("fused", "native")
                    times = {}
                    for name in order:
                        plan = native if name == "native" else fused
                        times[name] = timed_fork(reference, fork, plan, step, batch["batch_sha256"])
                    durations.append(dict(order=order, seconds=times))
                cases.append(dict(step=step, valid_tokens=batch["valid_tokens"],
                                  batch_sha256=batch["batch_sha256"], archived_timing=native[step - 1]["timing"],
                                  pairs=durations))
            train_step(reference, trace, step)
            if step in run["external_sync_steps"]:
                torch.mps.synchronize()
    torch.mps.synchronize()
    audit = trace.report()
    if any(audit[k] != run["matched"][k] for k in ("route_sha256", "timing_sha256")):
        raise RuntimeError("Historical route/timing replay failed")
    # Continue from the shared pre-switch state. Only the MLP route on the
    # selected-width visits differs; every other operator follows history.
    alternate = MatchedRoutes(device, suffix.optimizer, "dynamic", fused, variable_lengths=True)
    with alternate.instrument():
        for step in range(visits[0], len(fused) + 1):
            train_step(suffix, alternate, step)
            if step in run["external_sync_steps"]:
                torch.mps.synchronize()
    torch.mps.synchronize()
    if (not all(e.query() for e in alternate.events)
            or [r["timing"] for r in alternate.steps] != [r["timing"] for r in native[visits[0]-1:]]):
        raise RuntimeError("Counterfactual suffix GPU-event audit failed")
    if corpus.audit_consumed() != suffix.corpus.audit_consumed() or corpus.manifest["batches_sha256"] != run["actual_batches_sha256"]:
        raise RuntimeError("Counterfactual training consumed different batches")
    native_loss, fused_loss = losses(reference), losses(suffix)
    original_losses = {"speech": run["variable_validation_loss"], "original": run["validation_loss"]}
    if any(max(abs(native_loss[k] - fused_loss[k]), abs(native_loss[k] - original_losses[k])) > MAX_VALIDATION_LOSS_DIFFERENCE
           for k in native_loss):
        raise RuntimeError("Counterfactual or historical validation loss exceeds tolerance")

    useful = sum(c["valid_tokens"] for c in cases)
    ratios = [geometric_mean(p["seconds"]["fused"] / p["seconds"]["native"] for p in c["pairs"]) for c in cases]
    measured = {arm: [median(p["seconds"][arm] for p in c["pairs"]) for c in cases] for arm in ("native", "fused")}
    return dict(seed=seed, decision=decision, full_stream_sha256=run["actual_batches_sha256"],
                initial_weights_sha256=run["initial_weights_sha256"], historical_timing_sha256=audit["timing_sha256"],
                historical_route_sha256=audit["route_sha256"], fused_route_sha256=digest([r["calls"] for r in fused]),
                measured_visits=len(visits), valid_tokens=useful, probes=cases,
                median_step_ms={arm:1000 * median(ms) for arm, ms in measured.items()},
                useful_tokens_s={arm:useful / sum(ms) for arm, ms in measured.items()},
                native_over_fused=effect(ratios), faster_native_visits=sum(v > 1 for v in ratios),
                validation=dict(native=native_loss, fused=fused_loss, archived=original_losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=4, help="even number of timing pairs per target update")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be even and at least two")
    if args.output.exists():
        parser.error("--output already exists")
    os.environ["FOREST_P_STATIC_DISPATCH"] = "1"
    import forest_p
    from benchmarks.devices import metadata, select
    from benchmarks.train import checked_data

    device, _ = select("mps", "fp32", require_fast_path=True)
    text = checked_data(args.data.read_bytes())
    root = Path(forest_p.__file__).parent
    result = dict(protocol="Historical per-visit paired replay with identical old in-step timing schedule and extra surrounding synchronizations. "
                  "Intervals resample physical visits within each of the three recorded cases.",
                  archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), pairs=args.pairs,
                  metadata={k:v for k,v in metadata(device).items() if k != "forest_p_module"}, cases=[])
    for run, manifest, decision in switches(args.archive):
        check_replay_source(root, run)
        case = run_case(run, manifest, decision, text, device, args.pairs)
        result["cases"].append(case)
        print(case["seed"], case["measured_visits"], case["native_over_fused"], flush=True)
    if not result["cases"]:
        raise ValueError("Archive contains no old native MLP switches")
    with args.output.open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
