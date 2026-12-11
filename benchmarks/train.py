"""Run from the repository root with an installed forest-p wheel."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

# Keep sibling imports identical for the documented script invocation and module use.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic


REVISION = "370cbcd448eb7daf32f21a6be560b70e0b33c4e3"
CORPUS_URL = f"https://raw.githubusercontent.com/karpathy/char-rnn/{REVISION}/data/tinyshakespeare/input.txt"
CORPUS_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
WARMUP = 25
STEADY_STEPS = 100
EVAL_EVERY = 25
COMPETITORS = ("liger", "transformer-engine", "liger-model", "transformer-engine-model")


def checked_data(raw):
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA:
        raise ValueError("Tiny Shakespeare SHA-256 mismatch; expected " + CORPUS_SHA)
    return raw.decode("utf-8")


def prepare(data):
    if data.exists():
        checked_data(data.read_bytes())
    else:
        with urlopen(CORPUS_URL, timeout=60) as response:
            raw = response.read()
        checked_data(raw)
        data.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=data.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            temporary.write_bytes(raw)
            os.replace(temporary, data)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{data}  sha256={CORPUS_SHA}")


def smoke(args):
    import torch
    from benchmarks.tiny_decoder import WORKLOADS, Corpus, Training

    from benchmarks.devices import select
    from forest_p import backend_info

    device, dtype = select(args.device, args.precision)
    corpus = Corpus(checked_data(args.data.read_bytes()), WORKLOADS[args.workload])
    native = Training(corpus, seed=101, enabled=False, device=device, dtype=dtype)
    initial = torch.nn.utils.parameters_to_vector(native.model.parameters()).detach()
    losses = []
    for _ in range(args.steps):
        loss = native.step().item()
        if not math.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        losses.append(loss)
    checkpoint = io.BytesIO()
    torch.save(dict(model=native.model.state_dict(), optimizer=native.optimizer.state_dict(),
                    generator=native.generator.get_state()), checkpoint)
    on = Training(corpus, seed=101, enabled=True, device=device, dtype=dtype)
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
    for expected in losses:
        torch.testing.assert_close(on.step().item(), expected, rtol=tolerance, atol=tolerance)

    def check_update():
        reference = torch.nn.utils.parameters_to_vector(native.model.parameters()).detach() - initial
        current = torch.nn.utils.parameters_to_vector(on.model.parameters()).detach() - initial
        length = reference.norm().item()
        error = (reference - current).norm().item()
        if not length or not math.isfinite(error) or error > length * (0.18 if dtype == torch.bfloat16 else .01):
            raise RuntimeError(f"optimizer update mismatch: reference norm={length}, error norm={error}")

    check_update()
    checkpoint.seek(0)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    on.model.load_state_dict(saved["model"])
    on.optimizer.load_state_dict(saved["optimizer"])
    on.generator.set_state(saved["generator"])
    torch.testing.assert_close(on.step(), native.step(), rtol=tolerance, atol=tolerance)
    check_update()
    print(json.dumps(dict(workload=args.workload, device=str(device), backend=backend_info(device), dtype=str(dtype), loss=losses,
                          checkpoint_resume="matched", corpus_sha256=CORPUS_SHA)))


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = math.floor(index)
    weight = index - lo
    return ordered[lo] * (1 - weight) + ordered[math.ceil(index)] * weight


def train(session, origin, *, quick):
    import torch
    from benchmarks.devices import sync

    warmup, steady_steps, budget, cadence, latency_steps = schedule(quick, session.config)
    total = budget if quick else session.config.quality_cap or budget
    device = session.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    windows, curve = [], []
    fixed_budget = target_step = target_seconds = warm_seconds = window_start = None
    for step in range(1, total + 1):
        if warmup < step <= warmup + steady_steps and window_start is None:
            sync(device)
            window_start = time.perf_counter()
        session.step()
        evaluate = step % cadence == 0 or step in (budget, total)
        if evaluate or step in (warmup, warmup + steady_steps):
            sync(device)
            now = time.perf_counter()
            if window_start is not None:
                windows.append(now - window_start)
                window_start = None
            if step == warmup:
                warm_seconds = now - origin
        if evaluate:
            loss = session.validation()
            elapsed = time.perf_counter() - origin
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite validation loss at step {step}")
            curve.append(dict(step=step, loss=loss, seconds=elapsed))
            if step == budget:
                fixed_budget = curve[-1]
            if loss <= session.config.target and target_seconds is None:
                target_step = step
                target_seconds = elapsed
            if step >= budget and target_seconds is not None:
                break
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    times_ms = []
    for _ in range(latency_steps):
        sync(device)
        start = time.perf_counter()
        session.step()
        sync(device)
        times_ms.append((time.perf_counter() - start) * 1000)
    return dict(warmup_from_launch_s=warm_seconds, steady_windows_s=windows,
                steady_tokens_s=steady_steps * session.config.batch * session.config.length / sum(windows),
                fixed_budget=fixed_budget, target_step=target_step, target_s=target_seconds, validation=curve,
                latency_after_step=curve[-1]["step"], peak_allocated_bytes=peak_bytes,
                step_ms=times_ms, p50_step_ms=percentile(times_ms, .50), p95_step_ms=percentile(times_ms, .95))


def schedule(quick, config):
    return (2, 4, 6, 6, 3) if quick else (WARMUP, STEADY_STEPS, config.max_steps, EVAL_EVERY, 25)


def worker(args):
    from benchmarks.devices import metadata, profile, select
    from benchmarks.tiny_decoder import WORKLOADS, Corpus, Training, model_source_sha256

    model_sha = model_source_sha256()
    device, dtype = select(args.device, args.precision, require_fast_path=args.enabled)
    if args.competitor and device.type != "cuda":
        raise RuntimeError(f"{args.competitor} comparison requires an NVIDIA CUDA device")
    corpus = Corpus(checked_data(args.data.read_bytes()), WORKLOADS[args.workload])
    session = Training(corpus, seed=args.seed, enabled=args.enabled, device=device, dtype=dtype,
                       compiled=args.engine == "compile", competitor=args.competitor)
    if args.probe:
        if args.competitor:
            from benchmarks.competitors import check_competitor_numerics
            numerical_check = check_competitor_numerics(session.model)
        result = profile(session, args.enabled, args.competitor)
        if args.competitor:
            result["numerical_check"] = numerical_check
    else:
        result = train(session, args.origin, quick=args.quick)
    result.update(workload=args.workload, model_source_sha256=model_sha,
                  parameter_count=sum(p.numel() for p in session.model.parameters()),
                  seed=args.seed, enabled=args.enabled, engine=args.engine, competitor=args.competitor,
                  norm_layout=session.norm_layout,
                  adamw_groups=[dict(fused=bool(group.get("fused")), foreach=group.get("foreach"))
                                for group in session.optimizer.param_groups],
                  metadata=metadata(device), competitor_configuration=session.competitor_info)
    write_json_atomic(args.result, result, trailing_newline=True, indent=2)


def run_worker(args, name, engine, seed, enabled, *, probe=False, competitor=None):
    result = args.output / f"{name}.json"
    with tempfile.TemporaryDirectory(prefix="forest-p-bench-") as cache:
        env = os.environ.copy()
        for variable in ("CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            env[variable] = str(Path(cache) / variable)
        cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", "--data", str(args.data.resolve()),
               "--engine", engine, "--seed", str(seed), "--result", str(result.resolve())]
        cmd.extend(["--device", args.device, "--precision", args.precision, "--workload", args.workload])
        if args.quick:
            cmd.append("--quick")
        if competitor:
            cmd.extend(["--competitor", competitor])
        if enabled:
            cmd.append("--enabled")
        if probe:
            cmd.append("--probe")
        log_path = args.output / f"{name}.log"
        with log_path.open("w") as log:
            print(name, flush=True)
            process = subprocess.run(cmd + ["--origin", str(time.perf_counter())], env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 2048))
                tail = log.read().decode(errors="replace").strip().splitlines()
            detail = tail[-1][:500] if tail else "no worker output"
            raise RuntimeError(f"{name} exited {process.returncode}: {detail} (see {log_path.name})")
    try:
        record = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Could not read training result {result}: {exc}") from exc
    if not isinstance(record, dict):
        raise RuntimeError(f"Training result {result} must be a JSON object")
    if not isinstance(record.get("model_source_sha256"), str):
        raise RuntimeError(f"Training result {result} requires a model_source_sha256 string")
    if not probe:
        throughput = record.get("steady_tokens_s")
        if type(throughput) not in (int, float) or not 0 < throughput <= sys.float_info.max:
            raise RuntimeError(f"Training result {result} requires a positive, finite steady_tokens_s")
    return record


def compare(args):
    import torch
    from benchmarks.devices import metadata, select
    from benchmarks.report import markdown, paired, summarize
    from benchmarks.tiny_decoder import EPS, LR, WORKLOADS, TinyDecoder, model_source_sha256

    device, dtype = select(args.device, args.precision, require_fast_path=True)
    args.device = device.type
    args.precision = "bf16" if dtype == torch.bfloat16 else "fp32"
    config = WORKLOADS[args.workload]
    text = checked_data(args.data.read_bytes())
    with torch.device("meta"):
        model = TinyDecoder(len(set(text)), enabled=False, config=config)
        parameter_count = sum(p.numel() for p in model.parameters())
    args.output.mkdir(parents=True, exist_ok=False)
    engines = list(dict.fromkeys(args.engines))
    competitors = list(dict.fromkeys(args.competitors))
    arms = ["off", "on", *competitors]
    warmup, steady_steps, budget, cadence, latency_steps = schedule(args.quick, config)
    manifest = dict(argv=sys.argv, sha256=CORPUS_SHA, corpus=CORPUS_URL, model_source_sha256=model_source_sha256(),
                    workload=config.name, parameter_count=parameter_count, layers=config.layers, width=config.width,
                    heads=config.heads, ffn=config.ffn, length=config.length,
                    batch=config.batch, split="first 90% train; final 10% validation", eps=EPS,
                    optimizer="fused AdamW" if config.fused_adamw(device, dtype) else "AdamW", lr=LR,
                    precision=args.precision, parameters="FP32", device=device.type, engines=engines, arms=arms,
                    warmup=warmup, steady_steps=steady_steps, evaluate_every=cadence,
                    quick=args.quick, latency_steps=latency_steps, target=config.target, budget_steps=budget,
                    max_steps=budget if args.quick else config.quality_cap or budget, pairs=args.pairs,
                    cache="new compiler caches per process", metadata=metadata(device))
    write_json_atomic(args.output / "manifest.json", manifest, trailing_newline=True, indent=2)
    failures = {}
    groups = {(engine, arm): {} for engine in engines for arm in arms}

    def execute(engine, arm, seed, probe):
        key = f"{engine}/{arm}"
        if key in failures:
            return
        if probe:
            name = f"probe-{engine}-{arm}"
        else:
            name = f"run-{engine}-{seed}-{arm}"
        try:
            result = run_worker(args, name, engine, seed, arm == "on", probe=probe,
                                competitor=arm if arm not in ("off", "on") else None)
            if result["model_source_sha256"] != manifest["model_source_sha256"]:
                raise RuntimeError(f"Model or sampling code changed during the comparison ({name}.json)")
            if not probe:
                groups[engine, arm][seed] = result
        except RuntimeError as exc:
            failures[key] = str(exc)

    for engine in engines:
        for arm in arms:
            execute(engine, arm, 101, True)
    for index in range(args.pairs):
        for engine in (engines if index % 2 == 0 else reversed(engines)):
            for arm in (arms if index % 2 == 0 else reversed(arms)):
                execute(engine, arm, 101 + index, False)
    complete = []
    vendor_results = {}
    for engine in engines:
        native, forest = groups[engine, "off"], groups[engine, "on"]
        if len(native) == len(forest) == args.pairs:
            complete.extend(native.values())
            complete.extend(forest.values())
        for vendor in competitors:
            vendor_runs = groups[engine, vendor]
            if len(vendor_runs) != args.pairs:
                continue
            contrasts = {}
            if len(native) == args.pairs:
                contrasts["competitor_vs_native"] = paired(native, vendor_runs)
            if len(forest) == args.pairs:
                contrasts["forest_vs_competitor"] = paired(vendor_runs, forest)
            vendor_results[f"{engine}/{vendor}"] = dict(runs=list(vendor_runs.values()), paired=contrasts)
    summary = summarize(complete) if complete else dict(absolute={}, paired={}, versus_fastest_observed_native=None)
    summary.update(workload=config.name, device=device.type, quick=args.quick, cpu_native_control=device.type == "cpu",
                   incomplete_modes=failures, competitors=vendor_results)
    write_json_atomic(args.output / "summary.json", summary, trailing_newline=True, indent=2)
    table = markdown(summary)
    if failures:
        table += "\n" + "\n".join(f"- {key} 未完成。{error}" for key, error in failures.items()) + "\n"
    (args.output / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    if failures:
        write_json_atomic(args.output / "failures.json", failures, trailing_newline=True, indent=2)
        raise RuntimeError(f"Incomplete {device.type} comparison; see {args.output / 'failures.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "smoke", "compare", "_worker"):
        part = sub.add_parser(command)
        part.add_argument("--data", type=Path, required=True, help="pinned Tiny Shakespeare input.txt")
        if command != "prepare":
            part.add_argument("--workload", choices=("tiny", "medium"), default="tiny")
            part.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"),
                              default="auto")
            part.add_argument("--precision", choices=("fp32", "bf16", "auto"), default="auto")
        if command in ("compare", "_worker"):
            part.add_argument("--quick", action="store_true", help="short diagnostic schedule")
        if command == "smoke":
            part.add_argument("--steps", type=int, default=2)
        if command == "compare":
            part.add_argument("--output", type=Path, required=True, help="new directory for raw and paired results")
            part.add_argument("--pairs", type=int, default=6)
            part.add_argument("--engines", nargs="+", choices=("eager", "compile"), default=["eager", "compile"])
            part.add_argument("--competitors", nargs="+", choices=COMPETITORS, default=[])
        if command == "_worker":
            part.add_argument("--engine", choices=("eager", "compile"), required=True)
            part.add_argument("--seed", type=int, required=True)
            part.add_argument("--enabled", action="store_true")
            part.add_argument("--competitor", choices=COMPETITORS)
            part.add_argument("--probe", action="store_true")
            part.add_argument("--origin", type=float, required=True)
            part.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data)
    elif args.command == "smoke":
        if args.steps < 1:
            parser.error("--steps must be positive")
        smoke(args)
    elif args.command == "compare":
        if args.pairs < 1:
            parser.error("--pairs must be positive")
        compare(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
