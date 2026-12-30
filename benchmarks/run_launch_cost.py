"""Compare single-device, joint, zero-budget, cold and cached TinyDecoder jobs.

Use a fresh installed interpreter with the torch extra. Only summary.json is
intended for sharing. All child processes read the same prepared bytecode.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_calibration_agreement import _stored
from benchmarks.run_load_agreement import _count
from benchmarks.run_probe_budget import TOLERANCE, _feedback, _flags as _fixed_flags, _phases
from benchmarks.run_probe_history import _baseline, _cache_feedback, _prepare
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "tiny-launch-cost-v1"
BUDGET = 60.
ENTRIES = ("legacy", "light", "console", "console", "light", "legacy")
SHORT = ("torch", "single", "cpu", "joint", "manual", "zero", "collect")
LONG = ("single", "joint", "zero", "fresh", "cache", "torch", "cpu")
CASES = ((54501, 64, SHORT), (54502, 64, SHORT[::-1]),
         (54511, 1024, LONG), (54512, 1024, LONG[::-1]))
PHASES = ("interpreter", "imports", "configuration", "dispatch", "initialization", "training",
          "before_validation", "validation", "before_publication", "publication", "exit")


def prepare_entries(folder):
    if sys.pycache_prefix is not None or "PYTHONPYCACHEPREFIX" in os.environ:
        raise ValueError("Start without a custom bytecode prefix")
    exe = "forest-p-prepare-imports" + (".exe" if os.name == "nt" else "")
    entries = dict(legacy=[sys.executable, "-B", "-m", "forest_p.prepare_imports"],
                   light=[sys.executable, "-B", "-m", "forest_p_prepare"],
                   console=[str(Path(sysconfig.get_path("scripts")) / exe)])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    receipts = []
    for i, method in enumerate(ENTRIES):
        target = folder / f"imports-{i}"
        args = [*entries[method], "--output", str(target)]
        start = time.perf_counter()
        raw = subprocess.check_output(args, env=env)
        wall = time.perf_counter() - start
        receipt = json.loads(raw)
        files = list(target.rglob("*.pyc"))
        if len(files) != receipt["files"] or sum(f.stat().st_size for f in files) != receipt["bytes"]:
            raise ValueError("Bytecode accounting mismatch")
        print("prepare", method, f"{wall:.3f}", receipt, flush=True)
        receipts.append(dict(method=method, wall_s=wall, receipt=receipt))
    return receipts


def _options(work, method, accelerator, frozen):
    if method in ("single", "joint", "cpu", "torch"):
        label = "torch-" + accelerator if method == "torch" else method
        return _fixed_flags(work, accelerator, label), None
    if method == "cache":
        return _prepare(work, method, 1024, *frozen)
    private = work / method
    private.mkdir()
    for key in ("cache", "history"):
        (private / key).mkdir()
    args = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", private / "history",
            "--selection-cache", private / "cache", "--guard-probe-budget", "--probe-budget-seconds",
            BUDGET if method in ("fresh", "collect") else 0.]
    if method == "collect":
        args.append("--calibrate")
    if method == "manual":
        args.extend(["--fixed-ranks", 0])
    return args, None


def _startup(start, wall, parent, worker, selection):
    times = [start, parent["script_start"], parent["imports_end"], parent["launch_start"], worker["worker_start"],
             worker["training_start"], worker["training_end"], worker["validation_start"], worker["validation_end"],
             worker["publication_start"], parent["launcher_end"], start + wall]
    pieces = dict(zip(PHASES, (b - a for a, b in zip(times, times[1:])), strict=True))
    pieces["dispatch"] -= selection
    pieces["selection"] = selection
    if not all(math.isfinite(t) and t >= 0 for t in pieces.values()):
        raise ValueError("Inconsistent startup timings")
    return pieces


def _manual(row, private):
    decision = row["device_selection"]
    row["cache_count"] = len(list((private / "cache").glob("*.json")))
    row["history_count"] = _count(private / "history")
    row["cache"] = None
    row["stored"] = _stored(private / "history", 1, decision["history_key"])
    if row["source"] != "manual" or decision["selected_ranks"] != [0] or row["cache_count"]:
        raise ValueError("Pinned single-device launch was overridden")


def measure(folder, accelerator):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipts = prepare_entries(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=receipts, prepared_index=1,
                complete=False, cases=[], baselines=[])
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str((folder / "imports-1").absolute()))
    frozen = {}

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in CASES:
        work = folder / str(seed)
        work.mkdir()
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"], env=env)
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method + ".json")
            flags, snapshot = _options(work, method, accelerator, frozen.get(seed - 10))
            command = [*args, *flags, "--trace-phases", "--trace-startup", "--output", dest]
            start = time.perf_counter()
            run(command, env=env)
            wall = time.perf_counter() - start
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            label = "single" if method in ("torch", "cpu") else method
            row = _summary(result, wall, label, "cpu" if method == "cpu" else accelerator, seed, steps, delta)
            case["runs"][method] = row
            try:
                row["forest_p_operators_enabled_in_training"] = result["forest_p_operators_enabled_in_training"]
                row["phases_s"] = _phases(result["phase_clock"], start, wall, row["training_s"])
                row["startup_s"] = _startup(start, wall, _load(Path(str(dest) + ".startup.json")),
                                           result["phase_clock"], row["selection_s"])
                if row["device_selection"] is not None:
                    row["history_write"] = result["history_write"]
                    if method == "cache":
                        row["snapshot"] = snapshot
                        _cache_feedback(row, work / method, frozen[seed-10][1])
                    elif method == "manual":
                        _manual(row, work / method)
                    else:
                        _feedback(row, work / method)
                    if method == "collect":
                        baseline = _baseline(work / method, row)
                        data["baselines"].append(baseline)
                        frozen[seed] = work / method, row, baseline
                if any(abs(r["loss"] - row["loss"]) > TOLERANCE for r in case["runs"].values()):
                    raise ValueError("Pairwise validation failed")
            finally:
                save()
            print(seed, steps, method, row["source"], row["devices"], f'wall={wall:.3f}',
                  f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
    data["complete"] = True
    save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
