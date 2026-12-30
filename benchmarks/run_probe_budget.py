"""Compare two six-second probe policies with fixed training and a zero-second control.

Only summary.json is intended for sharing. Keep the generated input, raw
reports, private SQLite histories and cache directories on this machine.
Each timer covers one training interpreter through exit. Preparing fixtures,
creating empty directories and checking the resulting evidence are not timed.
"""
import argparse
import math
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_calibration_agreement import _cache, _stored
from benchmarks.run_cpu_load import TOLERANCE, _methods
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_load_agreement import _count
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "tiny-probe-budget-v1"
BUDGET = 6.
ARMS = ("torch-mps", "torch-cpu", "single", "cpu", "joint", "legacy", "guard", "zero")
CASES = ((54101, 128, ARMS), (54102, 128, ARMS[::-1]))
AUTO = ("legacy", "guard", "zero")


def cases(accelerator):
    return tuple((seed, steps, tuple(f"torch-{accelerator}" if m == "torch-mps" else m for m in order))
                 for seed, steps, order in CASES)


def _flags(work, accelerator, method):
    fixed = _methods(work, accelerator)
    if method in ("single", "joint"):
        return fixed[method]
    if method == f"torch-{accelerator}":
        return [*fixed["single"], "--native-operators"]
    if method in ("cpu", "torch-cpu"):
        flags = ["--mode", "native", "--devices", "cpu", "--microbatches", 8]
        return flags if method == "cpu" else [*flags, "--native-operators"]
    if method not in AUTO:
        raise ValueError("Unknown probe budget arm")
    private = work / method
    cache, history = private / "cache", private / "history"
    private.mkdir()
    cache.mkdir()
    history.mkdir()
    flags = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", history, "--selection-cache", cache,
             "--probe-budget-seconds", 0 if method == "zero" else BUDGET]
    if method != "zero":
        flags.append("--calibrate")
    if method != "legacy":
        flags.append("--guard-probe-budget")
    return flags


def _phases(clock, start, wall, training):
    # All workers and this parent are on one host. Never archive clock origins.
    points = [start, clock["training_start"], clock["training_end"], clock["validation_start"],
              clock["validation_end"], clock["publication_start"], start + wall]
    names = ("before_training", "training", "before_validation", "validation",
             "before_publication", "publication_and_exit")
    phases = {name: points[i+1] - points[i] for i, name in enumerate(names)}
    if (any(not math.isfinite(v) or v < 0 for v in phases.values())
            or not math.isclose(phases["training"], training, abs_tol=1.e-8, rel_tol=0.)
            or not math.isclose(sum(phases.values()), wall, abs_tol=1.e-8, rel_tol=0.)):
        raise ValueError("Inconsistent single-host timing phases")
    return phases


def _feedback(row, private, *, previous=0):
    decision = row["device_selection"]
    cache, history = private / "cache", private / "history"
    row["cache_count"] = len(list(cache.glob("*.json")))
    row["history_count"] = _count(history)
    measured = decision["source"] == "measured"
    if (decision["source"] not in ("budget", "measured") or decision["cache_written"] is not measured
            or row["cache_count"] != int(measured) or row["history_count"] != previous + 1
            or row["history_write"] != dict(status="recorded", reason="committed", full_calibration=measured)):
        raise ValueError("Unexpected source, cache, history count or write receipt after fresh launch")
    key = decision["history_key"]
    stored = row["stored"] = _stored(history, previous + 1, key)
    profiles = _profiles(decision) if measured else None
    row["cache"] = _cache(cache, key, profiles) if measured else None
    trial = _digest(dict(seconds=row["selection_s"], candidates=profiles)) if measured else None
    if (stored["calibration_sha256"] != trial or stored["source"] != decision["source"]
            or stored["steps"] != decision["steps"] or stored["ranks"] != decision["selected_ranks"]):
        raise ValueError("Stored training feedback differs from its launch")


def measure(folder, accelerator):
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, complete=False, cases=[])
    return _measure(folder, data, cases(accelerator), AUTO, _flags, run)


def _measure(folder, data, schedule, automatic, command_flags, runner):
    """Time independent fresh launches against identical inputs and fixed controls."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    accelerator = data["accelerator"]

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in schedule:
        work = folder / str(seed)
        work.mkdir()
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        runner([*args, "--make-fixture"])
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method.replace(":", "-") + ".json")
            flags = command_flags(work, accelerator, method)
            command = [*args, *flags, "--trace-phases", "--output", dest]
            started = time.perf_counter()
            wall = runner(command)
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            label = "single" if method == "cpu" or method.startswith("torch-") else method
            fixed_device = "cpu" if method in ("cpu", "torch-cpu") else accelerator
            row = _summary(result, wall, label, fixed_device, seed, steps, delta)
            case["runs"][method] = row
            enabled = result["forest_p_operators_enabled_in_training"]
            row["forest_p_operators_enabled_in_training"] = enabled
            try:
                row["phases_s"] = _phases(result["phase_clock"], started, wall, row["training_s"])
                if type(enabled) is not bool or enabled == method.startswith("torch-"):
                    raise ValueError("Unexpected operator setting")
                if method in automatic:
                    row["history_write"] = result["history_write"]
                    _feedback(row, work / method)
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
