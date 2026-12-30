"""Compare fresh and history-informed probe admission on two held-out jobs.

Only summary.json is intended for sharing. The timed interpreter includes
training, validation, reporting and exit. Input generation, copying the
frozen calibration and checking the evidence are outside each timer.
"""
import argparse
from pathlib import Path
from shutil import copytree
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_calibration_agreement import _cache, _stored
from benchmarks.run_cpu_load import TOLERANCE, _digest as _file_hash
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_load_agreement import _count
from benchmarks.run_probe_budget import _feedback, _flags as _fixed_flags, _phases
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load
from forest_p import _selection_history as history


PROTOCOL = "tiny-probe-history-v1"
REVERSED = "tiny-probe-history-reversed-v1"
BUDGET = 6.
COLLECT_BUDGET = 60.
ARMS = ("single", "cpu", "joint", "cold", "history", "zero", "cache")
CASES = ((54200, 64, ("collect",)), (54201, 128, ARMS), (54202, 384, ARMS[::-1]))
AUTO = ("collect", "cold", "history", "zero", "cache")


def _baseline(private, collected):
    decision = collected["device_selection"]
    key = decision["history_key"]
    directory = private / "history"
    if _stored(directory, 1, key) != collected["stored"]:
        raise ValueError("Changed original calibration record")
    return dict(history_sha256=_file_hash(directory / history._FILE),
                **_cache(private / "cache", key, _profiles(decision)))


def _prepare(work, method, steps, original, collected, baseline):
    private = work / method
    private.mkdir()
    directory, cache = private / "history", private / "cache"
    snapshot = None
    if method in ("collect", "cold"):
        directory.mkdir()
    else:
        copytree(original / "history", directory)
        digest = _file_hash(directory / history._FILE)
        source = collected["device_selection"]
        if digest != baseline["history_sha256"] or _stored(directory, 1, source["history_key"]) != collected["stored"]:
            raise ValueError("Changed calibration history copy")
        snapshot = dict(history_sha256=digest, cache_sha256=None)
    if method == "cache":
        copytree(original / "cache", cache)
        copied = _cache(cache, source["history_key"], _profiles(source))
        if copied != collected["cache"]:
            raise ValueError("Changed calibration cache copy")
        snapshot["cache_sha256"] = copied["cache_sha256"]
    else:
        cache.mkdir()
    budget = COLLECT_BUDGET if method == "collect" else 0. if method in ("zero", "cache") else BUDGET
    flags = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", directory,
             "--selection-cache", cache, "--guard-probe-budget", "--probe-budget-seconds", budget]
    if method == "collect" or (steps == 128 and method in ("cold", "history")):
        flags.append("--calibrate")
    return flags, snapshot


def _cache_feedback(row, private, collected):
    decision = row["device_selection"]
    key = decision["history_key"]
    row["cache_count"] = len(list((private / "cache").glob("*.json")))
    row["history_count"] = _count(private / "history")
    row["cache"] = _cache(private / "cache", key, _profiles(decision))
    stored = row["stored"] = _stored(private / "history", 2, key)
    if (decision["source"] != "cache" or decision["cache_written"] is not False
            or decision["plan"]["completed_candidates"] or row["cache"] != collected["cache"]
            or row["history_write"] != dict(status="recorded", reason="committed", full_calibration=False)
            or stored["calibration_sha256"] is not None or stored["source"] != "cache"
            or stored["steps"] != decision["steps"] or stored["ranks"] != decision["selected_ranks"]):
        raise ValueError("Unexpected feedback or modified cache after cache hit")


def schedule(reverse=False):
    return tuple((seed, steps, order[::-1] if reverse else order) for seed, steps, order in CASES)


def measure(folder, accelerator, *, reverse=False):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = dict(protocol=REVERSED if reverse else PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, collect_budget_seconds=COLLECT_BUDGET,
                complete=False, cases=[])
    original = folder / str(CASES[0][0]) / "collect"
    collected = baseline = None

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in schedule(reverse):
        work = folder / str(seed)
        work.mkdir()
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"])
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method + ".json")
            if method in AUTO:
                flags, snapshot = _prepare(work, method, steps, original, collected, baseline)
            else:
                flags = _fixed_flags(work, accelerator, method)
            command = [*args, *flags, "--trace-phases", "--output", dest]
            started = time.perf_counter()
            wall = run(command)
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            # A cold six-second launch is allowed to stop before all probes finish.
            label = {"cpu": "single", "cold": "guard"}.get(method, method)
            row = _summary(result, wall, label, "cpu" if method == "cpu" else accelerator, seed, steps, delta)
            case["runs"][method] = row
            row["forest_p_operators_enabled_in_training"] = result["forest_p_operators_enabled_in_training"]
            try:
                row["phases_s"] = _phases(result["phase_clock"], started, wall, row["training_s"])
                if row["forest_p_operators_enabled_in_training"] is not True:
                    raise ValueError("Unexpected operator setting")
                if method in AUTO:
                    row["history_write"] = result["history_write"]
                    if snapshot is not None:
                        row["snapshot"] = snapshot
                    decision = row["device_selection"]
                    if collected and decision["history_key"] != collected["device_selection"]["history_key"]:
                        raise ValueError("Workload or device pool changed after calibration")
                    if method == "cache":
                        _cache_feedback(row, work / method, collected)
                    else:
                        _feedback(row, work / method, previous=int(snapshot is not None))
                    if method == "collect":
                        if decision["plan"]["completed_candidates"] != 3:
                            raise ValueError("Incomplete collection")
                        collected = row
                        data["baseline"] = baseline = _baseline(original, collected)
                    elif method == "zero" and decision["plan"]["completed_candidates"]:
                        raise ValueError("Unexpected probe with zero seconds")
                if _baseline(original, collected) != baseline:
                    raise ValueError("Original calibration snapshot changed")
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
    parser.add_argument("--reverse", action="store_true", help="Reverse each held-out arm order with new calibration.")
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator, reverse=args.reverse)


if __name__ == "__main__":
    main()
