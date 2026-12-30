"""Compare the same cached device decision before, during and after CPU competition.

Each loaded run includes a bounded background workload in this parent process.
Only training subprocesses are timed. The external observations, generation of
the shared input, and setup/teardown of competition stay outside each timer.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.compare_device_selection import run, verify
from benchmarks.report import write_json_atomic
from benchmarks.run_profile_reuse import _summary
from forest_p import _cpu_load


COLLECT = (52501, 52502, 52503)
ARMS = ("single", "joint", "cache", "checked")
CASES = ((52510, False, ARMS), (52511, True, ARMS[::-1]),
         (52512, True, ARMS), (52513, False, ARMS[::-1]))
TOLERANCE = 2.e-4


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _case(folder, seed, steps, order, pressure, methods, summary, *, on_result=None):
    work = folder / str(seed)
    work.mkdir()
    args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
            "--fixture", work / "input.pt"]
    run([*args, "--make-fixture"])
    case = dict(seed=seed, steps=steps, pressure=pressure, order=list(order), runs={})
    summary["cases"].append(case)
    reference = None
    for name in order:
        path = work / (name + ".json")
        cache = folder / "cache"
        if name != "collect" and _digest(next(cache.glob("*.json"))) != summary["cache_sha256"]:
            raise ValueError("Measurement cache changed before a held-out run")
        with cpu_competition(workers=summary["workers"]) if pressure else nullcontext(None) as load:
            before = _cpu_load.observe()
            start = load.snapshot() if load else None
            wall = run([*args, *methods[name], "--output", path])
            end = load.snapshot() if load else None
            after = _cpu_load.observe()
        if load and (end["expired"] or end["cpu_s"] <= start["cpu_s"]
                     or any(b <= a for a, b in zip(start["completed"], end["completed"], strict=True))):
            raise ValueError("Background workers did not cover the full measurement")
        result = json.loads(path.read_bytes())
        if reference is None:
            reference = result
            source = sha256(json.dumps(result["source_sha256"], sort_keys=True).encode()).hexdigest()
            case.update(fixture=result["fixture_identity"], source_sha256=source,
                        workload_config=result["workload_config"], optimizer=result["optimizer"])
        delta = verify(reference, result, TOLERANCE)
        row = _summary(result, wall, name, summary["accelerator"], seed, steps, delta)
        row.update(before=before, after=after, competition_start=start, competition_end=end)
        if any(abs(other["loss"] - row["loss"]) > TOLERANCE for other in case["runs"].values()):
            raise ValueError("Validation differs between held-out arms")
        if name == "checked" and (row["source"] not in ("load", "cache") or
                                  row["device_selection"]["plan"]["completed_candidates"]):
            raise ValueError("Expected a guarded read of the existing cache, or a direct decision")
        case["runs"][name] = row
        if name == "collect" and row["device_selection"]["cache_written"]:
            entry, = cache.glob("*.json")
            summary["cache_sha256"] = _digest(entry)
        if name != "collect":
            entry, = cache.glob("*.json")
            if _digest(entry) != summary["cache_sha256"]:
                raise ValueError("Held-out launch modified the original cache")
        load_info = (row["device_selection"] or {}).get("cpu_load", {})
        print(seed, steps, name, row["source"], row["devices"], before["status"], load_info.get("status"),
              after["status"], f'wall={wall:.3f}', f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}',
              flush=True)
        if on_result is None:
            summary["complete"] = seed == CASES[-1][0] and len(case["runs"]) == len(order)
            write_json_atomic(folder / "summary.json", summary, trailing_newline=True)
        else:
            on_result(case, name, row)


def _methods(folder, accelerator):
    auto = ["--mode", "cluster", "--device-policy", "auto", "--selection-cache", folder / "cache"]
    zero = [*auto, "--probe-budget-seconds", 0]
    return dict(single=["--mode", "native", "--devices", accelerator,
                        "--microbatches", 16 if accelerator == "mps" else 32],
                joint=["--mode", "cluster", "--expect-devices", accelerator.split(":")[0] + ",cpu"],
                collect=[*auto, "--check-cpu-load", "--calibrate"], cache=zero,
                checked=[*zero, "--check-cpu-load"])


def measure(folder, accelerator, workers):
    if type(workers) is not int or not 1 <= workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Request at most 6 workers and at most 60% of the host's logical CPUs")
    if _cpu_load.observe()["status"] == "unavailable":
        raise RuntimeError("CPU counters unavailable. Install forest-p[torch,load] and check the host.")
    folder.mkdir(parents=True, exist_ok=False)
    methods = _methods(folder, accelerator)
    summary = dict(accelerator=accelerator, batch=64, cpu_threads=4, precision="float32", workers=workers,
                   tolerance=TOLERANCE, complete=False, cache_sha256=None, cases=[])
    # First successful clear calibration wins, regardless of the chosen device.
    # Preserve unsuccessful collection runs and their full cost in the report.
    for seed in COLLECT:
        _case(folder, seed, 128, ("collect",), False, methods, summary)
        if summary["cache_sha256"] is not None:
            break
        time.sleep(1)
    else:
        raise RuntimeError("No clear calibration. Partial measurements saved.")
    for seed, pressure, order in CASES:
        _case(folder, seed, 512, order, pressure, methods, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for input and output files.")
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--workers", type=int, required=True, help="CPU competition threads, limited to 60%% and 6.")
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator, args.workers)


if __name__ == "__main__":
    main()
