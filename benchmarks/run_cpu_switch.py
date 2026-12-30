"""Test a real joint-device cache under CPU competition with a fixed collection cap.

Use --collect-only to stop before the held-out launches. --resume accepts
only the same finished, untouched collection; it never reruns a failed job.
With no qualifying cache the study ends as no_switch after three calibrations.
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_cpu_load import ARMS, TOLERANCE, _case, _digest as _file_hash, _methods
from benchmarks.summarize_qwen_trials import _load
from forest_p import _cpu_load
from forest_p._device_selection import AutoDevices, _score
from forest_p._experiment_context import context_key

PROTOCOL = "tiny-cpu-switch-v1"
COLLECT = (53801, 53802, 53803)
BUDGETS = (320, 512, 768)
CASES = ((53810, True, ARMS), (53811, True, ARMS[::-1]), (53812, False, ARMS))
CORPUS = Path(".training/tiny-shakespeare.txt")


def _context():
    return context_key(PROTOCOL, _digest([_file_hash(CORPUS), *(
        _file_hash(Path(__file__).with_name(name)) for name in ("hybrid_decoder_scaling.py", "tiny_decoder.py"))]))


def _profiles(decision):
    return [{k: c[k] for k in ("ranks", "step_seconds", "setup_seconds")} for c in decision["candidates"]]


def _projections(raw):
    result = []
    for steps in BUDGETS:
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, check_cpu_load=True, probe_budget_seconds=0.)
        decision = _score(policy, raw)
        result.append(dict(steps=steps, selected_ranks=decision["selected_ranks"], reason=decision["reason"],
                           projected_seconds=[p["projected_seconds"] for p in decision["candidates"]],
                           uncertainty_seconds=[p["uncertainty_seconds"] for p in decision["candidates"]]))
    return result


def _candidate(row):
    decision = row["device_selection"]
    load = decision["cpu_load"]
    projections = _projections(_profiles(decision))
    clear = load["status"] == "clear" and load["after_probe"]["status"] == "clear"
    if clear != decision["cache_written"]:
        raise ValueError("Unexpected CPU calibration cache status")
    selected = next((p["steps"] for p in projections if p["selected_ranks"] == [0, 1]), None)
    return dict(clear=clear, projections=projections, steps=selected if clear else None)


def _cache(root, sha, row):
    path, = (root / "cache").glob("*.json")
    entry = _load(path)
    if (_file_hash(path) != sha or entry.get("cpu_load") != "clear-v1"
            or _digest(entry["profiles"]) != _digest(_profiles(row["device_selection"]))):
        raise ValueError("Unexpected calibration cache")
    return entry


def _save(folder, data):
    write_json_atomic(folder / "summary.json", data, trailing_newline=True)


def collect(folder, accelerator, workers):
    """Measure up to three separate checked calibrations and freeze their results."""
    from benchmarks.check_cpu_switch import replay

    folder.mkdir(parents=True, exist_ok=False)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, workers=workers, batch=64,
                precision="float32", cpu_threads=4, tolerance=TOLERANCE, context=_context(),
                complete=False, status="collecting", cases=[], cache_sha256=None, chosen=None)
    for seed in COLLECT:
        root = folder / f"trial-{seed}"
        root.mkdir()
        data["cache_sha256"] = None
        _case(root, seed, 128, ("collect",), False, _methods(root, accelerator), data,
              on_result=lambda *_: _save(folder, data))
        case = data["cases"][-1]
        row = case["runs"]["collect"]
        candidate = _candidate(row)
        case.update(candidate=candidate, cache_sha256=data["cache_sha256"],
                    fixture_sha256=_file_hash(root / str(seed) / "input.pt"))
        if candidate["clear"]:
            _cache(root, case["cache_sha256"], row)
        if candidate["steps"] is not None:
            data["chosen"] = dict(seed=seed, steps=candidate["steps"])
            break
        _save(folder, data)
    data.update(status="ready" if data["chosen"] else "no_switch", complete=data["chosen"] is None)
    data["collection_digest"] = _digest(data)
    replay(data)
    write_json_atomic(folder / "collection.json", data, overwrite=False, trailing_newline=True)
    _save(folder, data)
    print(data["status"], data["chosen"], flush=True)
    return data


def compare(folder, accelerator, workers):
    """Start the second stage once, without modifying the collection receipt."""
    from benchmarks.check_cpu_switch import replay

    data = _load(folder / "summary.json")
    if (data["status"] != "ready" or data["accelerator"] != accelerator or data["workers"] != workers
            or data["context"] != _context() or _digest(data) != _digest(_load(folder / "collection.json"))):
        raise ValueError("Resume requires the original environment and an untouched ready collection")
    replay(data)
    seed, steps = data["chosen"]["seed"], data["chosen"]["steps"]
    root = folder / f"trial-{seed}"
    for case in data["cases"]:
        trial = folder / f"trial-{case['seed']}"
        if _file_hash(trial / str(case["seed"]) / "input.pt") != case["fixture_sha256"]:
            raise ValueError("Calibration input changed")
        if case["cache_sha256"]:
            _cache(trial, case["cache_sha256"], case["runs"]["collect"])
    row = data["cases"][-1]["runs"]["collect"]

    def verify():
        entry = _cache(root, data["cache_sha256"], row)
        if not 0 <= time.time() - entry["time"] <= 3600:
            raise ValueError("Calibration cache expired or clock changed")
        return _digest(dict(cpu_load=entry["cpu_load"], profiles=entry["profiles"]))

    cache_profile = verify()
    data.update(status="comparing")
    _save(folder, data)

    def record(case, name, result):
        result.update(cache_sha256=data["cache_sha256"], profile_sha256=verify())
        if result["profile_sha256"] != cache_profile:
            raise ValueError("Calibration measurements changed")
        _save(folder, data)

    for index, pressure, order in CASES:
        verify()
        _case(root, index, steps, order, pressure, _methods(root, accelerator), data, on_result=record)
    data.update(complete=True, status="compared")
    result = replay(data)
    _save(folder, data)
    print(data["status"], result["busy_switches"], "busy switches", flush=True)
    return data


def measure(folder, accelerator, workers, *, collect_only=False, resume=False):
    if type(workers) is not int or not 1 <= workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Request at most 6 workers and at most 60% of logical CPUs")
    if accelerator not in ("mps", "cuda:0") or (collect_only and resume):
        raise ValueError("Invalid accelerator or stage")
    if _cpu_load.observe()["status"] == "unavailable":
        raise RuntimeError("CPU counters unavailable. Install forest-p[torch,load] and check the host.")
    if not resume:
        data = collect(folder, accelerator, workers)
        if collect_only or data["complete"]:
            return data
    return compare(folder, accelerator, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--collect-only", action="store_true")
    stage.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator, args.workers, collect_only=args.collect_only, resume=args.resume)


if __name__ == "__main__":
    main()
