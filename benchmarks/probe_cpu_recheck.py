"""Observe three consecutive host loads and replay a bounded recheck offline.

The first two observations are available to the candidate. The last is
reserved for comparison only. No timing store is read or updated.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _integer, _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


BUDGET = .18
PROTOCOL = "cpu-recheck-v1"
# Hold the same workers across consecutive samples where possible. Include
# changes before and after the second sample. Alternate the order by round.
CASES = ((0, 0, 0), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5), (6, 6, 6),
         (3, 0, 0), (4, 6, 6), (6, 0, 0), (0, 6, 6), (3, 0, 6), (4, 6, 0))
ORDER = (CASES + CASES[::-1]) * 3


def _side(report):
    """Only a single, unopposed vote can reach four of six on a recheck."""
    if report["status"] != "uncertain":
        return None
    low = min(report["busy_fractions"]) <= .35
    high = max(report["busy_fractions"]) >= .55
    if low == high:
        return None
    return "clear" if low else "busy"


def _decision(first, second, elapsed, *, strict):
    # Callers validate both raw reports, including the derived states.
    if first["status"] != "uncertain" or strict and not _side(first):
        return first["status"], False
    if (elapsed > BUDGET or first["logical_cpus"] != second["logical_cpus"]
            or second["status"] not in ("clear", "busy")):
        return "uncertain", True
    if strict:
        side = _side(first)
        votes = second["busy_fractions"]
        unanimous = max(votes) <= .35 if side == "clear" else min(votes) >= .55
        if not unanimous:
            return "uncertain", True
    return second["status"], True


def _blocks(case):
    return [(workers, len(list(values))) for workers, values in groupby(case)]


def _collect(case, observe):
    blocks = []
    for workers, count in _blocks(case):
        with cpu_competition(workers, limit_seconds=3) if workers else nullcontext() as load:
            start = load.snapshot() if workers else None
            samples = []
            for _ in range(count):
                tick = perf_counter()
                report = observe()
                elapsed = perf_counter() - tick
                samples.append(dict(load=report, wall_s=elapsed))
            end = load.snapshot() if workers else None
        blocks.append(dict(workers=workers, start=start, end=end, samples=samples))
    return blocks


def collect():
    import psutil
    cpus = os.cpu_count() or 0
    _require(cpus >= 10, "Six competing workers require at least ten logical CPUs")
    with _offline_package(_PACKAGE):
        from forest_p._cpu_load import observe
        start = perf_counter()
        records = [_collect(case, observe) for case in ORDER]
        return dict(protocol=PROTOCOL, logical_cpus=cpus, psutil=psutil.__version__,
                    records=records, total_s=perf_counter() - start)


def _checked(blocks, case, cpus):
    from benchmarks.check_cpu_load import _progress
    from forest_p import _cpu_load
    samples = []
    for block, (workers, count) in zip(blocks, _blocks(case), strict=True):
        _integer(block["workers"], "workers", 0)
        _require(block["workers"] == workers and len(block["samples"]) == count, "Wrong pressure schedule")
        elapsed = 0.
        for item in block["samples"]:
            load, wall = item["load"], item["wall_s"]
            _number(wall, "sampling time", positive=True)
            _require(_cpu_load.validate(load) and load["logical_cpus"] in (0, cpus)
                     and wall >= load["seconds"], "Invalid observation or excluded elapsed time")
            elapsed += wall
            samples.append(item)
        if workers:
            _progress(block["start"], block["end"], elapsed, workers)
        else:
            _require(block["start"] is block["end"] is None, "Unexpected background competition")
    return samples


def _score(trials, *, strict):
    costs, results = [], Counter()
    for a, b, held in trials:
        state, attempted = _decision(a["load"], b["load"], b["wall_s"], strict=strict)
        if not attempted:
            continue
        costs.append(b["wall_s"])
        if state == "uncertain":
            results["abstained"] += 1
            continue
        reference = held["load"]["status"]
        outcome = ("same" if state == reference else "opposite" if reference in ("clear", "busy")
                   else "unresolved")
        results[outcome] += 1
    return dict(attempts=len(costs), extra_seconds=sum(costs, 0.), over_budget=sum(t > BUDGET for t in costs),
                max_seconds=max(costs, default=None), **{key: results[key] for key in
                ("abstained", "same", "opposite", "unresolved")})


def _summarize(trials):
    return dict(trials=len(trials), initial=dict(Counter(t[0]["load"]["status"] for t in trials)),
                latest=_score(trials, strict=False), guarded=_score(trials, strict=True))


def audit_schedule(data):
    """Locate possible *first* probes, without repurposing later execution samples."""
    from benchmarks.check_qwen_scheduling import replay as verify
    verify(data)
    candidates, times, conflicts = {}, [], []
    for row in data["records"]:
        loads = row["execution"]["history"]["cpu_load"]
        if row["plan"] is not None:
            loads = dict(plan=row["plan"]["history"]["cpu_load"], **loads)
        label = row["label"]
        for where, reading in loads.items():
            times.append(reading["seconds"])
            side = _side(reading)
            if where in ("plan", "before") and side:
                candidates[label + "/" + where] = side
        a, b = loads["before"], loads["after"]
        if {a["status"], b["status"]} == {"clear", "busy"}:
            conflicts.append(label)
    return dict(samples=len(times), seconds=sum(times), median_seconds=median(times),
                opposite_endpoints=conflicts, possible_rechecks=candidates)


def replay(data):
    try:
        cpus = data["logical_cpus"]
        _integer(cpus, "logical CPUs", 10)
        _number(data["total_s"], "study duration", positive=True)
        _require(data["protocol"] == PROTOCOL and type(data["psutil"]) is str and data["psutil"],
                 "Unknown protocol or missing dependency version")
        with _offline_package(_PACKAGE):
            trials = [_checked(blocks, case, cpus) for blocks, case in zip(data["records"], ORDER, strict=True)]
        times = [sample["wall_s"] for trial in trials for sample in trial]
        _require(data["total_s"] >= sum(times), "Missing sampling time")
        return dict(total_s=data["total_s"], median_sample_s=median(times), budget_s=BUDGET,
                    all=_summarize(trials),
                    fixed=_summarize([t for t, c in zip(trials, ORDER) if len(set(c)) == 1]),
                    changing=_summarize([t for t, c in zip(trials, ORDER) if len(set(c)) > 1]))
    except (TypeError, KeyError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError("Invalid CPU probe data") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path, help="Run all cases locally and write a new file")
    mode.add_argument("--scheduling", type=Path, help="Audit an existing Qwen scheduling archive without resampling")
    mode.add_argument("--input", type=Path, default=Path(__file__).with_name("cpu-recheck-m5.json"))
    args = p.parse_args(argv)
    try:
        if args.collect and os.path.lexists(args.collect):
            raise ValueError("Use a new output file")
        data = collect() if args.collect else _load(args.scheduling or args.input)
        result = audit_schedule(data) if args.scheduling else replay(data)
        if args.collect:
            write_json_atomic(args.collect, data, overwrite=False, trailing_newline=True)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
