"""Replay the TinyDecoder CPU competition study without sampling the local machine."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_profile_reuse import CONFIG, GROUPS, _metrics, _same
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.run_cpu_load import ARMS, CASES, COLLECT, TOLERANCE
from benchmarks.summarize_qwen_trials import _load
from forest_p import _cpu_load
from forest_p._cluster_membership import ClusterMembership, ClusterRank
from forest_p._device_selection import AutoDevices, _load_fallback, _probe_plan, _score, _validated


def _observation(report, cpus):
    _require(_cpu_load.validate(report), "Invalid CPU load observation")
    if report["logical_cpus"]:
        cpus.add(report["logical_cpus"])
    return report["status"]


def _progress(start, end, wall, workers):
    """Check two thread snapshots enclosing a complete measured interval."""
    _integer(workers, "competition worker count")
    _number(wall, "wall time", positive=True)
    _require(workers <= 6, "Too many competition workers")
    for sample in (start, end):
        _require(isinstance(sample, dict)
                 and sample.keys() == {"workers", "elapsed_s", "cpu_s", "completed", "expired"},
                 "Invalid competition snapshot")
        _integer(sample["workers"], "workers")
        _number(sample["elapsed_s"], "competition duration", positive=True)
        _number(sample["cpu_s"], "competition CPU time")
        _require(sample["workers"] == workers and sample["expired"] is False and sample["elapsed_s"] <= 180,
                 "Wrong worker count or expired competition")
        counts = sample["completed"]
        _require(type(counts) is list and len(counts) == workers, "Incomplete worker counts")
        for count in counts:
            _integer(count, "completed hashes")
        # CPU clocks may be quantized to one OS timer tick per worker.
        _require(sample["cpu_s"] <= workers * (sample["elapsed_s"] + .02), "Impossible thread CPU time")
    duration = end["elapsed_s"] - start["elapsed_s"]
    cpu = end["cpu_s"] - start["cpu_s"]
    deltas = [b - a for a, b in zip(start["completed"], end["completed"], strict=True)]
    _require(duration > 0 and duration + 1.e-9 >= wall, "Competition does not cover launch")
    _require(0 < cpu <= workers * (duration + .02) and min(deltas) > 0, "Missing worker progress")
    return dict(elapsed_s=duration, cpu_s=cpu, average_cores=cpu / duration, completed=deltas)


def _competition(row, pressure, workers, cpus):
    result = {key: _observation(row[key], cpus) for key in ("before", "after")}
    start, end = row["competition_start"], row["competition_end"]
    if not pressure:
        _require(start is None and end is None, "Unexpected competition in a quiet run")
        return result
    result.update(_progress(start, end, row["wall_s"], workers))
    _require(start["elapsed_s"] >= row["before"]["seconds"], "Competition started after CPU observation")
    return result


def _selection(row, method, accelerator, cached, cpus, load, *, steps=512):
    actual = row["device_selection"]
    if method in ("single", "joint"):
        _require(actual is None and row["source"] is None and row["selection_s"] == 0, "Fixed path selected")
        _same(row["devices"], [accelerator] if method == "single" else [accelerator, "cpu"], "fixed devices")
        return cached

    collect = method == "collect"
    checked = method in ("checked", "collect")
    policy = AutoDevices(lambda: None, 128 if collect else steps, "tiny", repeats=5,
                         max_probe_fraction=None if collect else .25, check_cpu_load=checked,
                         probe_budget_seconds=None if collect else 0.)
    plan = _probe_plan(policy, len(GROUPS))
    plan.update(candidate_count=3, completed_candidates=3 if collect else 0,
                pruned_candidates=0, overrun_seconds=0.)
    observed, elapsed = {}, 0.
    if checked:
        info = actual["cpu_load"]
        host, = info["hosts"]
        load["checked"] = _observation(host, cpus)
        elapsed += host["seconds"]
        observed = dict(status=load["checked"], hosts=[host])
        if collect and load["checked"] == "clear":
            after, = info["after_probe"]["hosts"]
            load["after_probe"] = _observation(after, cpus)
            elapsed += after["seconds"]
            observed["after_probe"] = dict(status=load["after_probe"], hosts=[after])

    if collect:
        raw = [{k: c[k] for k in ("ranks", "setup_seconds", "step_seconds")} for c in actual["candidates"]]
        _validated(raw, GROUPS, policy.repeats)
        elapsed += sum(c["setup_seconds"] + sum(c["step_seconds"]) for c in raw)
        decision, source = _score(policy, raw), "measured"
        if load.get("after_probe") == "clear":
            cached = raw
    elif checked and load["checked"] != "clear":
        ranks = tuple(ClusterRank(i, i, 0, "A", device) for i, device in enumerate((accelerator, "cpu")))
        pool = ClusterMembership(1, 0, ranks)
        decision = dict(selected_ranks=list(_load_fallback(pool, policy, GROUPS, observed)),
                        baseline_rank=None, candidates=[],
                        reason="cpu_" + load["checked"], steps=policy.steps)
        source = "load"
    else:
        decision, source = _score(policy, cached), "cache"
    _require(0 < row["selection_s"] and elapsed <= row["selection_s"] + 1.e-8,
             "Samples or candidate measurements exceed selection time")
    if checked:
        decision["cpu_load"] = observed
    roster = [dict(rank=i, node=0, device=device) for i, device in enumerate((accelerator, "cpu"))]
    action = {"measured": "probe", "cache": "reuse", "load": "direct"}[source]
    decision.update(roster=roster, source=source, plan=plan, cache_written=collect and cached is not None,
                    calibration_seconds=row["selection_s"], action=action)
    _same(actual, decision, f"{method} decision")
    _require(row["source"] == source, "Invalid selection source")
    _same(row["devices"], [roster[i]["device"] for i in decision["selected_ranks"]], "chosen devices")
    return cached


def _summary(cases):
    summary = {}
    for name in ARMS:
        rows = [case["runs"][name] for case in cases]
        metrics = {}
        for field in ("wall_s", "gap_percent", "saved_vs_cache_percent",
                      "saved_vs_single_percent", "saved_vs_joint_percent"):
            values = [row[field] for row in rows]
            metrics["median_" + field] = median(values)
            metrics["worst_" + field] = (min if field.startswith("saved") else max)(values)
        summary[name] = metrics
    return summary


def _checked_case(case, seed, pressure, order, steps, accelerator, workers, cpus, cached, shared, inputs, weights):
    runs = case["runs"]
    _same([case["seed"], case["steps"], case["pressure"], case["order"], list(runs)],
          [seed, steps, pressure, list(order), list(order)], "study order, seed, pressure or steps")
    _same(case["workload_config"], CONFIG, "TinyDecoder settings")
    _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False, steps=steps),
          "optimizer")
    _hash(case["source_sha256"], "source")
    fixture = case["fixture"]
    for key in ("corpus", "valid", "train", "initial_weights"):
        _hash(fixture[key], key)
    shared.add((fixture["corpus"], fixture["valid"], case["source_sha256"]))
    inputs.add(fixture["train"])
    weights.add(fixture["initial_weights"])
    results = {}
    for method, row in runs.items():
        _metrics(row, steps, accelerator, runs[order[0]]["loss"])
        load = _competition(row, pressure, workers, cpus)
        cached = _selection(row, method, accelerator, cached, cpus, load, steps=steps)
        results[method] = dict(wall_s=row["wall_s"], selection_s=row["selection_s"], load=load,
                               source=row["source"] or "fixed", devices=row["devices"])
    losses = [r["loss"] for r in runs.values()]
    gap = max(losses) - min(losses)
    _require(gap <= TOLERANCE, f"Pairwise validation failed for seed {seed}")
    return results, cached, gap


def _costs(runs, results):
    best = min(("single", "joint"), key=lambda k: runs[k]["wall_s"])
    for result in results.values():
        wall = result["wall_s"]
        result["gap_percent"] = 100 * (wall / runs[best]["wall_s"] - 1)
        for baseline in ("cache", "single", "joint"):
            result[f"saved_vs_{baseline}_percent"] = 100 * (1 - wall / runs[baseline]["wall_s"])
    return best


def _replay(data):
    _digest(data)
    accelerator, workers = data["accelerator"], data["workers"]
    _integer(workers, "competition worker count")
    _require(data["complete"] is True and accelerator in ("mps", "cuda:0")
             and data["precision"] == "float32" and data["tolerance"] == TOLERANCE, "Invalid study settings")
    _same([data["batch"], data["cpu_threads"]], [64, 4], "batch or CPU threads")
    _hash(data["cache_sha256"], "cache digest")
    count = len(data["cases"]) - len(CASES)
    _require(type(data["cases"]) is list and 1 <= count <= len(COLLECT), "Incomplete or extra study groups")
    protocol = [(seed, False, ("collect",)) for seed in COLLECT[:count]] + list(CASES)
    cpus, shared, inputs, weights = set(), set(), set(), set()
    cases, cached = [], None
    calibration = collection = 0.
    for i, (case, (seed, pressure, order)) in enumerate(zip(data["cases"], protocol, strict=True)):
        collect = i < count
        _require(collect == (cached is None), "Collection must stop at the first clear calibration")
        steps = 128 if collect else 512
        runs = case["runs"]
        results, cached, gap = _checked_case(case, seed, pressure, order, steps, accelerator, workers,
                                              cpus, cached, shared, inputs, weights)
        best = None
        if collect:
            calibration += runs["collect"]["selection_s"]
            collection += runs["collect"]["wall_s"]
        else:
            best = _costs(runs, results)
        cases.append(dict(seed=seed, pressure=pressure, best_fixed=best, validation_difference=gap, runs=results))
    _require(len(cpus) == 1 and workers <= min(6, next(iter(cpus)) * 3 // 5),
             "Inconsistent CPU inventory or too many competition workers")
    _require(len(shared) == 1 and len(inputs) == len(weights) == len(cases),
             "Inconsistent source or fixtures, or reused training inputs")
    summary = {name: _summary([c for c in cases[count:] if c["pressure"] == flag])
               for name, flag in (("quiet", False), ("pressure", True))}
    return dict(cases=cases, summary=summary, workers=workers, logical_cpus=next(iter(cpus)),
                calibration_s=calibration, collection_s=collection, calibration_attempts=count,
                max_validation_difference=max(c["validation_difference"] for c in cases))


def replay(data):
    """Validate the entire study and recompute cache and CPU-load decisions."""
    try:
        result = _replay(data)
        _digest(result)  # A ratio of finite inputs can still overflow.
        return result
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"Malformed CPU competition study ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("cpu-load-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
