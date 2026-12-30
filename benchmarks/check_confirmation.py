"""Rebuild the copy-task histories, validate every job and compare paired controls offline."""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_scheduling import _reference_estimates
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.run_confirmation import FIXED, ORDER, PROTOCOL, STEPS, TOLERANCE, configuration
from benchmarks.scheduling_retention import decision
from benchmarks.summarize_qwen_trials import _load


def _same(value, expected, label):
    _require(_digest(value) == _digest(expected), "Unexpected " + label)


def _policy(row, previous, device):
    """Reconstruct the plan without reading any database or future control."""
    from forest_p.experiments import ExperimentHistory, batch_confirmation

    _, pair, options, spec = configuration(device, row["workload"])

    class Offline(ExperimentHistory):
        def _key(self):
            return row["context"]

        def _recent(self, key, before, *, capture):
            return ("hit" if previous else "miss"), previous

    active = row["role"] == "auto" or row["role"] == "scheduled" and row["index"] > 0
    if not active:
        _require(row["plan"] is None and row["advice"] is None and row["planning_s"] == 0,
                 "Unexpected planning for a fixed job")
        return row["mode"], None
    _require(row["planning_s"] > 0 and "window" in row["plan"]["history"], "Missing plan timing or window")
    plan = Offline(".", "replay", device).plan(options, series=spec, reuse_batches=[pair])
    advice = batch_confirmation(plan, pair)
    _same(row["advice"], advice, "confirmation conditions")
    del plan["history"]["window"], plan["history"]["seal"]
    plan["history"]["seal"] = _digest(plan)
    _same(decision(row["plan"]), plan, "reconstructed schedule")
    if row["role"] == "scheduled":
        return "parallel", advice
    selected = plan["selected"]
    if selected is None or selected == "series":
        return "series", None
    schedule = plan["plans"][selected]["schedule"]
    return ("parallel" if any(job["resources"] == ["cpu"] for job in schedule) else "fresh"), None


def _tasks(row, device, placement, metrics):
    report = row["report"]
    selected = "series" if placement == "series" else "assigned"
    if row["role"] == "auto" and row["plan"]["selected"]:
        selected = row["plan"]["selected"]
    _same([report[k] for k in ("selected", "quality_ok", "retries", "failed_attempts", "failed_tasks")],
          [selected, True, 0, 0, []], "execution outcome")
    tasks = report["tasks"]
    _same([task["task"] for task in tasks], list(STEPS), "task order")
    for task in tasks:
        name = task["task"]
        resources = ["cpu" if placement == "parallel" and name == "short" else device]
        _same([task["resources"], task["quality_ok"], task["retries"]], [resources, True, 0], "placement")
        attempt, = task["attempts"]
        result = attempt["result"]
        _same([attempt[k] for k in ("attempt", "failure", "error_type", "quality_ok")] + [result["quality_ok"]],
              [1, None, None, True, True], "job attempt")
        start, end = task["start_seconds"], task["end_seconds"]
        for field in ("start_seconds", "end_seconds", "elapsed_seconds"):
            _number(attempt[field], field)
        _same([start, end], [attempt["start_seconds"], attempt["end_seconds"]], "task bounds")
        _require(start < end <= report["makespan_seconds"] and
                 isclose(end - start, attempt["elapsed_seconds"], abs_tol=1.e-8), "Invalid task duration")
        values = result["metrics"]
        _same([values[k] for k in ("devices", "steps", "resumed_from_step", "selection")],
              [resources, STEPS[name], None, None], "Transformer run")
        for field in ("loss", "validation"):
            _number(values[field], field)
            metrics[name, field].append(values[field])
        _require(values["validation"] <= 2., "Validation target missed")
    first, second = tasks
    if placement == "parallel":
        _require(max(t["start_seconds"] for t in tasks) < min(t["end_seconds"] for t in tasks),
                 "Parallel callbacks never overlapped")
    else:
        _require(first["end_seconds"] <= second["start_seconds"], "Serial callbacks overlapped")
    if placement == "series":
        _same(report["series"], dict(startup_seconds=first["start_seconds"],
              cleanup_seconds=report["makespan_seconds"] - second["end_seconds"],
              failure=None, error_type=None), "series boundaries")
    else:
        _require("series" not in report, "Unexpected series")


def _commit(row, previous, device, placement):
    from forest_p._experiment_coverage import outcomes
    from forest_p._experiment_history import _observed, _retirement
    from forest_p._experiment_series import retire_previous

    report = row["report"]
    key = row["context"]
    if placement == "series":
        spec = configuration(device, row["workload"])[-1]
        entries = [dict(signature=spec._signature(key), seconds=report["makespan_seconds"],
                        quality_ok=True, retries=0)]
        retire = retire_previous(spec, key, entries[0])
        expected = dict(status="recorded", batches=1)
    else:
        batches = [list(STEPS)] if placement == "parallel" else [[name] for name in STEPS]
        entries = _observed(key, report, batches)
        retire = _retirement(entries, None, range(len(entries)))
        expected = dict(status="recorded", batches=len(entries),
                        outcomes=outcomes(report, batches, "recorded", None))
    _same(report["history"], expected, "recorded results")
    removed = set(retire(previous))
    previous[:] = entries[::-1] + [item for i, item in enumerate(previous) if i not in removed]
    _same(row["output_digest"], _digest(previous), "updated history")


def _compare(controls, automatic, placement, estimates):
    """Additive differences in seconds. A fallback has no priced placement."""
    before, after = controls
    costs = {arm: median((before[arm], after[arm])) for arm in FIXED}
    best = min(costs, key=costs.get)
    baseline = costs[best]
    priced = min(estimates, key=costs.get) if estimates else None
    _require(not estimates or placement in estimates, "Executed an unpriced placement")
    return dict(before=before, after=after, medians=costs,
                repeat_range={arm: abs(before[arm]-after[arm]) for arm in FIXED},
                best=best, fastest_priced=priced, selected=placement, seconds=automatic,
                missing_seconds=costs[priced]-baseline if priced else None,
                selection_seconds=costs[placement]-costs[priced] if priced else None,
                fallback_seconds=costs[placement]-baseline if not priced else None,
                same_placement_seconds=automatic-costs[placement],
                gap_percent=100*(automatic/baseline-1))


def _results(records, metrics):
    groups = []
    scheduled = [r for r in records if r["role"] == "scheduled"]
    requests = [r for r in records if r["role"] == "auto"]
    checks = [r for r in scheduled if r["advice"]]
    for auto in requests:
        block = [r for r in records if r["index"] == auto["index"]]
        planned, = [r for r in block if r["role"] == "scheduled"]
        plan = auto["plan"]
        estimates = _reference_estimates(plan)
        pair, = [r for r in plan["history"]["coverage"] if r.get("whole_batch")]
        group = dict(index=auto["index"], decision=plan["selected"], reason=plan["reason"],
                     scheduled_advice=planned["advice"], scheduled_execution_s=planned["report"]["makespan_seconds"],
                     pair_after=pair, estimates=estimates)
        for field in ("seconds", "wall_s"):
            controls = [{r["mode"]: r[field] for r in block if r["role"] == role} for role in ("before", "after")]
            group[field] = _compare(controls, auto[field], auto["placement"], estimates)
        groups.append(group)
    gaps = [g["seconds"]["gap_percent"] for g in groups]
    costs = {arm: sum(g["seconds"]["medians"][arm] for g in groups) for arm in FIXED}
    control = sum(min(g["seconds"]["medians"].values()) for g in groups)
    return dict(protocol=PROTOCOL, device=records[0]["device"], version=records[0]["version"],
                training_runs=2*len(records), scheduled_runs=2*len(scheduled), automatic_runs=2*len(requests),
                control_runs=2*(len(records)-len(requests)-len(scheduled)), extra_probes=0,
                confirmations=len(checks), confirmation_reasons=dict(Counter(r["advice"]["reason"] for r in checks)),
                eligible_after_confirmation=sum(bool(g["scheduled_advice"]) and g["pair_after"]["eligible"] for g in groups),
                fallbacks=sum(g["decision"] is None for g in groups),
                different_from_fastest=sum(g["seconds"]["best"] != g["seconds"]["selected"] for g in groups),
                priced_counts=[len(g["estimates"]) for g in groups],
                max_difference=max(max(v)-min(v) for v in metrics.values()),
                max_validation_difference=max(max(v)-min(v) for (_, k), v in metrics.items() if k == "validation"),
                measured_seconds=sum(r["seconds"] for r in records),
                scheduled_seconds=sum(r["seconds"] for r in scheduled),
                automatic_seconds=sum(r["seconds"] for r in requests),
                fixed_median_seconds=costs, fastest_median_sum=control,
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps), groups=groups)


def _replay(data):
    _digest(data)
    _same([data[k] for k in ("protocol", "complete", "errors")], [PROTOCOL, True, []], "protocol or completion")
    device, records = data["device"], data["records"]
    _require(device in ("mps", "cuda:0") and len(records) == len(ORDER), "Missing jobs or invalid device")
    first = records[0]
    _hash(first["context"], "history context")
    _hash(first["workload"], "workload")
    _require(isinstance(first["version"], str) and first["version"], "Missing version")
    metrics, live, results = defaultdict(list), [], []
    prior_end = 0.
    for offset, (row, key) in enumerate(zip(records, ORDER, strict=True)):
        _same([row["offset"], row["index"], row["role"], row["mode"]], [offset, *key], "submission order")
        _same([row[k] for k in ("version", "context", "workload")],
              [first[k] for k in ("version", "context", "workload")], "environment")
        start, end = row["window_s"]
        for v in (start, end, row["planning_s"], row["seconds"], row["wall_s"], row["report"]["makespan_seconds"]):
            _number(v, "timing")
        _require(prior_end <= start < end < 3600 and isclose(end-start, row["seconds"], abs_tol=1.e-8)
                 and row["seconds"] >= row["wall_s"] >= row["planning_s"] + row["report"]["makespan_seconds"],
                 "Overlapping, expired or inconsistent submission times")
        prior_end = end
        previous = live if row["role"] in ("scheduled", "auto") else []
        _same(row["input_digest"], _digest(previous), "input history")
        placement, confirmation = _policy(row, previous, device)
        report = row["report"]
        _require(("confirmation" in report) == (confirmation is not None), "Unexpected confirmation")
        _same(report.get("confirmation"), confirmation, "confirmation dispatch")
        _tasks(row, device, placement, metrics)
        _commit(row, previous, device, placement)
        results.append(dict(row, placement=placement, device=device))
    _require(all(max(v)-min(v) <= TOLERANCE for v in metrics.values()), "Repeated jobs disagree")
    return _results(results, metrics)


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            return _replay(data)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Invalid confirmation study ({type(exc).__name__})") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).with_name("confirmation-m5.json"))
    args = p.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
