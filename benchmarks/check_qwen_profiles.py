"""Replay alternating Qwen load profiles, clock windows and quality checks offline."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_cpu_load import _observation, _progress
from benchmarks.check_profile_reuse import _same
from benchmarks.check_qwen_history import _execution, _training_settings
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.scheduling_retention import decision as checked_decision
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_phases import phase_seconds
from benchmarks.run_qwen_history import TASKS, options, quality, runs
from benchmarks.run_qwen_profiles import GROUPS, LOAD_CHANGES
from benchmarks.summarize_qwen_trials import _load
from forest_p._experiment_history import _apply_forecast, _member, _observed, _obsolete_overlaps, _summaries
from forest_p.experiments import ConcurrentEstimate, RunEstimate, plan_experiments


def _expected(context, snapshots, accel, load, *, legacy=False):
    """Recompute the available durations before the original decision.

    Legacy comparison uses only earlier clear observations for the same
    jobs. It is a replay of estimates, never a second execution.
    """
    state = load["status"]
    rows = snapshots["clear"] if legacy else snapshots.get(state, [])
    jobs = options(accel)
    ids = {_member(context, t, r.resources): (t, r.resources) for t in jobs for r in jobs[t]}
    data = _summaries(rows, ids)
    samples, parallel, solo = [], [], {}
    for mapping, entry in sorted(data.items()):
        if legacy and state != "clear" and any("cpu" in group for _, group in mapping):
            entry["rejection"] = "cpu_load_" + state
        if not legacy and len(mapping) > 1 and entry["samples"] < 2 and not entry["rejection"]:
            entry["rejection"] = "insufficient_samples"
        samples.append(dict(assignments={t: list(g) for t, g in mapping}, samples=entry["samples"],
                            seconds=entry["seconds"], rejection=entry["rejection"], retries=0))
        if not entry["rejection"]:
            if len(mapping) == 1:
                solo[mapping[0]] = entry["seconds"]
            else:
                parallel.append(ConcurrentEstimate(mapping, entry["seconds"], True))
    filled = {t: [RunEstimate(r.resources, solo[t, r.resources], True) if (t, r.resources) in solo else r
                  for r in jobs[t]] for t in jobs}
    plan = plan_experiments(filled, concurrent=parallel)
    if legacy:
        return plan
    status = "hit" if rows else "miss" if state in snapshots else "cpu_load_" + state
    plan["history"] = dict(status=status, context=context, snapshot=_digest(rows), observations=samples,
                           cpu_load=load, forecast=_apply_forecast(plan, data, set()))
    plan["history"]["seal"] = _digest(plan)
    return plan


def _placement(plan):
    selected = plan["selected"]
    if selected is None:
        return None
    schedule = plan["plans"][selected]["schedule"]
    devices = {row["task"]: row["resources"][0] for row in schedule}
    overlap = max(r["start_seconds"] for r in schedule) < min(r["end_seconds"] for r in schedule)
    return [devices[t] for t in TASKS], overlap


def _decisions(record, context, snapshots, final, accel, cpus):
    attempts = record["decisions"]
    auto = record["kind"] == "auto"
    _require(isinstance(attempts, list) and (1 <= len(attempts) <= 2 if auto else not attempts),
             "Invalid number of automatic decisions")
    elapsed = 0.
    fallback, qualified, legacy, changed = None, None, None, False
    for i, attempt in enumerate(attempts):
        plan = attempt["plan"]
        load = plan["history"]["cpu_load"]
        state = _observation(load, cpus)
        _same(checked_decision(plan), _expected(context, snapshots, accel, load), "plan, forecast or profile evidence")
        updated = _expected(context, final, accel, load)
        changed |= (_placement(updated) != _placement(plan) or
                    updated["history"]["forecast"] != plan["history"]["forecast"])
        legacy = _expected(context, snapshots, accel, load, legacy=True)
        _number(attempt["seconds"], "planning", positive=True)
        _number(attempt["rejected_s"], "rejected duration")
        _require(attempt["seconds"] >= load["seconds"], "Planning excludes load sampling")
        elapsed += attempt["seconds"] + attempt["rejected_s"]
        error = attempt["error"]
        if error is not None:
            _require(error in LOAD_CHANGES and error != f"CPU load changed to {state}. Plan again."
                     and plan["selected"] and attempt["rejected_s"] > 0, "Invalid stale plan rejection")
            if i == 1:
                fallback = "changing_load"
            else:
                _require(len(attempts) == 2, "Missing replan")
        else:
            _require(i == len(attempts) - 1 and attempt["rejected_s"] == 0, "Extra planning attempt")
            if not plan["selected"]:
                fallback = "missing_estimate"
            else:
                qualified = plan
    _require(fallback == record["fallback"], "Wrong fallback")
    return elapsed, qualified, legacy, changed


def _verify_record(record, settings, context, snapshots, final, scenarios, cpus, workers, revision):
    accel = settings["accelerator"]
    kind = record["kind"]
    elapsed, plan, legacy, changed = _decisions(record, context, snapshots, final, accel, cpus)
    wall = record["wall_s"]
    _number(wall, "wall time", positive=True)
    if plan is None:
        devices = {"serial": [accel, accel], "cpu": ["cpu"], "pair": ["cpu", accel],
                   "auto": [accel, accel]}[kind]
        selected, parallel = "assigned", kind == "pair"
    else:
        devices, parallel = _placement(plan)
        selected = plan["selected"]
    execution = record["execution"]
    loads = execution["history"]["cpu_load"]
    start, end = [_observation(loads[k], cpus) for k in ("before", "after")]
    _require(set(loads) == {"before", "after"}, "Unexpected CPU readings")
    if plan:
        _require(plan["history"]["cpu_load"]["status"] == start, "Changed profile at dispatch")
    status = ("cpu_load_changed" if start != end else
              "recorded" if start in snapshots else "cpu_load_" + start)
    count = (1 if parallel else len(devices)) if status == "recorded" else 0
    receipt = dict(status=status, batches=count, cpu_load=loads)
    window = dict(record, plan_s=elapsed + loads["before"]["seconds"], wall_s=wall - loads["after"]["seconds"])
    batches = _execution(window, settings, devices, selected, parallel, scenarios,
                         expected_history=receipt, launch_label=record["launch_label"])
    parts = [phase_seconds(row["report"], row["end_s"] - row["start_s"]) for row in runs(record)]
    first, last = record["competition_start"], record["competition_end"]
    if record["pressure"]:
        cores = _progress(first, last, wall, workers)["average_cores"]
    else:
        _require(first is None and last is None, "Unexpected pressure")
        cores = None
    if count and record["directory"] == "history":
        additions = _observed(context, execution, batches)
        # Keep the exact study snapshots and separately apply final cache
        # eviction rules so a decision change cannot be hidden by repackaging.
        retired = set(_obsolete_overlaps(final[start], additions))
        final[start] = list(reversed(additions)) + [r for i, r in enumerate(final[start]) if i not in retired]
        if revision == 1:
            snapshots[start][:0] = reversed(additions)
        else:
            snapshots[start] = final[start].copy()
    comparison = None
    if legacy and legacy["selected"]:
        comparison = dict(seconds=legacy["plans"][legacy["selected"]]["makespan_seconds"],
                          same_schedule=_placement(legacy) == (devices, parallel))
    return dict(kind=kind, selected=selected, devices=devices, parallel=parallel, before=start, after=end,
                status=status, average_cores=cores, plan_s=elapsed, wall_s=wall,
                execution_s=execution["makespan_seconds"], phases=parts, fallback=record["fallback"],
                replans=max(0, len(record["decisions"]) - 1), legacy=comparison,
                forecast=plan["history"]["forecast"] if plan else None, final_decision_changed=changed)


def _totals(calibration, groups):
    costs = {name: sum(g["runs"][name]["wall_s"] for g in groups) for name in ("serial", "pair", "auto")}
    gaps = [g["gap_percent"] for g in groups]
    auto = [g["runs"]["auto"] for g in groups]
    matched = [row for row in auto if row["forecast"] and row["legacy"] and row["legacy"]["same_schedule"]]
    errors = {key: [abs(row["wall_s"] - row[key]["seconds"]) for row in matched]
              for key in ("legacy", "forecast")}
    return dict(fixed_and_auto_s=costs, collection_s=calibration["wall_s"],
                auto_with_collection_s=costs["auto"] + calibration["wall_s"],
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                matching_placements=sum(g["same_placement"] for g in groups),
                fallbacks=sum(r["fallback"] is not None for r in auto), paired_forecasts=len(matched),
                median_abs_error_s={k: median(values) if values else None for k, values in errors.items()})


def _replay(data):
    _digest(data)
    settings = _training_settings(data)
    _same([data["first_seed"], data["holdouts"], settings["cpu_threads"]], [52601, 2, 4], "protocol")
    _require(data["complete"] is True and data["errors"] == [], "Incomplete or failed study")
    revision = data.get("revision", 1)
    _require(type(revision) is int and revision in (1, 2), "Unknown profile study revision")
    workers = data["workers"]
    _integer(workers, "workers")
    records = data["records"]
    _require(isinstance(records, list) and len(records) == sum(len(group[2]) for group in GROUPS),
             "Incomplete or extra study records")
    context = next(r["decisions"][0]["plan"]["history"]["context"] for r in records if r["kind"] == "auto")
    _hash(context, "history context")
    snapshots = {"clear": [], "busy": []}
    final = {"clear": [], "busy": []}
    cpus, scenarios = set(), set()
    calibration, groups = {}, []
    position, tasks, changed = 0, 0, 0
    phases = defaultdict(list)
    for index, (seed, pressure, order) in enumerate(GROUPS):
        jobs = []
        condition = "pressure" if pressure else "normal"
        for kind in order:
            record = records[position]
            directory = "history" if index < 2 or kind == "auto" else "controls"
            label = f"{position:02d}-{kind}"
            _same([record[k] for k in ("index", "seeds", "pressure", "kind", "launch_label", "directory")],
                  [index, [seed, seed + 1], pressure, kind, label, directory], "study order or control isolation")
            result = _verify_record(record, settings, context, snapshots, final, scenarios, cpus, workers, revision)
            jobs.append(result)
            changed += result["final_decision_changed"]
            tasks += len(result["devices"])
            for device, parts in zip(result["devices"], result["phases"], strict=True):
                phases[condition, device].append(parts)
            position += 1
        if index < 2:
            repeats = {}
            for kind in ("serial", "pair"):
                first, second = (r["wall_s"] for r in jobs if r["kind"] == kind)
                repeats[kind] = dict(first_s=first, second_s=second, difference_s=abs(first - second),
                                     spread_percent=100 * (max(first, second) / min(first, second) - 1))
            calibration[condition] = dict(wall_s=sum(r["wall_s"] for r in jobs), runs=jobs, repeats=repeats)
            continue
        by_kind = {row["kind"]: row for row in jobs}
        best = min(("serial", "pair"), key=lambda name: by_kind[name]["wall_s"])
        winner, auto = by_kind[best], by_kind["auto"]
        same = all(auto[k] == winner[k] for k in ("devices", "parallel"))
        groups.append(dict(seeds=[seed, seed + 1], condition=condition, runs=by_kind, best=best, same_placement=same,
                           gap_percent=100 * (auto["wall_s"] / winner["wall_s"] - 1)))
    _require(len(cpus) == len(scenarios) == 1 and workers <= min(6, min(cpus) * 3 // 5),
             "Inconsistent settings or invalid worker count")
    checks = {str(seed): quality(r for r in records if r["seeds"][0] == seed) for seed in (52601, 52603, 52605)}
    _same(data["quality"], checks, "pairwise checks")
    comparisons = [c for group in checks.values() for c in group]
    # First seed has 10 runs, second has 8. The four held-out seeds have 6 each.
    _require(tasks == 42 and len(comparisons) == 133 and all(c["quality_ok"] for c in comparisons),
             "Missing jobs or inconsistent training and validation")
    summary = {name: _totals(m, [g for g in groups if g["condition"] == name]) for name, m in calibration.items()}
    times = {name: {device: dict(count=len(rows), median_seconds={k: median(r[k] for r in rows) for k in rows[0]})
                    for (condition, device), rows in phases.items() if condition == name} for name in calibration}
    return dict(training_runs=tasks, comparisons=len(comparisons), final_decisions_changed=changed,
                max_difference=max(c["max_abs_difference"] for c in comparisons),
                max_validation_difference=max(c["validation_loss_difference"] for c in comparisons),
                calibration=calibration, groups=groups, summary=summary, phase_summary=times)


def replay(data):
    try:
        result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, StopIteration, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Invalid load profiles ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-profiles-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
