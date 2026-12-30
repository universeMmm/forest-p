"""Audit Qwen scheduling with existing work or one extra CPU measurement.

Recreate both independent histories from the same scheduled work. Replay each
arm in submission order, including the effect of its own earlier decisions.
Controls never enter a planner's history. All timing fields are in seconds.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_recency import FIXED, _submission, _visible, _window
from benchmarks.check_qwen_scheduling import _offline_plan, _reference_estimates
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_reuse import AUTO, COLD, MAX_AGE_SECONDS, ORDER, PROTOCOL, WORKERS
from benchmarks.scheduling_retention import tracks_changes
from benchmarks.summarize_qwen_trials import _load


def _timing(row, item):
    """Attribute one wall interval. For an overlap follow the last finisher.

    Full per-task timings remain in sessions. Series startup and shutdown
    are reported once by the parent. Sampling spent inside a rejected plan
    recheck is inseparable from that delay, so keep it under rejection.
    """
    report = row["execution"]
    tasks = item["sessions"]
    if item["placement"] == "parallel":
        last = max(report["tasks"], key=lambda t: t["end_seconds"])["task"]
        tasks = [s for s in tasks if s["task"] == last]
    loads = report["history"]["cpu_load"]
    sampling = sum(loads[k]["seconds"] for k in ("before", "after"))
    plan_sample = row["plan"]["history"]["cpu_load"]["seconds"] if row["plan"] else 0.
    if item["series"]:
        launch = item["series"]["startup_seconds"]
        cleanup = item["series"]["cleanup_seconds"]
    else:
        launch = sum(s["launch_s"] for s in tasks)
        cleanup = sum(s["exit_and_dispatch_s"] for s in tasks)
    phases = {k: sum(s["phases"][k] for s in tasks) for k in tasks[0]["phases"]}
    # The residual includes dispatch before the critical callback, gaps
    # between sequential callbacks and parent bookkeeping outside execution.
    parts = dict(sampling=sampling + plan_sample, planning=item["plan_s"] - plan_sample,
                 rejection=item["rejected_s"], launch=launch, exit_and_dispatch=cleanup,
                 worker_setup=phases["startup"] + phases["script_setup"], loading=phases["loading"],
                 training=phases["training"], validation=phases["validation"],
                 finalization=phases["finalization"], outside=phases["outside"])
    parts["other"] = max(0., item["seconds"] - sum(parts.values()))
    _require(min(parts.values()) >= 0 and isclose(sum(parts.values()), item["seconds"], abs_tol=1.e-8),
             "Overlapping or incomplete phase accounting")
    item.update(timed_tasks=[s["task"] for s in tasks], timing_seconds=parts)


def _drift(row, previous, context, settings):
    """Check the pre-commit suffix for series, which have no per-batch receipt."""
    from benchmarks.run_qwen_scheduling import specification
    from forest_p._experiment_history import _changed
    from forest_p._experiment_series import _window as series_window

    history = row["execution"]["history"]
    if history["status"] != "recorded":
        return None
    if "outcomes" in history:
        return any(outcome["timing_changed"] for outcome in history["outcomes"])
    state = history["cpu_load"]["before"]["status"]
    stamp = row["commit_s"]
    visible, _ = _visible(previous, state, (stamp, stamp), MAX_AGE_SECONDS)
    observations, _ = series_window(specification(settings), context, visible[state])
    return bool(observations) and _changed(row["execution"]["makespan_seconds"], median(observations))


def _score(run, costs, extra):
    """Separate a placement error from timing variation on the same placement."""
    baseline = min(costs.values())
    placement = run["placement"]
    compatible = placement in costs
    estimates = run["reference_estimates_seconds"]
    adopted = run["fallback"] is None
    if adopted and compatible:
        _require(placement in estimates, "Selected placement lacks a verified estimate")
    choice = adopted and compatible and len(estimates) > 1
    return dict(gap_percent=100 * (run["seconds"] / baseline - 1),
                gap_with_extra_percent=100 * ((run["seconds"] + extra) / baseline - 1),
                priced_placements=len(estimates),
                misselected=costs[placement] > baseline if adopted and compatible else None,
                misselected_among_priced=(costs[placement] > min(costs[k] for k in estimates) if choice else None),
                placement_gap_percent=100 * (costs[placement] / baseline - 1) if compatible else None,
                timing_gap_percent=100 * (run["seconds"] / costs[placement] - 1) if compatible else None)


def _group(seeds, runs, extra_per_group):
    _require(runs.keys() == set(FIXED + AUTO), "Missing control or automatic submission")
    costs = {arm: runs[arm]["seconds"] for arm in FIXED}
    best = min(costs, key=costs.get)
    scores = {arm: _score(runs[arm], costs, extra_per_group if arm == "dedicated" else 0.)
              for arm in AUTO}
    return dict(seeds=list(seeds), best=best, best_seconds=costs[best], order=list(runs), runs=runs, scores=scores)


def _count(items):
    return sum(len(item["sessions"]) for item in items)


def _without_reuse(row, previous, context, settings):
    """Change only the option at this instant, without simulating later outcomes."""
    load = row["plan"]["history"]["cpu_load"]["status"]
    profiles, expired = _visible(previous, load, row["plan_window_s"], MAX_AGE_SECONDS)
    plan = _offline_plan(row, context, settings, profiles, bool(expired))
    name = plan["selected"]
    if name is None:
        placement = None
    elif name == "series":
        placement = "series"
    else:
        schedule = plan["plans"][name]["schedule"]
        if name == "single":
            placement = "fresh"
        elif len({s["wave"] for s in schedule}) == 1:
            placement = "parallel"
        else:
            placement = "split_serial" if any(s["resources"] == ["cpu"] for s in schedule) else "fresh"
    return dict(selected=name, placement=placement, reason=plan["reason"],
                reference_estimates_seconds=_reference_estimates(plan))


def _cost(items):
    return sum((item["seconds"] for item in items), 0.)


def _timing_totals(items):
    return {k: sum(item["timing_seconds"][k] for item in items) for k in items[0]["timing_seconds"]}


def _summary(groups, scheduled, extra, arm):
    """Compare whole queues and incremental costs without charging work twice."""
    runs = [g["runs"][arm] for g in groups]
    probes = extra if arm == "dedicated" else []
    schedule_s, extra_s, held_s = map(_cost, (scheduled, probes, runs))
    n, m, k = map(_count, (scheduled, probes, runs))
    gaps = [100 * (r["seconds"] / g["best_seconds"] - 1) for g, r in zip(groups, runs, strict=True)]
    adjusted = [100 * ((r["seconds"] + extra_s / len(runs)) / g["best_seconds"] - 1)
                for g, r in zip(groups, runs, strict=True)]
    best = sum(g["best_seconds"] for g in groups)
    cold = sum(g["runs"][COLD]["seconds"] for g in groups)
    result = dict(requests=len(runs), scheduled_runs=n, extra_runs=m, held_runs=k, total_runs=n+m+k,
                  scheduled_seconds=schedule_s, extra_seconds=extra_s, seconds=held_s,
                  with_extra_seconds=extra_s + held_s, total_seconds=schedule_s + extra_s + held_s,
                  saved_vs_cold_seconds=cold - (extra_s + held_s),
                  total_gap_percent=100 * ((schedule_s + extra_s + held_s) / (schedule_s + best) - 1),
                  median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                  median_with_extra_percent=median(adjusted), worst_with_extra_percent=max(adjusted),
                  timing_seconds=_timing_totals(runs), failures=0, retries=0,
                  drifted=sum(r["drifted"] is True for r in runs),
                  unrecorded=sum(r["status"] != "recorded" for r in runs),
                  executed=dict(Counter(r["placement"] for r in runs)))
    if arm in AUTO:
        scores = [g["scores"][arm] for g in groups]
        used = [r for r in runs if r["fallback"] is None]
        result.update(planned=len(used), manual=len(runs)-len(used), adoption_percent=100 * len(used)/len(runs),
                      automatic_choices=dict(Counter(r["selected"] for r in used)),
                      fallbacks=dict(Counter(r["fallback"] for r in runs if r["fallback"] is not None)),
                      comparable=sum(score["misselected"] is not None for score in scores),
                      misselected=sum(score["misselected"] is True for score in scores),
                      multiple_priced=sum(score["priced_placements"] > 1 for score in scores),
                      compared_among_priced=sum(score["misselected_among_priced"] is not None for score in scores),
                      misselected_among_priced=sum(score["misselected_among_priced"] is True for score in scores),
                      submitted_before={fixed: sum(g["order"].index(arm) < g["order"].index(fixed) for g in groups)
                                        for fixed in FIXED})
    return result


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _settings
    from benchmarks.run_qwen_history import quality

    _digest(data)
    _same([data[k] for k in ("protocol", "workers", "cold", "complete", "errors")],
          [PROTOCOL, WORKERS, COLD, True, []], "study protocol or completion")
    context = data["context"]
    _hash(context, "experiment context")
    settings = _settings(data)
    _require(set(settings["fixture"]) == {"train", "validation"}, "Wrong data fixture")
    records = data["records"]
    _require(type(records) is list and len(records) == len(ORDER), "Incomplete submissions")
    _require(tracks_changes(records), "Missing sealed observation window")
    cpus, initial, shared = set(), defaultdict(set), defaultdict(set)
    scheduled, extra, common, arms = [], [], [], {}
    held, seeds_by_index, by_seed = defaultdict(dict), {}, defaultdict(list)
    previous_end = 0.
    for offset, (row, (index, arm, seeds)) in enumerate(zip(records, ORDER, strict=True)):
        kind = "auto" if arm in AUTO else "collect_cpu" if arm == "probe_cpu" else arm.removeprefix("scheduled_")
        _same([row[k] for k in ("index", "arm", "kind", "seeds", "label", "limit", "launched",
                                "max_age_seconds")],
              [index, arm, kind, list(seeds), f"{offset:02d}-{arm}", None, True, MAX_AGE_SECONDS],
              "submission identity")
        start, end = _window(row["window_s"], previous_end, float("inf"))
        gap = start - previous_end
        if offset == len(ORDER) - 1 and "resume" in data:
            # Only the final isolated control can be repeated. No future
            # decision depends on its outcome or the age of the histories.
            _require(arm == "fresh" and gap > 0, "Invalid resumed control")
            _same(data["resume"], dict(reason="interrupted_fixed_control",
                  completed_submissions=offset, repeated_label=row["label"],
                  discarded_worker_reports=1, gap_seconds=gap), "resume metadata")
        else:
            _require(gap <= MAX_AGE_SECONDS, "Unmarked pause in submissions")
        previous_end = end
        if arm == "probe_cpu":
            # Fork exactly once. The CPU-only trial and all subsequent
            # decisions on either branch stay private to that branch.
            arms = {name: common.copy() for name in AUTO}
            rows = arms["dedicated"]
        elif arm.startswith("scheduled_"):
            rows = common
        else:
            rows = arms.get(arm, [])
        previous = rows.copy()
        item = _submission(row, rows, context, settings, cpus, shared, initial, WORKERS, tagged=True)
        _timing(row, item)
        item.update(seeds=list(seeds), drifted=_drift(row, previous, context, settings))
        by_seed[str(seeds[0])].append(row)
        if arm == "probe_cpu":
            extra.append(item)
        elif arm.startswith("scheduled_"):
            scheduled.append(item)
        else:
            if arm in AUTO:
                info = row["plan"]["history"]
                item["series_evidence"] = info["series"]
                item["coverage"] = info["coverage"]
                if arm == "reuse":
                    default = _without_reuse(row, previous, context, settings)
                    _require("parallel" not in default["reference_estimates_seconds"],
                             "Unexpected CPU-only evidence in the no-probe history")
                    item["same_history_without_reuse"] = default
                if item["fallback"] is not None:
                    _require(item["placement"] == COLD, "Unapproved cold start")
            _require(seeds_by_index.setdefault(index, seeds) == seeds, "Unpaired seeds")
            held[index][arm] = item
    checks = {key: quality(rows) for key, rows in by_seed.items()}
    _same(data["quality"], checks, "quality comparisons")
    comparisons = [q for group in checks.values() for q in group]
    _require(len(cpus) == 1 and WORKERS <= next(iter(cpus))*3//5, "Multiple hosts or excessive CPU pressure")
    _require(len(shared) == 3 and all(len(v) == 1 for v in shared.values()), "Different inputs or host")
    _require(len(initial) == 29 and all(len(v) == 1 for v in initial.values())
             and len(set.union(*initial.values())) == len(initial), "Missing or repeated seed initializers")
    _require(len(held) == 6 and len(scheduled) == 8 and len(extra) == 1, "Missing work")
    groups = [_group(seeds_by_index[i], runs, _cost(extra) / len(held)) for i, runs in held.items()]
    measured = scheduled + extra + [run for runs in held.values() for run in runs.values()]
    jobs = _count(measured)
    _require(jobs == 77 and len(comparisons) == 120 and all(q["quality_ok"] for q in comparisons),
             "Incomplete work or failed quality gate")
    result = dict(training_runs=jobs, scheduled_jobs=len(initial), comparisons=len(comparisons), cold=COLD,
                max_difference=max(q["max_abs_difference"] for q in comparisons),
                max_validation_difference=max(q["validation_loss_difference"] for q in comparisons),
                scheduled=scheduled, extra=extra, groups=groups, measured_seconds=_cost(measured),
                fastest_eligible_sum=sum(g["best_seconds"] for g in groups),
                overall={arm: _summary(groups, scheduled, extra, arm) for arm in FIXED + AUTO})
    if "resume" in data:
        result.update(resume=data["resume"],
                      sensitivity={arm: _summary(groups[:-1], scheduled, extra, arm) for arm in FIXED + AUTO})
    return result


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid Qwen reuse study ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-reuse-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
