"""Rebuild Qwen plans and distinguish estimates, approved fallbacks and manual work."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import _offline_package
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.scheduling_retention import decision as checked_decision
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


_PACKAGE = Path(__file__).resolve().parents[1] / "python/forest_p/__init__.py"
_POLICIES = ("adaptive", "conservative")
_ARMS = (*_POLICIES, "control", "parallel")


def _advice(plan, accel):
    """Independent calculation for just the two explicitly permitted placements."""
    info = plan["history"]
    state = info["cpu_load"]["status"]
    solos = [{"first": [accel]}, {"second": [accel]}]
    concurrent = {"first": ["cpu"], "second": [accel]}

    def find(rows, group):
        return next((row for row in rows if row["assignments"] == group), {})

    def candidate(groups, concurrent):
        assignments = {k: v for group in groups for k, v in group.items()}
        unavailable = info["status"] if state not in ("clear", "busy") else None
        costs, fills = [], []
        for group in groups:
            gap = find(info["coverage"], group)
            obs = find(info["observations"], group)
            if gap["needed"]:
                fills.append(group)
            if concurrent and obs.get("rejection") not in (None, "insufficient_samples"):
                unavailable = obs["rejection"]
            if obs and not obs["rejection"] and obs["samples"] >= (2 if concurrent else 1):
                costs.append(obs["seconds"])
        missing = len(groups) - len(costs)
        return dict(assignments=assignments, parallel=concurrent, rejection=unavailable,
                    observed_seconds=None if missing else sum(costs), unknown_batches=missing,
                    may_fill=[] if unavailable else fills)

    pair = candidate([concurrent], True)
    candidates = dict(primary=candidate(solos, False), pair=pair)
    if plan["selected"] is not None:
        name, reason = None, "plan_available"
    elif state not in ("busy", "clear"):
        name, reason = None, "unavailable"
    elif pair["rejection"]:
        name, reason = "primary", "only_allowed"
    elif state == "busy":
        name, reason = "primary", "busy_cpu"
    elif pair["observed_seconds"] is not None:
        name, reason = "pair", "observed_batch"
    else:
        name, reason = "pair", "clear_parallel"
    return dict(suggested=name, reason=reason, candidates=candidates)


def _decision(row, context, accel, history, cpus):
    from benchmarks.check_cpu_load import _observation
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_profiles import _expected, _placement
    from benchmarks.check_qwen_queue import _coverage, _decision as original
    from benchmarks.run_qwen_queue import CHANGED

    execution = row["execution"]
    if row["directory"] != "adaptive":
        _require("fallback" not in execution, "Unexpected fallback receipt")
        return original(row, context, accel, history, cpus)
    plan, decision, delay = row["plan"], row["plan_s"], row["rejected_s"]
    _number(decision, "planning")
    _number(delay, "rejection")
    load = plan["history"]["cpu_load"]
    state = _observation(load, cpus)
    _require(decision >= load["seconds"], "Planning excludes sampling time")
    expected = _expected(context, history, accel, load)
    info = expected["history"]
    del info["seal"]
    info["coverage"] = _coverage(info, accel)
    advice = _advice(expected, accel)
    info["fallback"] = advice
    info["seal"] = _digest(expected)
    _same(checked_decision(plan), expected, "estimated costs, coverage, fallback or selection")
    selected, suggested, actual = expected["selected"], advice["suggested"], row["fallback"]
    if actual in CHANGED:
        _require((selected or suggested) and delay > 0 and actual != f"CPU load changed to {state}. Plan again.",
                 "Unexpected stale plan")
    elif suggested:
        _require(delay == 0 and actual == "suggested_" + suggested, "Wrong approved fallback")
        _same(execution["fallback"], dict(name=suggested, reason=advice["reason"]), "fallback receipt")
        parallel = suggested == "pair"
        return (["cpu", accel] if parallel else [accel, accel]), parallel, "assigned", state
    elif selected:
        _require(delay == 0 and actual is None and "fallback" not in execution, "Plan was bypassed")
        devices, parallel = _placement(expected)
        return devices, parallel, selected, state
    else:
        _require(delay == 0 and actual == "no_estimate", "Unexpected manual fallback")
    _require("fallback" not in execution, "Unapproved fallback receipt")
    return [accel, accel], False, "assigned", None


def _competition(row, tasks, processes, workers):
    from benchmarks.check_cpu_load import _progress
    from benchmarks.run_qwen_fallbacks import GROUPS

    if not GROUPS[row["index"]][1]:
        _require("pressure" not in row, "Unscheduled CPU competition")
        return None, 0.
    load = row["pressure"]
    _require(set(load) == {"start", "end"}, "Unexpected pressure fields")
    return _progress(load["start"], load["end"], row["wall_s"], workers), 0.


def _classify(row):
    """Planning evidence, actual dispatch and rejection are separate quantities."""
    plan, fallback = row["plan"], row["fallback"]
    info = plan["history"]
    measured = plan["selected"] is not None
    evidence = "no_estimate" if not measured else (
        "with_overlap" if info["coverage"][-1]["eligible"] else "without_overlap")
    if fallback is None:
        dispatch = "measured"
    elif fallback.startswith("suggested_"):
        dispatch = fallback
    elif fallback == "no_estimate":
        dispatch = "manual_no_estimate"
    else:
        dispatch = "manual_stale"
    return dict(evidence=evidence, dispatch=dispatch, advice=info.get("fallback"),
                planning_load=info["cpu_load"]["status"], missing_tasks=plan["missing_tasks"],
                rejected_s=row["rejected_s"])


def _totals(groups):
    costs = {a: sum(g["runs"][a]["seconds"] for g in groups) for a in _ARMS}
    scores = {}
    for arm in _POLICIES:
        decisions = [g["runs"][arm] for g in groups]
        gaps = [g["gap_percent"][arm] for g in groups]
        dispatches = Counter(d["dispatch"] for d in decisions)
        approvals = dispatches["suggested_pair"] + dispatches["suggested_primary"]
        scores[arm] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                           matching_placements=sum(g["same_schedule"][arm] for g in groups),
                           measured=dispatches["measured"], approved=approvals,
                           manual=dispatches["manual_stale"] + dispatches["manual_no_estimate"],
                           rejected=dispatches["manual_stale"],
                           planning_seconds=sum(d["plan_s"] for d in decisions),
                           rejected_seconds=sum(d["rejected_s"] for d in decisions),
                           planning_evidence=dict(Counter(d["evidence"] for d in decisions)),
                           dispatches=dict(dispatches))
    return dict(submissions_per_arm=len(groups), seconds=costs, scores=scores,
                saved_vs_conservative_percent=100 * (1 - costs["adaptive"] / costs["conservative"]),
                saved_vs_serial_percent=100 * (1 - costs["adaptive"] / costs["control"]))


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _record, _settings
    from benchmarks.run_qwen_fallbacks import GROUPS
    from benchmarks.run_qwen_history import TASKS, quality

    _digest(data)
    _require(data["protocol"] == "queue-fallbacks-v1" and data["complete"] is True and data["errors"] == [],
             "Incomplete or failed fallback study")
    workers = data["workers"]
    _integer(workers, "workers")
    settings = _settings(data)
    records = data["records"]
    _require(type(records) is list and len(records) == 16, "Wrong submission count")
    context = records[0]["plan"]["history"]["context"]
    _hash(context, "history context")
    stores = {a: dict(clear=[], busy=[]) for a in _ARMS}
    cpus, scenarios = set(), {k: set() for k in (*TASKS, "shared")}
    groups, checks = [], {}
    seeds_seen = set()
    position = launches = 0
    for i, (seeds, pressure, order) in enumerate(GROUPS):
        _require(seeds_seen.isdisjoint(seeds), "Duplicate seed")
        seeds_seen.update(seeds)
        block = records[position:position + len(order)]
        reports = {}
        for arm, row in zip(order, block, strict=True):
            kind = "auto" if arm in _POLICIES else arm
            _same([row[k] for k in ("index", "seeds", "kind", "directory", "launch_label")],
                  [i, list(seeds), kind, arm, f"{position:02d}-{kind}"], "order or directory")
            report = _record(row, settings, context, stores, cpus, scenarios, workers=workers,
                             decide=_decision, competition=_competition)
            if arm in _POLICIES:
                report.update(_classify(row))
            reports[arm] = report
            position += 1
            launches += len(seeds)
        fastest = min(("control", "parallel"), key=lambda k: reports[k]["seconds"])
        best = reports[fastest]
        gaps = {a: 100 * (reports[a]["seconds"] / best["seconds"] - 1) for a in _POLICIES}
        matched = {a: all(reports[a][k] == best[k] for k in ("parallel", "devices")) for a in _POLICIES}
        groups.append(dict(seeds=list(seeds), pressure=pressure, runs=reports, fastest=fastest,
                           gap_percent=gaps, same_schedule=matched))
        checks[str(seeds[0])] = quality(block)
    _require(len(cpus) == 1 and all(len(s) == 1 for s in scenarios.values()),
             "Different devices, inputs or training contracts")
    _require(workers <= min(6, next(iter(cpus)) * 3 // 5), "Excess competition")
    _same(data["quality"], checks, "pairwise quality")
    pairs = [c for values in checks.values() for c in values]
    _require(len(seeds_seen) == 8 and launches == 32 and len(pairs) == 48
             and all(c["quality_ok"] for c in pairs), "Incomplete or mismatched training")
    return dict(training_runs=launches, scheduled_jobs=len(seeds_seen), comparisons=len(pairs),
                max_difference=max(c["max_abs_difference"] for c in pairs),
                max_validation_difference=max(c["validation_loss_difference"] for c in pairs),
                groups=groups, overall=_totals(groups),
                normal=_totals([g for g in groups if not g["pressure"]]),
                pressure=_totals([g for g in groups if g["pressure"]]))


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            report = _replay(data)
        _digest(report)
        return report
    except (KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(f"Invalid Qwen fallback record ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-fallbacks-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
