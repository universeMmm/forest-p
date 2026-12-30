"""Audit same-process Qwen scheduling against original, ordered CPU profiles offline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _job, _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.scheduling_retention import MAX_AGE_SECONDS, Timeline, attach, decision, tracks_changes
from benchmarks.summarize_qwen_trials import _load


def _offline_plan(row, context, settings, profiles, expired, **kwargs):
    """Use only the material visible at the archived planning instant."""
    from benchmarks.run_qwen_history import options
    from benchmarks.run_qwen_scheduling import groups, specification
    from forest_p.experiments import ExperimentHistory

    accel = settings["accelerator"]
    fixed = groups(accel)
    load = row["plan"]["history"]["cpu_load"]
    state = load["status"]

    class Offline(ExperimentHistory):
        def _key(self):
            return context

        def _load(self):
            return load

        def _recent(self, key, before, *, capture):
            if state not in ("clear", "busy"):
                return "cpu_load_" + state, []
            rows = profiles[state]
            return ("hit" if rows else "expired" if expired else "miss"), rows

    engine = Offline(".", "offline", "offline", cpu_resources=("cpu",), separate_cpu_load=True)
    return engine.plan(options(accel), series=specification(settings), max_concurrent=row["limit"],
                       inspect_batches=[fixed["parallel"]], **kwargs)


def _choice(row, context, settings, profiles, cpus, *, expired=False):
    """Rebuild the entire plan before letting this submission affect history."""
    from benchmarks.check_cpu_load import _observation
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_qwen_queue import CHANGED
    from benchmarks.run_qwen_scheduling import groups, specification

    accel = settings["accelerator"]
    fixed = groups(accel)
    mode = row["kind"].removeprefix("collect_")
    _number(row["plan_s"], "planning time")
    _number(row["rejected_s"], "recheck time")
    plan = row["plan"]
    fallback = row["fallback"]
    if mode != "auto":
        _require(not row["plan_s"] and not row["rejected_s"] and plan is None and fallback is None,
                 "Unexpected planning for a fixed assignment")
    else:
        load = plan["history"]["cpu_load"]
        state = _observation(load, cpus)

        extra = {"reuse_batches": [fixed["parallel"]]} if row.get("arm") == "reuse" else {}
        rebuilt = _offline_plan(row, context, settings, profiles, expired, **extra)
        # Only the live store has the local observation identities. Rebuild
        # the decision and compare every other field, including the snapshot.
        del rebuilt["history"]["window"], rebuilt["history"]["seal"]
        rebuilt["history"]["seal"] = _digest(rebuilt)
        _same(decision(plan, age=row.get("max_age_seconds", MAX_AGE_SECONDS)), rebuilt,
              "plan, CPU profile, signature or forecast")
        _require(row["plan_s"] >= load["seconds"], "Planning time excludes sampling")
        selected = plan["selected"]
        if selected is None:
            _require(fallback == "no_estimate" and not row["rejected_s"], "Missing manual placement")
        elif fallback is not None:
            _require(fallback in CHANGED and row["rejected_s"] > 0 and
                     fallback != f"CPU load changed to {state}. Plan again.", "Invalid rejected submission")
        else:
            _require(row["rejected_s"] == 0, "Unattributed recheck time")
            if selected != "series":
                choice = plan["plans"][selected]
                assignment = {r["task"]: tuple(r["resources"]) for r in choice["schedule"]}
                if selected == "single":
                    waves = [[r["task"]] for r in sorted(choice["schedule"], key=lambda x: x["start_seconds"])]
                else:
                    waves = [[] for _ in set(r["wave"] for r in choice["schedule"])]
                    for r in choice["schedule"]:
                        waves[r["wave"]].append(r["task"])
                return selected, assignment, waves
        mode = "series"
    if mode == "series":
        return mode, fixed["fresh"], [list(specification(settings).tasks)]
    assignments = fixed[mode]
    batches = [list(assignments)] if mode == "parallel" else [[task] for task in assignments]
    return "assigned", assignments, batches


def _history(row, key, settings, batches, profiles, cpus, *, timeline=None, index=None, tagged=False):
    from benchmarks.check_cpu_load import _observation
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_qwen_scheduling import specification
    from forest_p._experiment_coverage import outcomes
    from forest_p._experiment_history import _observed, _obsolete_overlaps, _timing_changes
    from forest_p._experiment_series import retire_previous

    report = row["execution"]
    info = report["history"]
    load = info["cpu_load"]
    _require(set(load) == {"before", "after"}, "Unexpected samples")
    before, after = [_observation(load[k], cpus) for k in ("before", "after")]
    if row["plan"] is not None and row["fallback"] is None:
        _require(before == row["plan"]["history"]["cpu_load"]["status"], "Executed a stale plan")
    _require(sum(v["seconds"] for v in load.values()) + row["plan_s"] + row["rejected_s"]
             + report["makespan_seconds"] <= row["wall_s"], "Measured wall time excludes a phase")
    status = ("cpu_load_changed" if before != after else
              "recorded" if before in ("clear", "busy") else "cpu_load_" + before)
    saved = status == "recorded"
    expected = dict(status=status, cpu_load=load, batches=len(batches) if saved else 0)
    if saved and timeline:
        timeline.filter(index, row, profiles, planning=False)
    previous = profiles[before]
    if report["selected"] == "series":
        entries = [dict(signature=specification(settings)._signature(key),
                        seconds=report["makespan_seconds"], quality_ok=True, retries=0)]
    else:
        entries = _observed(key, report, batches)
        changes = set(_timing_changes(previous, entries)) if saved else set()
        if tagged:
            for i in changes:
                if len(entries[i]["signature"]) > 1:
                    entries[i]["confirmation_required"] = True
        expected["outcomes"] = outcomes(report, batches, status, changes)
    _same(info, expected, "recorded measurements")
    if saved:
        if timeline:
            timeline.verify(index, row, before, entries, key)
        if report["selected"] == "series":
            retired = set(retire_previous(specification(settings), key, entries[0])(previous))
        else:
            retired = set(_obsolete_overlaps(previous, entries))
        profiles[before] = list(reversed(entries)) + [r for i, r in enumerate(previous) if i not in retired]
    return before, after, status


def _work(row, settings, selected, assignments, batches, shared, initial):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_qwen_history import TASKS

    report = row["execution"]
    elapsed = report["makespan_seconds"]
    _number(elapsed, "makespan", positive=True)
    _same([report[k] for k in ("selected", "quality_ok", "failed_attempts", "failed_tasks", "retries")],
          [selected, True, 0, [], 0], "execution status")
    details = report["tasks"]
    seeds = dict(zip(TASKS, row["seeds"]))
    tasks = {t["task"]: t for t in details}
    _require(len(tasks) == len(details) and tasks.keys() == assignments.keys() == seeds.keys(), "Wrong task set")
    last, peaks, timings = 0., [], []
    for batch in batches:
        for name in batch:
            task, seed = tasks[name], seeds[name]
            device, = assignments[name]
            role = "cpu" if device == "cpu" else "accelerator"
            a, b = task["start_seconds"], task["end_seconds"]
            _number(a, "start")
            _number(b, "end")
            _require(last <= a < b <= elapsed, "Invalid task interval")
            _same([task["resources"], task["quality_ok"], task["retries"]], [[device], True, 0], "task")
            attempt, = task["attempts"]
            _same([attempt[k] for k in ("attempt", "start_seconds", "end_seconds", "elapsed_seconds",
                                         "failure", "error_type", "quality_ok")],
                  [1, a, b, b - a, None, None, True], "attempt")
            result = attempt["result"]
            _integer(result["peak_rss_bytes"], "worker peak RSS")
            peaks.append(result["peak_rss_bytes"])
            job = result["run"]
            _same([result["quality_ok"], job["status"], job["file"], job["device"]],
                  [True, 0, f"{row['label']}-{seed}.json", role], "result")
            _number(job["start_s"], "child start")
            _number(job["end_s"], "child end", positive=True)
            _require(0 < job["end_s"] - job["start_s"] <= b - a, "Training outside callback window")
            timings.append(_job(job, seed, name, job, device, settings, shared, initial))
        _require(max(tasks[t]["start_seconds"] for t in batch) < min(tasks[t]["end_seconds"] for t in batch)
                 or selected == "series", "No overlap")
        last = max(tasks[t]["end_seconds"] for t in batch)
    if selected == "series":
        _require([r["task"] for r in details] == list(TASKS), "Wrong execution order")
        first, second = details
        job1, job2 = [r["attempts"][0]["result"]["run"] for r in details]
        _require(first["end_seconds"] <= second["start_seconds"] and job1["end_s"] <= job2["start_s"]
                 and peaks[0] <= peaks[1], "Series tasks overlap or RSS high-water mark decreased")
        _same(report["series"], dict(startup_seconds=first["start_seconds"],
                                     cleanup_seconds=elapsed-second["end_seconds"], failure=None, error_type=None),
              "series startup or cleanup")
    else:
        _require("series" not in report, "Unexpected series times")
    return timings, peaks


def _reference_estimates(plan):
    """Which fixed placements could be priced at submission, before running the controls?"""
    # Independent and mixed may describe the same waves as single. The
    # optimizer may also discard a valid but slower overlap from both plans.
    estimates = {}
    for kind, name in (("single", "fresh"), ("series", "series")):
        if plan["plans"][kind] is not None:
            estimates[name] = plan["plans"][kind]["makespan_seconds"]
    info = plan["history"]
    pair, = (row for row in info["coverage"] if len(row["assignments"]) == 2)
    if pair["eligible"]:
        measured, = (row for row in info["observations"] if row["assignments"] == pair["assignments"])
        estimates["parallel"] = measured["seconds"]
    return estimates


def _summary(groups):
    times = {name: sum(g["runs"][name]["seconds"] for g in groups)
             for name in ("auto", "fresh", "series", "parallel")}
    gaps = [g["gap_percent"] for g in groups]
    autos = [g["runs"]["auto"] for g in groups]
    return dict(seconds=times, requests=len(groups), planned=sum(g["fallback"] is None for g in autos),
                manual=sum(g["fallback"] is not None for g in autos),
                automatic_choices=dict(Counter(r["selected"] for r in autos if r["fallback"] is None)),
                executed=dict(Counter(r["placement"] for r in autos)),
                planning_seconds=sum(r["plan_s"] + r["rejected_s"] for r in autos),
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                saved_vs_fresh_percent=100 * (1 - times["auto"]/times["fresh"]),
                fastest_eligible_sum=sum(g["runs"][g["best"]]["seconds"] for g in groups))


def _replay(data):
    from benchmarks.check_cpu_load import _progress
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _settings
    from benchmarks.run_qwen_history import quality
    from benchmarks.run_qwen_scheduling import PROTOCOLS

    protocol = data["protocol"]
    _digest(data)
    _require(protocol in PROTOCOLS and data["complete"] is True and data["errors"] == [],
             "Incomplete Qwen scheduling study")
    protocol_groups = PROTOCOLS[protocol]
    workers, key = data["workers"], data["context"]
    _integer(workers, "background workers")
    _require(workers <= 6 and (protocol != "qwen-scheduling-matched-v1" or workers == 6),
             "Invalid background load")
    _hash(key, "experiment context")
    settings = _settings(data)
    profiles, controls = defaultdict(list), defaultdict(list)
    shared, initial, cpus = defaultdict(set), defaultdict(set), set()
    records = data["records"]
    _require(type(records) is list and len(records) == sum(len(g[3]) for g in protocol_groups), "Incomplete submissions")
    timeline = Timeline(data) if "retention" in data else None
    tagged = tracks_changes(records)
    held, collection, checks = [], [], {}
    offset = jobs = 0
    for idx, (seeds, pressure, limit, order) in enumerate(protocol_groups):
        runs = {}
        block = records[offset:offset+len(order)]
        for row, kind in zip(block, order, strict=True):
            _same([row[k] for k in ("index", "seeds", "kind", "label", "limit", "launched")],
                  [idx, list(seeds), kind, f"{offset:02d}-{kind}", limit, True], "order or launch")
            offset += 1
            wall = row["wall_s"]
            _number(wall, "wall time", positive=True)
            if pressure:
                _require(set(row["pressure"]) == {"start", "end"}, "Incomplete pressure")
                _progress(row["pressure"]["start"], row["pressure"]["end"], wall, workers)
            else:
                _require("pressure" not in row, "Unexpected background load")
            collecting = kind.startswith("collect_")
            source = profiles if collecting or kind == "auto" else controls
            expired = bool(timeline and kind == "auto" and timeline.filter(offset-1, row, source, planning=True))
            selected, assignments, batches = _choice(row, key, settings, source, cpus, expired=expired)
            phases, peaks = _work(row, settings, selected, assignments, batches, shared, initial)
            before, after, status = _history(row, key, settings, batches, source, cpus,
                                             timeline=timeline, index=offset-1, tagged=tagged)
            jobs += len(phases)
            if selected == "series":
                placement = "series"
            elif len(assignments) == 1:
                placement = "cpu"
            elif any(len(b) > 1 for b in batches):
                placement = "parallel"
            else:
                placement = "fresh" if len(set(assignments.values())) == 1 else "split_serial"
            if kind == "auto" and limit:
                _require(selected == "series" or all(len(b) <= limit for b in batches), "Concurrency limit exceeded")
            item = dict(label=row["label"], seconds=wall, plan_s=row["plan_s"], rejected_s=row["rejected_s"],
                        fallback=row["fallback"], selected=selected, placement=placement,
                        before=before, after=after, status=status, worker_peak_rss_bytes=peaks,
                        phases=phases, series=row["execution"].get("series"))
            if kind == "auto":
                plan = row["plan"]
                hist = plan["history"]
                item.update(decision=plan["selected"], reason=plan["reason"], forecast=hist["forecast"],
                            reference_estimates_seconds=_reference_estimates(plan),
                            planning_load=hist["cpu_load"]["status"], history_status=hist["status"],
                            evidence=hist["series"])
            if collecting:
                collection.append(item)
            runs[kind] = item
        checks[str(seeds[0])] = quality(block)
        if "auto" in runs:
            eligible = ("fresh", "series") if limit == 1 else ("fresh", "series", "parallel")
            best = min(eligible, key=lambda k: runs[k]["seconds"])
            gap = 100 * (runs["auto"]["seconds"] / runs[best]["seconds"] - 1)
            held.append(dict(seeds=list(seeds), pressure=pressure, limit=limit, runs=runs,
                             best=best, gap_percent=gap))
    _same(data["quality"], checks, "pairwise quality")
    comparisons = [q for group in checks.values() for q in group]
    expected = sum(len(group[0]) for group in protocol_groups)
    _require(len(initial) == expected and all(len(v) == 1 for v in initial.values()) and
             len(set.union(*initial.values())) == expected, "Wrong number of initial adapters or seed mismatch")
    _require(len(cpus) == 1 and workers <= next(iter(cpus))*3//5, "Different hosts or excessive CPU load")
    _require(len(shared) == 3 and all(len(v) == 1 for v in shared.values()), "Different fixture or host")
    counts = {
        "qwen-scheduling-v1": (43, 4, 6, 48),
        "qwen-scheduling-limit-v1": (14, 1, 3, 12),
        "qwen-scheduling-matched-v1": (27, 2, 6, 24),
    }
    _require((jobs, len(held), len(collection), len(comparisons)) == counts[protocol]
             and all(q["quality_ok"] for q in comparisons), "Incomplete work or quality failure")
    unrestricted = [g for g in held if not g["limit"]]
    return dict(training_runs=jobs, scheduled_jobs=len(initial), comparisons=len(comparisons),
                expired_entries=timeline.expired if timeline else None,
                max_difference=max(q["max_abs_difference"] for q in comparisons),
                max_validation_difference=max(q["validation_loss_difference"] for q in comparisons),
                collection_seconds=sum(r["seconds"] for r in collection), collection=collection,
                groups=held, overall=_summary(held),
                unrestricted=_summary(unrestricted) if unrestricted else None)


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid Qwen scheduling study ({type(exc).__name__})") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-scheduling-m5.json"))
    p.add_argument("--export-with-retention", type=Path,
                   help="Read the adjacent history and controls databases and export a verified new file")
    args = p.parse_args(argv)
    try:
        data = _load(args.input)
        if args.export_with_retention:
            with _offline_package(_PACKAGE):
                data = attach(data, args.input.parent)
        result = replay(data)
        if args.export_with_retention:
            write_json_atomic(args.export_with_retention, data, overwrite=False, trailing_newline=True)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
