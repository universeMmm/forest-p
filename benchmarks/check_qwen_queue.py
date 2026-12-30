"""Audit the mixed-length Qwen queue, its held-out jobs and costs without training."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_cpu_load import _observation, _progress
from benchmarks.check_profile_reuse import _same
from benchmarks.check_qwen_history import _run
from benchmarks.check_qwen_profiles import _expected, _placement
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.scheduling_retention import decision as checked_decision
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_phases import phase_seconds
from benchmarks.run_qwen_history import TASKS, options, quality
from benchmarks.run_qwen_queue import CHANGED, GROUPS, PLANNED, STEPS, TARGETS, eligible
from benchmarks.summarize_qwen_trials import _load
from forest_p._experiment_history import _member, _observed, _obsolete_overlaps, _summaries


def _settings(data):
    settings = data["settings"]
    _require(settings["accelerator"] in ("mps", "cuda:0"), "Unsupported accelerator")
    _hash(settings["model_sha256"], "weights")
    for key in ("train", "validation"):
        _hash(settings["fixture"][key], key)
    _same(settings, dict(model_sha256=settings["model_sha256"], fixture=settings["fixture"],
                         task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=4,
                         accelerator=settings["accelerator"], max_length=64, microbatch_size=1,
                         batch_size=2, lr=.0001), "study settings")
    return settings


def _coverage(info, accel):
    """Independent calculation for the three solo options and the only eligible pair."""
    rows = []
    unavailable = info["status"] if info["status"].startswith("cpu_load_") else None
    first, second = TASKS
    for group in ({first: [d]} for d in sorted(("cpu", accel))):
        rows.append(group)
    rows.extend([{second: [accel]}, {first: ["cpu"], second: [accel]}])
    result, blockers = [], []
    for group in rows:
        obs = next((r for r in info["observations"] if r["assignments"] == group), {})
        count = obs.get("samples", 0)
        if len(group) == 1:
            reason = unavailable or (None if count else "missing_duration")
            if reason and (group.get(first) == ["cpu"] or second in group):
                blockers.extend(group)
            needed = 1 - min(1, count)
        else:
            reason = unavailable or obs.get("rejection")
            if not obs and not reason:
                reason = "missing_overlap"
            if not reason and blockers:
                reason = "ineligible_assignment"
            needed = max(0, 2 - count)
        result.append(dict(assignments=group, samples=count, eligible=reason is None,
                           needed=None if unavailable else needed, reason=reason,
                           blocked_by=sorted(blockers) if len(group) > 1 else []))
    return result


def _decision(row, context, accel, history, cpus):
    kind = row["kind"]
    plan = row["plan"]
    decision, rejected = row["plan_s"], row["rejected_s"]
    _number(decision, "planning duration")
    _number(rejected, "rejection duration")
    fallback = row["fallback"]
    if kind in PLANNED:
        load = plan["history"]["cpu_load"]
        state = _observation(load, cpus)
        expected = _expected(context, history, accel, load)
        info = expected["history"]
        del info["seal"]
        info["coverage"] = _coverage(info, accel)
        info["seal"] = _digest(expected)
        _same(checked_decision(plan), expected, "estimated costs, coverage or selection")
        _require(decision >= load["seconds"], "Planning excludes sampling time")
        if kind == "auto" and plan["selected"] is not None:
            if fallback is None:
                devices, parallel = _placement(plan)
                _require(rejected == 0, "Unexplained submission delay")
                return devices, parallel, plan["selected"], state
            _require(fallback in CHANGED and fallback != f"CPU load changed to {state}. Plan again."
                     and rejected > 0, "Invalid replan reason")
        else:
            _require(fallback == ("no_estimate" if kind == "auto" else None) and rejected == 0,
                     "Unexpected fallback")
    else:
        _require(plan is None and decision == rejected == 0 and fallback is None, "Controls accessed history")
    if kind in ("parallel", "pair"):
        return ["cpu", accel], True, "assigned", None
    if kind == "helper":
        return ["cpu"], False, "assigned", None
    return [accel] * len(row["seeds"]), False, "assigned", None


def _outcomes(context, previous, additions, batches, assignments, status):
    ids = {_member(context, t, g): (t, tuple(g)) for t, g in assignments.items()}
    prior = _summaries(previous, ids)
    outcomes = []
    for names, obs in zip(batches, additions, strict=True):
        group = {t: assignments[t] for t in names}
        cost = prior.get(tuple(sorted((t, tuple(g)) for t, g in group.items())), {}).get("seconds")
        changed = False if cost is None else abs(obs["seconds"] - cost) > .15 * cost
        ok = status == "recorded"
        outcomes.append(dict(assignments=group, accepted=ok, reason=None if ok else status, failures={},
                             timing_changed=changed if ok else None))
    return outcomes


def _pressure(row, tasks, processes, workers):
    if workers is None or row["index"] != 0:
        _require("pressure" not in row, "Unscheduled competition")
        return None, 0.
    load = row["pressure"]
    _require(set(load) == {"start", "end", "stop_s", "joined_s"}, "Unexpected competition fields")
    for key in ("stop_s", "joined_s"):
        _number(load[key], key, positive=True)
    finish = processes[0][1]
    _require(finish <= load["stop_s"] <= load["joined_s"] <= processes[1][0],
             "Competition crossed a process boundary")
    progress = _progress(load["start"], load["end"], finish, workers)
    # Joining is part of the first callback, which ends before any middle sample.
    return progress, load["joined_s"] - tasks[0]["end_seconds"]


def _receipt(result, context, store, cpus, assignments, batches, start, end, between):
    measures = result["history"]["cpu_load"]
    marks = measures.get("between", [])
    states = [start]
    sampling = 0.
    if between:
        _require(type(marks) is list and len(marks) == len(batches) - 1, "Wrong number of boundaries")
        tasks = {t["task"]: t for t in result["tasks"]}
        for i, mark in enumerate(marks):
            _require(set(mark) == {"start_seconds", "end_seconds", "reading"}, "Unexpected boundary fields")
            a, b = mark["start_seconds"], mark["end_seconds"]
            _number(a, "sample start")
            _number(b, "sample end")
            states.append(_observation(mark["reading"], cpus))
            _require(max(tasks[t]["end_seconds"] for t in batches[i]) <= a < b
                     <= min(tasks[t]["start_seconds"] for t in batches[i + 1])
                     and b - a + 1.e-9 >= mark["reading"]["seconds"], "Invalid boundary interval")
            sampling += b - a
    states.append(end)
    additions = _observed(context, result, batches, between=marks if between else None)
    _require(abs(sum(a["seconds"] for a in additions) + sampling - result["makespan_seconds"]) < 1.e-8,
             "Sampling or work counted twice")
    profiles, statuses, outcomes, writes = [], [], [], {}
    for i, batch in enumerate(batches):
        a, b = states[i:i + 2] if between else (start, end)
        status = ("cpu_load_changed" if a != b else
                  "recorded" if a in ("clear", "busy") else "cpu_load_" + a)
        saved = status == "recorded"
        outcome, = _outcomes(context, store.get(a, []), [additions[i]], [batch], assignments, status)
        if between:
            outcome["profile"] = a if saved else None
        if saved:
            writes.setdefault(a, []).append(additions[i])
        statuses.append(status)
        profiles.append(a if saved else None)
        outcomes.append(outcome)
    status = statuses[0] if len(set(statuses)) == 1 else ("partial" if writes else "cpu_load_changed")
    count = statuses.count("recorded")
    expected = dict(status=status, batches=count, cpu_load=measures, outcomes=outcomes)
    if between:
        expected["sampling_seconds"] = sampling
    _same(result["history"], expected, "observations written")
    for profile, rows in writes.items():
        previous = store[profile]
        retired = set(_obsolete_overlaps(previous, rows))
        store[profile] = list(reversed(rows)) + [r for i, r in enumerate(previous) if i not in retired]
    return dict(status=status, timing_changes=sum(r["timing_changed"] is True for r in outcomes),
                saved=count, profiles=profiles, middle=states[1:-1], batches=len(batches),
                same_endpoints_saved=len(batches) if start == end and start in ("clear", "busy") else 0,
                sampling_seconds=sampling)


def _record(row, settings, context, stores, cpus, scenarios, *, workers=None,
            decide=_decision, competition=_pressure):
    accel = settings["accelerator"]
    store = stores[row["directory"]]
    between = row["directory"] == "between"
    devices, parallel, selected, planned_load = decide(row, context, accel, store, cpus)
    result = row["execution"]
    measures = result["history"]["cpu_load"]
    start, end = [_observation(measures[k], cpus) for k in ("before", "after")]
    keys = {"before", "between", "after"} if between else {"before", "after"}
    _require(set(measures) == keys, "Unexpected sampling")
    _require(not planned_load or planned_load == start, "Stale plan dispatched")
    duration = result["makespan_seconds"]
    wall = row["wall_s"]
    _number(wall, "wall", positive=True)
    _number(duration, "makespan", positive=True)
    _same([result[k] for k in ("selected", "quality_ok", "retries", "failed_attempts", "failed_tasks")],
          [selected, True, 0, 0, []], "execution status")
    lower = row["plan_s"] + row["rejected_s"] + measures["before"]["seconds"]
    upper = wall - duration - measures["after"]["seconds"]
    names = TASKS[:len(devices)]
    tasks = result["tasks"]
    _require(len(tasks) == len(devices) == len(row["seeds"]), "Wrong number of jobs")
    processes, phases = [], []
    for task, name, seed, device in zip(tasks, names, row["seeds"], devices, strict=True):
        run, scenario = _run(task, name, seed, device, row["launch_label"], settings, duration,
                             steps=STEPS[name], accept=partial(eligible, task=name))
        start_s, end_s = run["start_s"], run["end_s"]
        lower = max(lower, end_s - task["end_seconds"])
        upper = min(upper, start_s - task["start_seconds"])
        processes.append((start_s, end_s))
        phases.append(phase_seconds(run["report"], end_s - start_s))
        # Both tasks use the same source and the same first 16 batches.
        scenario["contract"].pop("steps")
        scenarios[name].add(_digest(scenario["tokens"]))
        scenario["tokens"] = scenario["tokens"][:16]
        scenarios["shared"].add(_digest(scenario))
    pressure, joined = competition(row, tasks, processes, workers)
    _require(max(lower, joined) <= upper + 1.e-9, "No common dispatch offset for task and process windows")
    if len(tasks) == 2:
        for (a, b), (c, d) in (processes, [(t["start_seconds"], t["end_seconds"]) for t in tasks]):
            _require(max(a, c) < min(b, d) if parallel else b <= c, "Unexpected overlap or serial order")
    batches = [list(names)] if parallel else [[t] for t in names]
    receipt = _receipt(result, context, store, cpus, dict(zip(names, ([d] for d in devices))),
                       batches, start, end, between)
    if workers is not None:
        receipt["pressure"] = pressure
        receipt["process_phases"] = phases
    else:
        receipt = {key: receipt[key] for key in ("status", "timing_changes")}
    info = row["plan"]["history"] if row["plan"] else {}
    return dict(kind=row["kind"], seconds=wall, devices=devices, parallel=parallel,
                before=start, after=end, plan_s=row["plan_s"], fallback=row["fallback"],
                decision=selected, coverage=info.get("coverage"), forecast=info.get("forecast"),
                **receipt)


def _replay(data):
    _digest(data)
    _require(data["complete"] is True and data["errors"] == [], "Incomplete or failed queue")
    settings = _settings(data)
    records = data["records"]
    _require(isinstance(records, list) and len(records) == sum(len(kinds) for _, kinds in GROUPS),
             "Wrong number of submissions")
    context = records[0]["plan"]["history"]["context"]
    _hash(context, "history context")
    stores = {d: dict(clear=[], busy=[]) for d in ("history", "controls")}
    cpus, scenarios = set(), {k: set() for k in (*TASKS, "shared")}
    queue, groups, checks = [], [], {}
    scheduled = set()
    position = launches = 0
    for i, (seeds, order) in enumerate(GROUPS):
        block = records[position:position + len(order)]
        reports = {}
        for kind, row in zip(order, block, strict=True):
            folder = "history" if kind in PLANNED else "controls"
            _same([row[k] for k in ("index", "seeds", "kind", "directory", "launch_label")],
                  [i, list(seeds), kind, folder, f"{position:02d}-{kind}"], "queue order or control isolation")
            reports[kind] = _record(row, settings, context, stores, cpus, scenarios)
            if folder == "history":
                _require(scheduled.isdisjoint(seeds), "A planned seed was resubmitted")
                scheduled.update(seeds)
            position += 1
            launches += len(seeds)
        checks[str(seeds[0])] = quality(block)
        if i < 4:
            method, = [k for k in order if k != "control"]
            queue.append(dict(seeds=list(seeds), planned=reports[method], control=reports["control"]))
        else:
            fastest = min(("control", "parallel"), key=lambda k: reports[k]["seconds"])
            auto, best = reports["auto"], reports[fastest]
            groups.append(dict(seeds=list(seeds), runs=reports, fastest=fastest,
                               same_schedule=all(auto[k] == best[k] for k in ("devices", "parallel")),
                               gap_percent=100 * (auto["seconds"] / best["seconds"] - 1)))
    _require(len(cpus) == 1 and all(len(s) == 1 for s in scenarios.values()),
             "Different devices, inputs or training contracts")
    _same(data["quality"], checks, "pairwise quality")
    pairs = [c for values in checks.values() for c in values]
    _require(len(scheduled) == 11 and launches == 26 and len(pairs) == 19
             and all(c["quality_ok"] for c in pairs), "Incomplete or mismatched training")
    first = {name: sum(q[name]["seconds"] for q in queue) for name in ("planned", "control")}
    held = {name: sum(r["runs"][name]["seconds"] for r in groups) for name in ("auto", "control", "parallel")}
    total = dict(planned=first["planned"] + held["auto"], control=first["control"] + held["control"])
    gaps = [r["gap_percent"] for r in groups]
    return dict(training_runs=launches, scheduled_jobs=len(scheduled), controls=launches - len(scheduled),
                comparisons=len(pairs), max_difference=max(c["max_abs_difference"] for c in pairs),
                max_validation_difference=max(c["validation_loss_difference"] for c in pairs),
                queue=queue, groups=groups, initial_seconds=first, held_seconds=held, total_seconds=total,
                saved_vs_control_percent=100 * (1 - total["planned"] / total["control"]),
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                fallbacks=sum(g["runs"]["auto"]["fallback"] is not None for g in groups),
                matching_placements=sum(g["same_schedule"] for g in groups))


def replay(data):
    try:
        report = _replay(data)
        _digest(report)
        return report
    except (KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(f"Invalid Qwen queue record ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-queue-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
