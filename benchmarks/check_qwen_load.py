"""Reconstruct CPU-aware Qwen plans, their evidence windows and paired quality offline."""

import argparse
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
from benchmarks.run_qwen_history import TASKS, options, quality
from benchmarks.summarize_qwen_trials import _load
from forest_p._experiment_history import _member, _observed, _summaries
from forest_p.experiments import ConcurrentEstimate, RunEstimate, plan_experiments


def _plan(archived, context, rows, accelerator, cpus):
    """Replay using only measured batches that were recorded before this call."""
    load = archived["history"]["cpu_load"]
    state = _observation(load, cpus)
    jobs = options(accelerator)
    identifiers = {_member(context, t, r.resources): (t, r.resources) for t in jobs for r in jobs[t]}
    solo, overlaps, observations = {}, [], []
    for mapping, item in sorted(_summaries(rows, identifiers).items()):
        reason = item["rejection"]
        if state != "clear" and any("cpu" in group for _, group in mapping):
            reason = "cpu_load_" + state
        observations.append(dict(assignments={t: list(group) for t, group in mapping},
                                 samples=item["samples"], seconds=item["seconds"], retries=0, rejection=reason))
        if not reason:
            if len(mapping) == 1:
                solo[mapping[0]] = item["seconds"]
            else:
                overlaps.append(ConcurrentEstimate(mapping, item["seconds"], True))
    forecast = {t: [RunEstimate(r.resources, solo[t, r.resources], True) if (t, r.resources) in solo else r
                    for r in jobs[t]] for t in jobs}
    expected = plan_experiments(forecast, concurrent=overlaps)
    expected["history"] = dict(status="hit", context=context, snapshot=_digest(rows),
                               observations=observations, cpu_load=load)
    expected["history"]["seal"] = _digest(expected)
    _same(checked_decision(archived), expected, "CPU-aware plan, history or seal")
    selected = expected["selected"]
    _require(selected is not None, "Expected an eligible accelerator schedule")
    choice = expected["plans"][selected]
    devices = {task["task"]: task["resources"][0] for task in choice["schedule"]}
    parallel = (max(task["start_seconds"] for task in choice["schedule"])
                < min(task["end_seconds"] for task in choice["schedule"]))
    return dict(selected=selected, devices=[devices[t] for t in TASKS], status=state,
                parallel=parallel, predicted_s=choice["makespan_seconds"])


def _load_receipt(record, count, cpus):
    info = record["execution"]["history"]["cpu_load"]
    states = [_observation(info[key], cpus) for key in ("before", "after")]
    status = next(("cpu_load_" + s for s in states if s != "clear"), "recorded")
    _require(set(info) == {"before", "after"}, "Extra CPU readings")
    return dict(status=status, cpu_load=info, batches=count if status == "recorded" else 0)


def _verify_record(record, index, kind, attempt, settings, context, rows, scenarios, cpus, workers):
    pressure = index in (1, 2)
    label = kind if attempt == 1 else f"{kind}-{attempt}"
    _require(record["launch_dir"] == ("controls" if index and kind != "auto" else "."),
             "Control and automatic results must be isolated")
    _same([record[k] for k in ("index", "kind", "attempt", "launch_label", "pressure", "seeds")],
          [index, kind, attempt, label, pressure, [52521 + index * 2, 52522 + index * 2]],
          "execution order, pressure or seeds")
    accel = settings["accelerator"]
    devices = {"serial": [accel, accel], "cpu": ["cpu"], "pair": ["cpu", accel]}
    selected = "assigned"
    predicted, plan_status = None, None
    _number(record["plan_s"], "plan duration")
    _number(record["wall_s"], "wall time", positive=True)
    rejections = record["rejections"]
    _require(type(rejections) is list and len(rejections) <= 1, "Unexpected replanning attempts")
    excluded = 0.
    if kind == "auto":
        prior_time = 0.
        for rejection in rejections:
            previous = _plan(rejection["plan"], context, rows, accel, cpus)
            _number(rejection["execute_s"], "rejected attempt", positive=True)
            _number(rejection["plan_s"], "first plan", positive=True)
            _require(rejection["plan_s"] >= rejection["plan"]["history"]["cpu_load"]["seconds"],
                     "Rejected plan excludes a load observation")
            _require(previous["status"] == "clear" and "cpu" in previous["devices"]
                     and rejection["error"] in _LOAD_ERRORS, "Invalid CPU replan")
            prior_time += rejection["plan_s"]
            excluded += rejection["execute_s"]
        decision = _plan(record["plan"], context, rows, accel, cpus)
        _require(record["plan_s"] >= prior_time + record["plan"]["history"]["cpu_load"]["seconds"],
                 "Planning time excludes a load observation")
        selected = decision["selected"]
        plan_status, predicted = decision["status"], decision["predicted_s"]
        resources = decision["devices"]
        _require(resources in (devices["serial"], devices["pair"]), "Unexpected automatic assignment")
    else:
        _require(record["plan"] is None and not rejections and record["plan_s"] == 0,
                 "Fixed assignments cannot use a plan")
        resources = devices[kind]
    _same(record["assignments"], {task: [d] for task, d in zip(TASKS, resources)}, "assigned devices")
    parallel = decision["parallel"] if kind == "auto" else kind == "pair"
    receipt = _load_receipt(record, 1 if parallel else len(resources), cpus)
    before, after = (receipt["cpu_load"][s] for s in ("before", "after"))
    if plan_status == "clear" and "cpu" in resources:
        _require(before["status"] == "clear", "Stale CPU assignment executed")
    elapsed = record["execution"]["makespan_seconds"] + record["plan_s"] + excluded
    _require(record["wall_s"] + 1.e-8 >= elapsed + before["seconds"] + after["seconds"],
             "Elapsed time excludes CPU sampling or execution")
    # Process timestamps are relative to the outer call. Exclude every interval
    # in which the scheduler could not have dispatched a training subprocess.
    window = dict(record, plan_s=record["plan_s"] + excluded + before["seconds"],
                  wall_s=record["wall_s"] - after["seconds"])
    batches = _execution(window, settings, resources, selected, parallel, scenarios,
                         expected_history=receipt, launch_label=label)
    start, end = record["competition_start"], record["competition_end"]
    if pressure:
        progress = _progress(start, end, record["wall_s"], workers)
    else:
        _require(start is None and end is None, "Unexpected CPU competition")
        progress = None
    if (index == 0 or kind == "auto") and receipt["status"] == "recorded":
        rows[:0] = reversed(_observed(context, record["execution"], batches))
    return dict(status=receipt["status"], selected=selected, resources=resources, parallel=parallel,
                wall_s=record["wall_s"],
                plan_s=record["plan_s"], predicted_s=predicted, plan_status=plan_status,
                before=before["status"], after=after["status"], replans=len(rejections),
                average_cores=progress["average_cores"] if progress else None)


_LOAD_ERRORS = {f"CPU load changed to {s}. Plan again." for s in ("busy", "uncertain", "unavailable")}


def _sentinel(row, baseline, workers, cpus):
    if "cpu" not in baseline["devices"]:
        _same(row, dict(skipped=True, rejected=False, callbacks=[], error=None, reason="no_cpu_assignment",
                        wall_s=0., competition_start=None, competition_end=None, before=None, after=None),
              "skipped stale plan check")
        return "skipped"
    _require(baseline["status"] == "clear", "An unqualified CPU plan escaped the load check")
    _number(row["wall_s"], "sentinel duration", positive=True)
    _progress(row["competition_start"], row["competition_end"], row["wall_s"], workers)
    for name in ("before", "after"):
        _observation(row[name], cpus)
    _require(row["rejected"] is True and row["skipped"] is False and row["callbacks"] == []
             and row["reason"] == "load_changed" and row["error"] in _LOAD_ERRORS and "execution" not in row,
             "Stale CPU plan reached a callback or rejection was not verified")
    return "rejected"


def _replay(data):
    _digest(data)
    settings = _training_settings(data)
    _require(data["complete"] is True and data["errors"] == [] and data["initial"] == "miss",
             "Expected a complete study from a cold start")
    _same([data["first_seed"], data["holdouts"], settings["cpu_threads"]], [52521, 3, 4],
          "study settings")
    _require(type(data["records"]) is list and 12 <= len(data["records"]) <= 18,
             "Missing or extra executions")
    workers = data["workers"]
    _integer(workers, "background workers")
    accel = settings["accelerator"]
    context = data["baseline"]["history"]["context"]
    _hash(context, "history context")
    cpus, scenarios, rows, groups = set(), set(), [], []
    _observation(data["initial_cpu_load"], cpus)
    records = iter(data["records"])
    costs, collected, runs, comparisons = [], [], 0, []
    _require(set(data["quality"]) == {"0", "1", "2", "3"}, "Unexpected quality group")
    for index in range(4):
        order = ("serial", "cpu", "pair") if not index else ("serial", "pair", "auto")
        group, reports = {}, []
        for kind in order[::-1] if index == 2 else order:
            if index == 0 and kind == "pair":
                _plan(data["before_overlap"], context, rows, accel, cpus)
            for attempt in range(1, 2 if index else 4):
                record = next(records)
                reports.append(record)
                result = _verify_record(record, index, kind, attempt, settings, context, rows,
                                        scenarios, cpus, workers)
                runs += len(result["resources"])
                if index:
                    group[kind] = result
                    break
                costs.append(result["wall_s"])
                collected.append(dict(kind=kind, attempt=attempt, **result))
                if result["status"] == "recorded":
                    break
            else:
                raise ValueError("No accepted collection attempt")
        checks = quality(reports)
        _same(data["quality"][str(index)], checks, "quality checks")
        _require(len(checks) >= (6 if index else 4) and all(c["quality_ok"] for c in checks),
                 "Same-seed trajectories or validation losses differ")
        comparisons.extend(checks)
        if not index:
            _same(data["collection_wall_s"], sum(costs), "cost of all collection attempts")
            baseline = _plan(data["baseline"], context, rows, accel, cpus)
            sentinel = _sentinel(data["stale_check"], baseline, workers, cpus)
            continue
        best = min(("serial", "pair"), key=lambda kind: group[kind]["wall_s"])
        auto = group["auto"]
        groups.append(dict(index=index, seeds=reports[0]["seeds"], pressure=index < 3,
                           runs=group, best=best, gap_percent=100 * (auto["wall_s"] / group[best]["wall_s"] - 1),
                           saved_vs_pair_percent=100 * (1 - auto["wall_s"] / group["pair"]["wall_s"])))
    _require(not list(records), "Unexpected training arm")
    final = _plan(data["final_plan"], context, rows, accel, cpus)
    _require(len(scenarios) == len(cpus) == 1 and workers <= min(6, min(cpus) * 3 // 5),
             "Different environments or unsupported CPU worker count")
    gaps = [case["gap_percent"] for case in groups if case["pressure"]]
    return dict(training_runs=runs, collection_s=sum(costs), collection=collected, baseline=baseline,
                stale_check=sentinel, final_plan=final, groups=groups, comparison_count=len(comparisons),
                pressure_median_gap_percent=median(gaps), pressure_worst_gap_percent=max(gaps),
                max_abs_difference=max(c["max_abs_difference"] for c in comparisons),
                max_validation_difference=max(c["validation_loss_difference"] for c in comparisons))


def replay(data):
    """Verify the original quality, decision order and timing boundaries with no local history."""
    try:
        result = _replay(data)
        _digest(result)
        return result
    except (StopIteration, AttributeError, IndexError, KeyError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid Qwen load study ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-load-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
