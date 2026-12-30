"""Offline comparison of Qwen submissions using the same history under two lifetimes.

Read a completed run_qwen_recency.py report. Rebuild each database in insertion
order from validated callbacks. Never open the host database, sample the CPU
or use held-out outcomes to create an estimate.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_scheduling import _choice, _history, _reference_estimates, _summary, _work
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.scheduling_retention import tracks_changes
from benchmarks.summarize_qwen_trials import _load


FIXED = ("fresh", "series", "parallel")


def _window(value, lower, upper):
    _require(type(value) is list and len(value) == 2, "Missing time window")
    start, end = value
    _number(start, "window start")
    _number(end, "window end")
    _require(lower <= start <= end <= upper, "Out-of-order system time")
    return start, end


def _database_digest(rows, context):
    from forest_p._experiment_history import _digest as profile_key
    from forest_p._experiment_store import encoded_signature

    return _digest([[stamp, profile_key([context, state]), encoded_signature(entry),
                     entry["seconds"], int(entry["quality_ok"]), entry["retries"]]
                    for stamp, state, entry in rows])


def _visible(rows, state, window, age):
    """Keep the full database separate from the newest-first, visible subset."""
    lo, hi = window
    profiles = defaultdict(list)
    expired = 0
    for stamp, profile, entry in reversed(rows):
        if profile != state:
            continue
        _require(stamp <= lo, "Future observations in copied history")
        if lo - stamp > age:
            expired += 1
        else:
            _require(hi - stamp <= age, "History expiry during the planning window is ambiguous")
            profiles[state].append(entry)
    return profiles, expired


def _store(row, rows, context, settings, batches, cpus, *, tagged=False):
    """Replay transactional retirement while retaining expired rows in the SQL digest."""
    info = row["execution"]["history"]
    state = info["cpu_load"]["before"]["status"]
    stamp = row["commit_s"]
    if stamp is None:
        visible = defaultdict(list)
    else:
        _number(stamp, "database commit")
        lo = row["plan_window_s"][1] if row["plan_window_s"] else row["window_s"][0]
        _require(lo <= stamp <= row["window_s"][1], "Commit outside execution")
        visible, _ = _visible(rows, state, (stamp, stamp), row["max_age_seconds"])
    previous = visible[state]
    before, after, status = _history(row, context, settings, batches, visible, cpus, tagged=tagged)
    _require((status == "recorded") == (stamp is not None), "Unexpected or missing commit")
    if stamp is not None:
        # _history leaves newly committed rows first, followed by surviving
        # pre-existing objects. Only explicitly retired rows disappear.
        n = len(batches)
        retired = set(map(id, previous)).difference(map(id, visible[state][n:]))
        rows[:] = [r for r in rows if id(r[2]) not in retired]
        rows.extend((stamp, state, entry) for entry in reversed(visible[state][:n]))
    _require(_database_digest(rows, context) == row["output_digest"], "Unmatched database write")
    return before, after, status


def _placement(selected, assignments, batches):
    if selected == "series":
        return "series"
    if len(assignments) == 1:
        return "cpu"
    if any(len(b) > 1 for b in batches):
        return "parallel"
    return "fresh" if len(set(assignments.values())) == 1 else "split_serial"


def _sessions(report, batches, phases):
    """Expose load/train phases and the process boundaries actually observed.

    Each ordinary callback encloses its own session. In a series the common
    process starts and stops outside the callback windows. For parallel work
    do not add the two sessions together to get a wall duration.
    """
    tasks = {t["task"]: t for t in report["tasks"]}
    series = report.get("series")
    sessions = []
    for name, phases_s in zip((t for batch in batches for t in batch), phases, strict=True):
        item = tasks[name]
        run = item["attempts"][0]["result"]["run"]
        duration = item["end_seconds"] - item["start_seconds"]
        if series:
            _require(run["end_s"] <= item["end_seconds"], "Series task exceeds parent clock")
            launch = exit_s = None
        else:
            launch, exit_s = run["start_s"], duration - run["end_s"]
            _require(exit_s >= 0, "Worker session exceeds calling task")
        sessions.append(dict(task=name, device=item["resources"][0], callback_s=duration,
                             launch_s=launch, exit_and_dispatch_s=exit_s, phases=phases_s))
    return sessions


def _submission(row, rows, context, settings, cpus, shared, initial, workers, *, tagged=False):
    from benchmarks.check_cpu_load import _progress

    wall = row["wall_s"]
    pressure = row["pressure"]
    _require(set(pressure) == {"start", "end"}, "Missing pressure evidence")
    _progress(pressure["start"], pressure["end"], wall, workers)
    _require(row["input_digest"] == _database_digest(rows, context), "Unexpected input history")
    profiles, expired = defaultdict(list), 0
    if row["kind"] == "auto":
        window = _window(row["plan_window_s"], *row["window_s"])
        if row["arm"] == "expired":
            _require(all(window[0] - stamp > row["max_age_seconds"] for stamp, _, _ in rows),
                     "Deliberate expiry not established before planning")
        info = row["plan"]["history"]
        state = info["cpu_load"]["status"]
        profiles, expired = _visible(rows, state, window, row["max_age_seconds"])
        newest = next((stamp for stamp, profile, _ in reversed(rows) if profile == state), None)
        age_bounds = None if newest is None else [t - newest for t in window]
        # dev12 had no measured age. Newer reports record it inside the
        # sealed plan, so it must agree with the original commit and read interval.
        if "window" in info and age_bounds is not None:
            age = info["window"]["newest_age_seconds"]
            _number(age, "newest age")
            _require(age_bounds[0] <= age <= age_bounds[1], "Reported age outside the planning window")
    else:
        _require(row["plan_window_s"] is None, "Unexpected planning on a fixed assignment")
    selected, assignments, batches = _choice(row, context, settings, profiles, cpus, expired=bool(expired))
    phases, peaks = _work(row, settings, selected, assignments, batches, shared, initial)
    before, after, status = _store(row, rows, context, settings, batches, cpus, tagged=tagged)
    report = row["execution"]
    item = dict(label=row["label"], selected=selected, placement=_placement(selected, assignments, batches),
                plan_s=row["plan_s"], rejected_s=row["rejected_s"], fallback=row["fallback"],
                seconds=wall, execution_s=report["makespan_seconds"], before=before, after=after,
                status=status, worker_peak_rss_bytes=peaks, series=report.get("series"),
                sessions=_sessions(report, batches, phases))
    if row["kind"] == "auto":
        plan = row["plan"]
        forecast = info["forecast"]
        error = None
        if row["fallback"] is None:
            error = 100 * (item["execution_s"] / forecast["seconds"] - 1)
        item.update(decision=plan["selected"], reason=plan["reason"], planning_load=state,
                    history_status=info["status"], max_age_seconds=row["max_age_seconds"],
                    newest_age_bounds_s=age_bounds, visible_entries=len(profiles[state]), expired_entries=expired,
                    reference_estimates_seconds=_reference_estimates(plan), forecast=forecast,
                    execution_gap_vs_forecast_percent=error)
    return item


def _totals(groups, arm):
    """Reuse the paired comparison with one arm at a time, without pooling controls."""
    totals = _summary([dict(best=g["best"], gap_percent=g["gap_percent"][arm],
                            runs=dict(g["runs"], auto=g["runs"][arm])) for g in groups])
    totals["seconds"][arm] = totals["seconds"].pop("auto")
    return totals


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _settings
    from benchmarks.run_qwen_history import quality
    from benchmarks.run_qwen_recency import GROUPS, PROTOCOL, TTL, WORKERS

    _digest(data)
    _same([data[k] for k in ("protocol", "workers", "complete", "errors")],
          [PROTOCOL, WORKERS, True, []], "study protocol or completion")
    context = data["context"]
    _hash(context, "experiment context")
    settings = _settings(data)
    _require(set(settings["fixture"]) == {"train", "validation"}, "Wrong data fixture")
    records = data["records"]
    tagged = tracks_changes(records)
    _require(type(records) is list and len(records) == sum(map(len, GROUPS)), "Incomplete submissions")
    cpus, initial, shared = set(), defaultdict(set), defaultdict(set)
    groups, checks = [], {}
    previous_end = 0.
    offset = jobs = 0
    for index, protocol in enumerate(GROUPS):
        collection, inputs, runs = [], [], {}
        block = records[offset:offset+len(protocol)]
        for row, (arm, seeds) in zip(block, protocol, strict=True):
            kind = "auto" if arm in TTL else arm
            age = TTL.get(arm, TTL["recent"])
            _same([row[k] for k in ("index", "arm", "kind", "seeds", "label", "limit", "launched",
                                    "max_age_seconds")],
                  [index, arm, kind, list(seeds), f"{offset:02d}-{arm}", None, True, age], "submission identity")
            offset += 1
            _, previous_end = _window(row["window_s"], previous_end, float("inf"))
            # Only independent collection writes may seed the two copies.
            # A held-out control cannot affect either schedule, even if run first.
            collecting = arm.startswith("collect_")
            rows = inputs if collecting else inputs.copy() if arm in TTL else []
            item = _submission(row, rows, context, settings, cpus, shared, initial, WORKERS, tagged=tagged)
            jobs += len(item["sessions"])
            if collecting:
                collection.append(item)
            else:
                runs[arm] = item
        held = next(list(seeds) for arm, seeds in protocol if arm in TTL)
        for key in {r["seeds"][0] for r in block}:
            checks[str(key)] = quality(r for r in block if r["seeds"][0] == key)
        best = min(FIXED, key=lambda arm: runs[arm]["seconds"])
        gaps = {arm: 100 * (runs[arm]["seconds"] / runs[best]["seconds"] - 1) for arm in TTL}
        groups.append(dict(seeds=held, runs=runs, best=best, gap_percent=gaps, collection=collection,
                           collection_seconds=sum(r["seconds"] for r in collection)))
    _same(data["quality"], checks, "quality comparisons")
    comparisons = [q for group in checks.values() for q in group]
    _require(len(cpus) == 1 and WORKERS <= next(iter(cpus))*3//5, "Multiple hosts or excessive CPU pressure")
    _require(len(shared) == 3 and all(len(v) == 1 for v in shared.values()), "Different inputs or host")
    _require(len(initial) == 18 and all(len(v) == 1 for v in initial.values())
             and len(set.union(*initial.values())) == len(initial), "Missing or repeated seed initializers")
    _require(jobs == 34 and len(comparisons) == 40 and all(q["quality_ok"] for q in comparisons),
             "Incomplete work or failed quality gate")
    return dict(training_runs=jobs, scheduled_jobs=len(initial), comparisons=len(comparisons),
                max_difference=max(q["max_abs_difference"] for q in comparisons),
                max_validation_difference=max(q["validation_loss_difference"] for q in comparisons),
                collection_seconds=sum(g["collection_seconds"] for g in groups),
                groups=groups, overall={arm: _totals(groups, arm) for arm in TTL})


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid Qwen recency study ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-recency-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
