"""Verify fixed-budget Qwen series, launch counts, quality, wall times and RSS offline."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import _offline_package
from benchmarks.compare_qwen_cluster import _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_phases import phase_seconds
from benchmarks.summarize_qwen_trials import _load


_PACKAGE = Path(__file__).resolve().parents[1] / "python/forest_p/__init__.py"
_ARMS = ("fresh", "inline", "reuse", "parallel")
_METHODS = ("inline", "reuse")


def _window(row, total, earliest):
    a, b = row["start_s"], row["end_s"]
    _number(a, "start time")
    _number(b, "end time")
    _require(earliest <= a < b <= total, "Invalid start, duration, overlap or order")
    return a, b


def _job(job, seed, task, proc, device, settings, shared, initial):
    from benchmarks.run_qwen_queue import STEPS, eligible

    report = job["report"]
    row = dict(job, file=proc["file"], device=proc["device"], status=proc["status"])
    _integer(job["seed"], "job seed")
    _require(eligible(row, seed, device, task), "Wrong device, seed, updates or validation target")
    contract = report["contract"]
    worker, = report["workers"]
    _require(contract["steps"] == STEPS[task]
             and all(contract[k] == settings[k] for k in ("max_length", "batch_size", "lr"))
             and all(worker[k] == settings[k] for k in ("microbatch_size", "cpu_threads")),
             "Inconsistent model inputs or worker budget")
    phases = phase_seconds(report, job["end_s"] - job["start_s"])
    _require(phases["script_setup"] == 0., "Script overhead must be accounted for once per process")
    initial[seed].add(contract["initial_adapter_sha256"])
    common = {k: v for k, v in contract.items() if k not in ("initial_adapter_sha256", "steps", "seed", "devices")}
    tokens = [step["valid_tokens"] for step in report["history"]]
    shared[task].add(_digest(tokens))
    shared["fixture"].add(_digest([common, worker["torch"], worker["host_sha256"], tokens[:16],
                                  report["validation_tokens"], report["time_scope"], report["byte_scope"]]))
    return phases


def _record(row, settings, pressure, workers, shared, initial):
    from benchmarks.check_cpu_load import _progress
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_qwen_history import TASKS

    arm = row["arm"]
    wall = row["wall_s"]
    _number(wall, "wall time", positive=True)
    _integer(row["rss_samples"], "RSS sample count")
    _integer(row["sampled_peak_rss_bytes"], "sampled RSS")
    _require(row["rss_samples"] <= wall / .05 + 2, "Too many memory samples for wall time")
    progress = None
    if pressure:
        load = row["pressure"]
        _require(set(load) == {"start", "end"}, "Invalid pressure snapshots")
        progress = _progress(load["start"], load["end"], wall, workers)
    else:
        _require("pressure" not in row, "Unexpected pressure")
    separate = arm in ("fresh", "parallel")
    processes = row["processes"]
    _require(type(processes) is list and len(processes) == (2 if separate else 1), "Wrong process count")
    peaks, phases, windows = [], [], []
    base_loads = tokenizer_loads = 0
    for i, proc in enumerate(processes):
        planned = list(zip(row["seeds"], TASKS, strict=True))
        expected = [planned[i]] if separate else planned
        role = "cpu" if arm == "parallel" and i == 0 else "accelerator"
        device = "cpu" if role == "cpu" else settings["accelerator"]
        label = f"{row['launch_label']}-{expected[0][0]}.json"
        _same([proc[k] for k in ("file", "status", "device")], [label, 0, role], "subprocess identity")
        start, end = _window(proc, wall, windows[0][1] if i and arm == "fresh" else 0)
        windows.append((start, end))
        payload = proc["report"]
        loads = 1 if arm == "reuse" else len(expected)
        _same([payload[k] for k in ("protocol", "device", "reuse", "base_loads", "tokenizer_loads")],
              ["qwen-series-worker-v1", device, arm == "reuse", loads, loads], "reuse or load counts")
        base_loads += payload["base_loads"]
        tokenizer_loads += payload["tokenizer_loads"]
        _integer(payload["peak_rss_bytes"], "worker high water mark")
        peaks.append(payload["peak_rss_bytes"])
        duration = payload["elapsed_s"]
        _number(duration, "worker duration", positive=True)
        _require(duration <= end - start, "Worker outside process window")
        jobs = payload["jobs"]
        _require(type(jobs) is list and len(jobs) == len(expected), "Wrong jobs per process")
        previous = 0
        for job, (seed, task) in zip(jobs, expected, strict=True):
            _, previous = _window(job, duration, previous)
            phases.append(_job(job, seed, task, proc, device, settings, shared, initial))
    if arm == "parallel":
        _require(max(x[0] for x in windows) < min(x[1] for x in windows), "No process overlap")
    return dict(seconds=wall, processes=len(processes), base_loads=base_loads, tokenizer_loads=tokenizer_loads,
                rss_samples=row["rss_samples"], sampled_peak_rss_bytes=row["sampled_peak_rss_bytes"],
                process_peaks=peaks, pressure=progress, phases=phases)


def _exact(group):
    """Same-device reproducibility is separate from cross-device tolerance."""
    from benchmarks.run_qwen_series import flatten

    by_arm = {row["arm"]: [r["report"] for r in flatten(row)] for row in group}
    results = {}
    for arm in _METHODS:
        matches = []
        for x, y in zip(by_arm["fresh"], by_arm[arm], strict=True):
            matches.append(dict(trajectory=x["history"] == y["history"],
                                adapter=x["workers"][0]["adapter_sha256"] == y["workers"][0]["adapter_sha256"],
                                validation=all(x[k] == y[k] for k in ("validation_before", "validation_loss"))))
        results[arm] = matches
    return results


def _summary(groups):
    totals, peaks, results = {}, {}, {}
    for arm in _ARMS:
        runs = [group["runs"][arm] for group in groups]
        totals[arm] = sum(r["seconds"] for r in runs)
        peaks[arm] = max(r["sampled_peak_rss_bytes"] for r in runs)
    for arm in _METHODS:
        gaps = [g["gap_percent"][arm] for g in groups]
        results[arm] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                            faster_than_fresh=sum(g["runs"][arm]["seconds"] < g["runs"]["fresh"]["seconds"]
                                                 for g in groups),
                            saved_vs_fresh_percent=100 * (1 - totals[arm] / totals["fresh"]),
                            identical={k: sum(v[k] for g in groups for v in g["exact"][arm])
                                       for k in ("trajectory", "adapter", "validation")})
    # The two jobs in parallel overlap. Only decompose end-to-end cost
    # into additive components for the serial arms.
    serial = {}
    for arm in ("fresh", *_METHODS):
        phases = [job for g in groups for job in g["runs"][arm]["phases"]]
        times = {name: sum(p[name] for p in phases) for name in phases[0]}
        times["between_jobs_and_process_overhead"] = totals[arm] - sum(times.values())
        _require(times["between_jobs_and_process_overhead"] >= 0, "Job times exceed serial wall time")
        serial[arm] = times
    return dict(seconds=totals, serial_phase_seconds=serial, peak_sampled_rss_bytes=peaks, results=results,
                reuse_vs_inline_saved_percent=100 * (1 - totals["reuse"] / totals["inline"]))


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _settings
    from benchmarks.run_qwen_history import TASKS
    from benchmarks.run_qwen_series import GROUPS, quality

    _digest(data)
    _require(data["protocol"] == "qwen-series-v1" and data["complete"] is True and data["errors"] == [],
             "Incomplete or failed Qwen series")
    workers = data["workers"]
    _integer(workers, "workers")
    _require(workers <= 6, "Too many pressure workers")
    settings = _settings(data)
    records = data["records"]
    _require(type(records) is list and len(records) == 16, "Incorrect number of trials")
    shared = {k: set() for k in (*TASKS, "fixture")}
    initial = defaultdict(set)
    position = jobs = processes = 0
    groups, checks = [], {}
    for i, (seeds, pressure, order) in enumerate(GROUPS):
        block = records[position:position + len(order)]
        reports = {}
        for arm, row in zip(order, block, strict=True):
            _same([row[k] for k in ("index", "seeds", "arm", "launch_label")],
                  [i, list(seeds), arm, f"{position:02d}-{arm}"], "series order or identity")
            trial = _record(row, settings, pressure, workers, shared, initial)
            reports[arm] = trial
            position += 1
            jobs += len(trial["phases"])
            processes += trial["processes"]
        best = min(("fresh", "parallel"), key=lambda a: reports[a]["seconds"])
        gaps = {a: 100 * (reports[a]["seconds"] / reports[best]["seconds"] - 1) for a in _METHODS}
        groups.append(dict(seeds=list(seeds), pressure=pressure, runs=reports, exact=_exact(block),
                           best_fixed=best, gap_percent=gaps))
        checks[str(seeds[0])] = quality(block)
    _require(all(len(v) == 1 for v in shared.values()), "Different device, model, data or token sequence")
    _require(len(initial) == 8 and all(len(v) == 1 for v in initial.values())
             and len(set.union(*initial.values())) == 8, "Wrong or reused initial adapter")
    _same(data["quality"], checks, "pairwise quality")
    pairs = [c for values in checks.values() for c in values]
    _require(jobs == 32 and processes == 24 and len(pairs) == 48 and all(c["quality_ok"] for c in pairs),
             "Incomplete series or quality mismatch")
    return dict(training_runs=jobs, processes=processes, scheduled_jobs=len(initial), comparisons=len(pairs),
                max_difference=max(c["max_abs_difference"] for c in pairs),
                max_validation_difference=max(c["validation_loss_difference"] for c in pairs),
                groups=groups, overall=_summary(groups),
                normal=_summary([g for g in groups if not g["pressure"]]),
                pressure=_summary([g for g in groups if g["pressure"]]))


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            report = _replay(data)
        _digest(report)
        return report
    except (KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(f"Invalid Qwen series ({type(exc).__name__})") from exc


def compare(first, second):
    """Match two repetitions by arm and seed, keeping repetitions distinct from new tasks."""
    with _offline_package(_PACKAGE):
        from benchmarks.audit_qwen_history import compare_runs
        from benchmarks.check_profile_reuse import _same
        from benchmarks.run_qwen_series import flatten

        a, b = replay(first), replay(second)
        _same(first["settings"], second["settings"], "study settings between repetitions")
        _require(first["workers"] == second["workers"], "Different pressure between repetitions")
        _require(_digest(first["records"]) != _digest(second["records"]), "Duplicate measurements")
        checks = [compare_runs(x, y) for left, right in zip(first["records"], second["records"], strict=True)
                  for x, y in zip(flatten(left), flatten(right), strict=True)]
        _require(len(checks) == 32 and all(r["quality_ok"] for r in checks), "Repetition mismatch")
        groups = a["groups"] + b["groups"]
        return dict(training_runs=a["training_runs"] + b["training_runs"], scheduled_jobs=a["scheduled_jobs"],
                    within_round_comparisons=a["comparisons"] + b["comparisons"],
                    between_round_comparisons=len(checks),
                    between_round_max_difference=max(r["max_abs_difference"] for r in checks),
                    between_round_max_validation_difference=max(r["validation_loss_difference"] for r in checks),
                    overall=_summary(groups), normal=_summary([g for g in groups if not g["pressure"]]),
                    pressure=_summary([g for g in groups if g["pressure"]]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-series-m5.json"))
    parser.add_argument("--compare", type=Path, help="Compare against another repetition of the same study")
    args = parser.parse_args(argv)
    try:
        data = _load(args.input)
        result = compare(_load(args.compare), data) if args.compare else replay(data)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
