"""Rebuild the CPU boundary study from recorded timings and Qwen training reports."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import _offline_package
from benchmarks.compare_qwen_cluster import _hash, _integer, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


_PACKAGE = Path(__file__).resolve().parents[1] / "python/forest_p/__init__.py"
_POLICIES = ("whole", "between")
_ARMS = (*_POLICIES, "control", "parallel")


def _summarize(rows):
    """Endpoint-only counts keep the observed jobs and their order fixed."""
    return dict(batches=sum(r["batches"] for r in rows),
                saved=sum(r["saved"] for r in rows),
                partial=sum(r["status"] == "partial" for r in rows),
                by_profile={p: sum(r["profiles"].count(p) for r in rows) for p in ("clear", "busy")},
                same_endpoints_saved=sum(r["same_endpoints_saved"] for r in rows),
                gained=sum(max(0, r["saved"] - r["same_endpoints_saved"]) for r in rows),
                excluded=sum(max(0, r["same_endpoints_saved"] - r["saved"]) for r in rows),
                sampling_seconds=sum((r["sampling_seconds"] for r in rows), 0.),
                middle_samples=sum(len(r["middle"]) for r in rows),
                timing_changes=sum(r["timing_changes"] for r in rows))


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _record, _settings
    from benchmarks.run_qwen_boundaries import schedule
    from benchmarks.run_qwen_history import TASKS, quality

    _digest(data)
    _require(data["complete"] is True and data["errors"] == [], "Incomplete or failed study")
    _require(data["protocol"] == "queue-boundaries-v1", "Invalid study protocol")
    workers = data["workers"]
    _integer(workers, "workers")
    settings = _settings(data)
    records = data["records"]
    expected = schedule()
    _require(type(records) is list and len(records) == sum(len(arms) for _, arms in expected),
             "Wrong number of submissions")
    contexts = {a: records[i]["plan"]["history"]["context"] for i, a in enumerate(_POLICIES)}
    for context in contexts.values():
        _hash(context, "history context")
    _require(len(set(contexts.values())) == 2, "History contexts are not isolated")
    stores = {arm: dict(clear=[], busy=[]) for arm in _ARMS}
    cpus, scenarios = set(), {k: set() for k in (*TASKS, "shared")}
    series = {a: [] for a in _ARMS}
    queue, groups, checks = [], [], {}
    position = launches = 0
    scheduled = set()
    for i, (seeds, order) in enumerate(expected):
        _require(scheduled.isdisjoint(seeds), "A seed was resubmitted")
        scheduled.update(seeds)
        block = records[position:position + len(order)]
        reports = {}
        for (kind, arm), row in zip(order, block, strict=True):
            _same([row[k] for k in ("index", "seeds", "kind", "directory", "launch_label")],
                  [i, list(seeds), kind, arm, f"{position:02d}-{kind}"], "queue order or control isolation")
            report = _record(row, settings, contexts.get(arm, contexts["whole"]), stores, cpus,
                             scenarios, workers=workers)
            reports[arm] = report
            series[arm].append(report)
            position += 1
            launches += len(seeds)
        checks[str(seeds[0])] = quality(block)
        group = dict(seeds=list(seeds), runs=reports)
        if "parallel" not in reports:
            queue.append(group)
            continue
        fastest = min(("control", "parallel"), key=lambda k: reports[k]["seconds"])
        best = reports[fastest]
        group["fastest"] = fastest
        group["gap_percent"] = {a: 100 * (reports[a]["seconds"] / best["seconds"] - 1) for a in _POLICIES}
        group["same_schedule"] = {a: all(reports[a][k] == best[k] for k in ("devices", "parallel"))
                                  for a in _POLICIES}
        groups.append(group)

    _require(len(cpus) == 1 and all(len(s) == 1 for s in scenarios.values()),
             "Different devices, inputs or training contracts")
    _require(workers <= min(6, next(iter(cpus)) * 3 // 5), "Excess competition")
    _same(data["quality"], checks, "pairwise quality")
    pairs = [c for values in checks.values() for c in values]
    _require(len(scheduled) == 12 and launches == 40 and len(pairs) == 48
             and all(c["quality_ok"] for c in pairs), "Incomplete or mismatched training")
    first = {a: sum(q["runs"][a]["seconds"] for q in queue) for a in (*_POLICIES, "control")}
    held = {a: sum(g["runs"][a]["seconds"] for g in groups) for a in _ARMS}
    total = {a: first[a] + held[a] for a in first}
    scores = {}
    for a in _POLICIES:
        gaps = [g["gap_percent"][a] for g in groups]
        scores[a] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                         saved_vs_control_percent=100 * (1 - total[a] / total["control"]),
                         matching_placements=sum(g["same_schedule"][a] for g in groups),
                         fallbacks=sum(g["runs"][a]["fallback"] is not None for g in groups),
                         stale=sum(g["runs"][a]["fallback"] not in (None, "no_estimate") for g in groups))
    return dict(training_runs=launches, scheduled_jobs=len(scheduled), comparisons=len(pairs),
                max_difference=max(c["max_abs_difference"] for c in pairs),
                max_validation_difference=max(c["validation_loss_difference"] for c in pairs),
                queue=queue, groups=groups, initial_seconds=first, held_seconds=held, total_seconds=total,
                evidence={a: _summarize(rows) for a, rows in series.items()}, scores=scores)


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            report = _replay(data)
        _digest(report)
        return report
    except (KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(f"Invalid Qwen batch record ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-boundaries-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
