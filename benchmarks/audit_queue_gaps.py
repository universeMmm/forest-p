"""Identify missing scheduling evidence in the two archived mixed-length Qwen studies.

Run from an extracted source tree with python -B -S benchmarks/audit_queue_gaps.py.
Control timings enter only the retrospective comparisons, once per seed pair.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import _offline_package
from benchmarks.summarize_qwen_trials import _load


_PACKAGE = Path(__file__).resolve().parents[1] / "python/forest_p/__init__.py"
_CATEGORIES = ("no_estimate", "rejected_before_dispatch", "selected_without_overlap_evidence", "selected")


def _diagnose(plan, fallback):
    """Use only data known at submission. A missing *option* need not block a task."""
    info = plan["history"]
    coverage = info["coverage"]
    pair, = (r for r in coverage if len(r["assignments"]) > 1)
    if plan["selected"] is None:
        category = "no_estimate"
    elif fallback is not None:
        category = "rejected_before_dispatch"
    elif not pair["eligible"]:
        category = "selected_without_overlap_evidence"
    else:
        category = "selected"

    # An unreadable profile gives no evidence that any particular duration is missing.
    # Otherwise a single eligible assignment per missing task enables a serial plan.
    missing = plan["missing_tasks"]
    alternatives = None
    if info["cpu_load"]["status"] in ("clear", "busy"):
        alternatives = {
            task: [r["assignments"][task] for r in coverage
                   if list(r["assignments"]) == [task] and r["needed"] == 1]
            for task in missing
        }
    return dict(category=category, selected=plan["selected"], fallback=fallback,
                profile=info["cpu_load"]["status"], missing_tasks=missing,
                need_one_solo_per_task=alternatives, overlap=pair)


def _placement(tasks):
    return dict(assignments={t["task"]: t["resources"] for t in tasks},
                parallel=max(t["start_seconds"] for t in tasks) < min(t["end_seconds"] for t in tasks))


def _attempt(row):
    plan, run = row["plan"], row["execution"]
    decision = _diagnose(plan, row["fallback"])
    selected = plan["selected"]
    proposed = _placement(plan["plans"][selected]["schedule"]) if selected else None
    return dict(label=row["launch_label"], decision=decision, proposed=proposed,
                executed=dict(strategy=run["selected"], **_placement(run["tasks"])),
                planning_seconds=row["plan_s"], rejection_seconds=row["rejected_s"],
                wall_seconds=row["wall_s"], outcomes=run["history"]["outcomes"])


def _summary(attempts):
    counts = Counter(r["decision"]["category"] for r in attempts)
    fallbacks = counts["no_estimate"] + counts["rejected_before_dispatch"]
    executed = len(attempts) - fallbacks
    return dict(requests=len(attempts), categories={k: counts[k] for k in _CATEGORIES},
                fallbacks=fallbacks, plans_executed=executed, execution_rate=executed / len(attempts),
                planning_seconds=sum(r["planning_seconds"] for r in attempts),
                rejection_seconds=sum(r["rejection_seconds"] for r in attempts),
                held_seconds=sum(r["wall_seconds"] for r in attempts),
                median_gap_percent=median(r["gap_percent"] for r in attempts),
                worst_gap_percent=max(r["gap_percent"] for r in attempts))


def _audit(data, verified):
    """Both verifiers enforce the seed order, independent controls, costs and quality."""
    rows = data["records"]
    groups = []
    for block in verified["groups"]:
        seeds = block["seeds"]
        attempts = {r["directory"]: _attempt(r) for r in rows if r["seeds"] == seeds and r["kind"] == "auto"}
        fixed = {name: block["runs"][kind]["seconds"]
                 for name, kind in (("serial", "control"), ("parallel", "parallel"))}
        best = min(fixed, key=fixed.get)
        for attempt in attempts.values():
            attempt["gap_percent"] = 100 * (attempt["wall_seconds"] / fixed[best] - 1)
        groups.append(dict(seeds=seeds, attempts=attempts, fixed_seconds=fixed, fastest_fixed=best))

    by_policy = {}
    for arm in groups[0]["attempts"]:
        totals = _summary([g["attempts"][arm] for g in groups])
        totals["queue_seconds"] = sum(r["wall_s"] for r in rows if r["directory"] == arm)
        by_policy[arm] = totals
    return dict(training_runs=verified["training_runs"], quality_comparisons=verified["comparisons"],
                fixed_serial_queue_seconds=verified["total_seconds"]["control"],
                fixed_held_seconds={k: sum(g["fixed_seconds"][k] for g in groups) for k in ("serial", "parallel")},
                by_policy=by_policy, groups=groups)


def _counts(*studies):
    # Two policies in the boundary study refer to the same physical controls.
    groups = [group for study in studies for group in study["groups"]]
    decisions = [r["decision"] for g in groups for r in g["attempts"].values()]
    blockers = Counter(task for d in decisions for task in (d["need_one_solo_per_task"] or {}))
    return dict(seed_pairs=len(groups), automatic_requests=len(decisions),
                categories={k: sum(d["category"] == k for d in decisions) for k in _CATEGORIES},
                profile_unreadable=sum(d["need_one_solo_per_task"] is None for d in decisions),
                requests_missing_solo_by_task=dict(blockers))


def replay(queue, boundaries):
    """Require both complete, verified archives. Never sample or open the local timing store."""
    with _offline_package(_PACKAGE):
        from benchmarks.check_qwen_boundaries import replay as verify_boundaries
        from benchmarks.check_qwen_queue import replay as verify_queue

        first, second = verify_queue(queue), verify_boundaries(boundaries)
    previous, latest = _audit(queue, first), _audit(boundaries, second)
    return dict(scope="Verified held-out submissions. Fixed controls are retrospective only. "
                      "Gap is relative to the fastest qualified fixed control for the same two seeds. "
                      "Timing includes planning, checks and fallback. Null solo requirements mean "
                      "that CPU load prevented a profile lookup. One request can lack several tasks.",
                counts=_counts(previous, latest), queue=previous, boundaries=latest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path(__file__).with_name("qwen-queue-m5.json"))
    parser.add_argument("--boundaries", type=Path, default=Path(__file__).with_name("qwen-boundaries-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.queue), _load(args.boundaries)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
