"""Audit repeated Qwen placements and project the cost of a shared calibration.

Each submission is replayed from the exact observations available at planning
time. Fixed controls bracket collection and never contribute to either plan.
The projections use equal weights for the two held-out workloads, including
manual fallback and planning overhead. They are not additional measurements.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_recency import FIXED, _submission, _visible, _window
from benchmarks.check_qwen_scheduling import _offline_plan
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_payback import HORIZONS, MAX_AGE_SECONDS, ORDER, PROTOCOL, WORKERS
from benchmarks.scheduling_retention import tracks_changes
from benchmarks.summarize_qwen_trials import _load


def _controls(runs):
    """Spread is relative to the median, with both original times preserved."""
    first, last = [item["seconds"] for item in runs]
    center = median([first, last])
    span = abs(last - first)
    return dict(seconds=[first, last], median_seconds=center, span_seconds=span,
                span_percent=100 * span / center)


def _group(seeds, fixed, auto):
    controls = {arm: _controls(fixed[arm]) for arm in FIXED}
    costs = {arm: item["median_seconds"] for arm, item in controls.items()}
    best = min(costs, key=costs.get)
    placement = auto["placement"]
    # Reference estimates are reconstructed from eligible observations, not
    # strategy names. An overlap can be priced even if the optimizer drops it.
    priced = auto["reference_estimates_seconds"]
    adopted = auto["fallback"] is None
    comparable = placement in costs
    if adopted and comparable:
        _require(placement in priced, "Executed placement lacks a verified estimate")
    choice = adopted and comparable and len(priced) > 1
    return dict(seeds=list(seeds), fixed=fixed, controls=controls, auto=auto, best=best,
                best_seconds=costs[best], priced_placements=len(priced),
                gap_percent=100 * (auto["seconds"] / costs[best] - 1),
                misselected=costs[placement] > costs[best] if adopted and comparable else None,
                misselected_among_priced=(costs[placement] > min(costs[k] for k in priced) if choice else None),
                placement_gap_percent=100 * (costs[placement] / costs[best] - 1) if comparable else None,
                timing_gap_percent=100 * (auto["seconds"] / costs[placement] - 1) if comparable else None)


def _summary(groups, collection):
    autos = [g["auto"] for g in groups]
    used = [r for r in autos if r["fallback"] is None]
    gaps = [g["gap_percent"] for g in groups]
    seconds = {arm: sum(g["controls"][arm]["median_seconds"] for g in groups) for arm in FIXED}
    seconds["auto"] = sum(r["seconds"] for r in autos)
    return dict(seconds=seconds, requests=len(autos), planned=len(used), manual=len(autos)-len(used),
                adoption_percent=100 * len(used) / len(autos), failures=0,
                automatic_choices=dict(Counter(r["selected"] for r in used)),
                executed=dict(Counter(r["placement"] for r in autos)),
                comparable=sum(g["misselected"] is not None for g in groups),
                misselected=sum(g["misselected"] is True for g in groups),
                multiple_priced=sum(g["priced_placements"] > 1 for g in groups),
                compared_among_priced=sum(g["misselected_among_priced"] is not None for g in groups),
                misselected_among_priced=sum(g["misselected_among_priced"] is True for g in groups),
                planning_seconds=sum(r["plan_s"] + r["rejected_s"] for r in autos),
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                fastest_eligible_sum=sum(g["best_seconds"] for g in groups),
                auto_with_collection_seconds=collection + seconds["auto"])


def _projection(baseline, auto, count, collection):
    """Count all acquisition submissions once, including discarded observations."""
    saving = (Fraction(baseline) - Fraction(auto)) / count
    cost = Fraction(collection)
    return dict(mean_saved_seconds=float(saving),
                break_even_groups=ceil(cost / saving) if saving > 0 else None,
                projections=[dict(groups=n, net_saved_seconds=float(n * saving - cost),
                                  recovered=n * saving >= cost) for n in HORIZONS])


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.check_qwen_queue import _settings
    from benchmarks.run_qwen_history import quality
    from forest_p.experiments import Payback

    _digest(data)
    _same([data[k] for k in ("protocol", "workers", "horizons", "complete", "errors")],
          [PROTOCOL, WORKERS, list(HORIZONS), True, []], "study protocol or completion")
    context = data["context"]
    _hash(context, "experiment context")
    settings = _settings(data)
    _require(set(settings["fixture"]) == {"train", "validation"}, "Wrong data fixture")
    records = data["records"]
    _require(type(records) is list and len(records) == len(ORDER), "Incomplete submissions")
    _require(tracks_changes(records), "Missing sealed observation window")
    cpus, initial, shared = set(), defaultdict(set), defaultdict(set)
    collection, inputs, revisions = [], [], {}
    fixed, autos, seeds_by_index = defaultdict(lambda: defaultdict(list)), {}, {}
    by_seed = defaultdict(list)
    previous_end = 0.
    jobs = 0
    for offset, (row, (index, arm, seeds)) in enumerate(zip(records, ORDER, strict=True)):
        kind = "auto" if arm == "recent" else arm
        _same([row[k] for k in ("index", "arm", "kind", "seeds", "label", "limit", "launched",
                                "max_age_seconds")],
              [index, arm, kind, list(seeds), f"{offset:02d}-{arm}", None, True, MAX_AGE_SECONDS],
              "submission identity")
        _, previous_end = _window(row["window_s"], previous_end, float("inf"))
        # The two automatic submissions start from identical, independent
        # copies. Repeating a control must also start with an empty store.
        rows = inputs if index == 0 else inputs.copy() if kind == "auto" else []
        item = _submission(row, rows, context, settings, cpus, shared, initial, WORKERS, tagged=True)
        jobs += len(item["sessions"])
        by_seed[str(seeds[0])].append(row)
        if index == 0:
            collection.append(item)
        elif kind == "auto":
            info = row["plan"]["history"]
            key = (item["planning_load"], item["expired_entries"])
            revision = info["window"]["revision"]
            _require(revisions.setdefault(key, revision) == revision, "Unequal history copy revisions")
            item["series_evidence"] = info["series"]
            # Re-price the held-out request before its own observations
            # were written. These projections exclude unobserved overhead.
            profiles, expired = _visible(inputs, item["planning_load"], row["plan_window_s"], MAX_AGE_SECONDS)
            cost = sum(r["seconds"] for r in collection)
            item["projected_before_execution"] = {}
            for baseline in ("single", "series"):
                budget = Payback(20, cost, baseline=baseline)
                replayed = _offline_plan(row, context, settings, profiles, bool(expired), payback=budget)
                _same(replayed["selected"], item["decision"], "projection changed archived selection")
                item["projected_before_execution"][baseline] = replayed["history"]["payback"]
            autos[index], seeds_by_index[index] = item, seeds
        else:
            fixed[index][arm].append(item)
    checks = {key: quality(rows) for key, rows in by_seed.items()}
    _same(data["quality"], checks, "quality comparisons")
    comparisons = [q for group in checks.values() for q in group]
    _require(len(cpus) == 1 and WORKERS <= next(iter(cpus))*3//5, "Multiple hosts or excessive CPU pressure")
    _require(len(shared) == 3 and all(len(v) == 1 for v in shared.values()), "Different inputs or host")
    _require(len(initial) == 21 and all(len(v) == 1 for v in initial.values())
             and len(set.union(*initial.values())) == len(initial), "Missing or repeated seed initializers")
    _require(jobs == 45 and len(comparisons) == 84 and all(q["quality_ok"] for q in comparisons),
             "Incomplete work or failed quality gate")
    groups = [_group(seeds_by_index[i], fixed[i], item) for i, item in autos.items()]
    acquisition = sum(r["seconds"] for r in collection)
    totals = _summary(groups, acquisition)
    baselines = {k: totals["seconds"][k] for k in FIXED}
    baselines["fastest"] = totals["fastest_eligible_sum"]
    payback = {k: _projection(seconds, totals["seconds"]["auto"], len(groups), acquisition)
               for k, seconds in baselines.items()}
    return dict(training_runs=jobs, scheduled_jobs=len(initial), comparisons=len(comparisons),
                max_difference=max(q["max_abs_difference"] for q in comparisons),
                max_validation_difference=max(q["validation_loss_difference"] for q in comparisons),
                collection_seconds=acquisition, collection=collection, groups=groups,
                overall=totals, payback=payback)


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid Qwen payback study ({type(exc).__name__})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-payback-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
