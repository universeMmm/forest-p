"""Replay TinyDecoder probe admission and end-to-end timings from an offline report."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


_PHASES = ("before_training", "training", "before_validation", "validation",
           "before_publication", "publication_and_exit")
_EPS = 1.e-8


def _phases(row):
    phases = row["phases_s"]
    _require(type(phases) is dict and set(phases) == set(_PHASES), "Missing or unexpected launch phase")
    for name in _PHASES:
        _number(phases[name], name)
    _require(abs(sum(phases.values()) - row["wall_s"]) <= _EPS
             and abs(phases["training"] - row["training_s"]) <= _EPS
             and row["selection_s"] <= phases["before_training"] + _EPS, "Inconsistent launch phases")


def _trace(actual, plan, policy, duration, *, groups=None):
    """Reconstruct one admission at a time. The next candidate cannot inform its own admission."""
    from benchmarks.check_profile_reuse import GROUPS, _same
    from forest_p._device_selection import _admit_trial, _validated

    groups = GROUPS if groups is None else groups
    timing = actual["probe_timing"]
    _require(type(timing) is list and len(timing) <= len(groups), "Invalid trial count")
    plan["probe_timing"] = []
    if policy.guard_probe_budget:
        plan["budget_guard"] = dict(method="fastest_completed", checks=[])
    profiles = []
    earliest = 0.
    for i, ranks in enumerate(groups):
        ran = i < len(timing)
        if ran:
            elapsed = timing[i]["elapsed_before_seconds"]
        elif policy.guard_probe_budget:
            elapsed = actual["budget_guard"]["checks"][i]["elapsed_seconds"]
        else:
            # The legacy launcher has no event for the rejected candidate.
            # Its final time must at least allow for reaching the deadline.
            elapsed = duration
        _number(elapsed, "elapsed before trial")
        _require(earliest <= elapsed + _EPS and elapsed <= duration + _EPS, "Impossible admission time")
        admitted = _admit_trial(plan, elapsed, len(groups) - i)
        _require(admitted == ran, "Probe schedule disagrees with the budget")
        if not ran:
            plan["skip_reason"] = plan["skip_reason"] or "seconds_budget_exhausted"
            break
        record = timing[i]
        wall, model, times = (record[k] for k in ("wall_seconds", "modeled_seconds", "step_seconds"))
        _number(wall, "trial wall", positive=True)
        _number(model, "modeled duration", positive=True)
        earliest = elapsed + wall
        _require(earliest <= duration + _EPS and model <= wall + _EPS, "Trial exceeds enclosing duration")
        _same(record, dict(ranks=list(ranks), elapsed_before_seconds=elapsed, wall_seconds=wall,
                           modeled_seconds=model, step_seconds=times), "isolated trial timing")
        profile = dict(ranks=list(ranks), step_seconds=times, setup_seconds=max(1.e-9, model - sum(times)))
        width = policy.probe_window_steps
        _validated([profile], [ranks], policy.repeats, width)
        # Joint timings use the slowest rank per interval. Those ranks
        # need not be the same, so only the longest interval is bounded.
        longest = max(times[0], max(times[1:]) * width)
        _require((sum(times) if len(ranks) == 1 else longest) <= model + _EPS,
                 "Steps exceed the modeled trial")
        profiles.append(profile)
        plan["probe_timing"].append(record)
    return profiles


def _matching_profiles(profiles, timing, checksum):
    """Recover the collector's float summation without relaxing any byte comparisons."""
    if _digest(profiles) == checksum:
        return profiles

    # The collector subtracted sum(step_seconds) from the measured duration.
    # Across Python versions this can differ by one or more rounding units.
    # Reconstruct the whole profile with one rule, never mix rules per rank.
    def sequential(values):
        total = 0.
        for value in values:
            total += value
        return total

    for total in (math.fsum, sequential):
        rebuilt = []
        for row, record in zip(profiles, timing, strict=True):
            setup = max(1.e-9, record["modeled_seconds"] - total(row["step_seconds"]))
            rebuilt.append(dict(row, setup_seconds=setup))
        if _digest(rebuilt) == checksum:
            return rebuilt
    raise ValueError("Unexpected cached profile")


def _feedback(row, decision, profiles, previous, reused):
    from benchmarks.check_calibration_agreement import _stored
    from benchmarks.check_profile_reuse import _same
    from forest_p._device_selection import _digest as policy_digest

    measured = decision["source"] == "measured"
    _same(row["history_count"], previous + 1, "history count")
    _same(row["history_write"], dict(status="recorded", reason="committed", full_calibration=measured),
          "history receipt")
    _same(row["cache_count"], int(measured or reused is not None), "cache count")
    trial = None
    cache = row["cache"]
    if measured:
        trial = dict(seconds=row["selection_s"], candidates=profiles)
        _hash(cache["cache_key"], "cache key")
        _hash(cache["cache_sha256"], "cache")
        _require(policy_digest((cache["cache_key"], ())) == decision["history_key"], "Cache key mismatch")
        _same(cache, dict(cache_key=cache["cache_key"], cache_sha256=cache["cache_sha256"],
                          profiles_sha256=_digest(profiles)), "cached profile")
    elif reused is not None:
        _same(cache, reused["cache"], "original cache")
    else:
        _require(cache is None, "Partial comparison produced a cache")
    _stored(row, decision, trial)
    phases = row["phases_s"]
    _require(phases["training"] + phases["before_validation"] + phases["validation"]
             <= row["stored"]["elapsed_s"] + _EPS, "Stored time excludes validation")


def _selection(row, method, steps, accelerator, keys):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_probe_budget import AUTO, BUDGET
    from forest_p._device_selection import AutoDevices

    actual, duration = row["device_selection"], row["selection_s"]
    _require(row["forest_p_operators_enabled_in_training"] is (not method.startswith("torch-")),
             "Wrong operator setting")
    if method not in AUTO:
        _require(actual is None and row["source"] is None and duration == 0
                 and not row.keys() & {"cache", "cache_count", "history_count", "history_write", "stored"},
                 "Unexpected selection or history for fixed control")
        devices = ["cpu"] if method in ("cpu", "torch-cpu") else [accelerator]
        _same(row["devices"], [accelerator, "cpu"] if method == "joint" else devices, "fixed devices")
        return {}

    zero = method == "zero"
    policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True, cache_dir="C",
                         history_dir="H", max_probe_fraction=.25 if zero else None, guard_probe_budget=method != "legacy",
                         probe_budget_seconds=0. if zero else BUDGET)
    return _automatic(row, method, policy, accelerator, keys)


def _automatic(row, method, policy, accelerator, keys, *, previous=0, costs=(), reused=None):
    """Replay when the history contains no same-length control, with an optional frozen cache."""
    decision, raw = _rebuild(row, method, policy, accelerator, keys, costs=costs, reused=reused)
    _feedback(row, decision, raw, previous, reused)
    plan = decision["plan"]
    timing = plan.get("probe_timing", [])
    return dict(reason=decision["reason"], completed_candidates=len(raw), overrun_s=plan["overrun_seconds"],
                trial_wall_s=sum(t["wall_seconds"] for t in timing),
                trial_modeled_s=sum(t["modeled_seconds"] for t in timing),
                cache_written=decision["cache_written"], history_write=row["history_write"])


def _rebuild(row, method, policy, accelerator, keys, *, costs=(), reused=None, samples=None, controls=None,
             errors=None):
    """Derive the plan from pre-launch evidence before replaying any new timings."""
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.check_profile_reuse import GROUPS, _same
    from benchmarks.run_cpu_switch import _profiles
    from forest_p._device_selection import _apply_cost_history, _guard_start, _probe_plan, _score, _validated
    from forest_p._selection_history import _independent_profiles

    actual, duration = row["device_selection"], row["selection_s"]
    key = actual["history_key"]
    _hash(key, "history key")
    keys.add(key)
    _require(duration > 0, "Missing selection time")
    # This study topology has exactly one accelerator (rank 0) and a CPU.
    groups = tuple(g for g in GROUPS if not policy.accelerator_primary or g[0] == 0)
    plan = _probe_plan(policy, len(groups))
    if samples is not None and reused is None and not (controls and controls["invalidate"]):
        _apply_cost_history(policy, None, key, groups, (0,), plan,
                            snapshot=_independent_profiles(samples), payback_samples=samples, errors=errors)
    if costs:
        _guard_start(plan, costs)
    raw = [] if plan["skip_reason"] or reused is not None else _trace(actual["plan"], plan, policy, duration,
                                                                    groups=groups)
    measured = len(raw) == len(groups)
    plan.update(completed_candidates=len(raw), candidate_count=len(groups), pruned_candidates=len(GROUPS) - len(groups),
                overrun_seconds=max(0., duration - policy.probe_budget_seconds) if raw else 0.)
    if reused is not None:
        decision, source = _score(policy, _profiles(reused["device_selection"])), "cache"
    elif measured:
        if row.get("cache") is not None:
            raw = _matching_profiles(raw, plan["probe_timing"], row["cache"]["profiles_sha256"])
            _validated(raw, groups, policy.repeats, policy.probe_window_steps)
        decision, source = _score(policy, raw), "measured"
    else:
        source = "budget"
        decision = dict(selected_ranks=[0], baseline_rank=None, candidates=[], reason=plan["skip_reason"],
                        steps=policy.steps, probe_steps=plan["probe_steps"])
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    action = {"cache": "reuse", "measured": "probe", "budget": "direct"}[source]
    decision.update(roster=roster, source=source, action=action, cache_written=measured,
                    history_key=key, history=controls if controls is not None else _history([], {}),
                    calibration_seconds=duration, plan=plan)
    _same(actual, decision, f"{method} choice and timing plan")
    _same(row["devices"], [roster[r]["device"] for r in decision["selected_ranks"]], "selected devices")
    _require(row["source"] == source, "Unexpected choice source")
    return decision, raw


def _comparisons(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_probe_budget import AUTO, BUDGET, PROTOCOL, TOLERANCE, cases

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _same({k: v for k, v in data.items() if k != "cases"},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "protocol or incomplete study")
    schedule = cases(accelerator)
    comparisons = []
    for seed, steps, order, result, gap in _cases(data, schedule, _selection):
        best = min((name for name in order if name not in AUTO), key=lambda m: result[m]["wall_s"])
        for row in result.values():
            row["gap_percent"] = 100 * (row["wall_s"] / result[best]["wall_s"] - 1)
        guard, legacy = result["guard"], result["legacy"]
        savings = legacy["wall_s"] - guard["wall_s"]
        comparisons.append(dict(seed=seed, steps=steps, best_fixed=best, validation_difference=gap, runs=result,
                                guard_saved_s=savings, guard_saved_percent=100 * savings / legacy["wall_s"],
                                guard_selection_saved_s=legacy["selection_s"] - guard["selection_s"]))
    return comparisons


def _cases(data, schedule, select):
    from benchmarks.check_profile_reuse import CONFIG, _metrics, _same

    accelerator = data["accelerator"]
    _require(type(data["cases"]) is list and len(data["cases"]) == len(schedule), "Wrong number of seeds")
    keys, shared, inputs, weights = set(), set(), set(), set()
    for case, (seed, steps, order) in zip(data["cases"], schedule, strict=True):
        runs = case["runs"]
        _same([case["seed"], case["steps"], case["order"], list(runs)],
              [seed, steps, list(order), list(order)], "launch order, seed or steps")
        _same(case["workload_config"], CONFIG, "TinyDecoder settings")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, steps=steps, fused=False, foreach=False), "optimizer")
        _hash(case["source_sha256"], "source")
        fixture = case["fixture"]
        for name in ("train", "valid", "corpus", "initial_weights"):
            _hash(fixture[name], name)
        shared.add((fixture["corpus"], fixture["valid"], case["source_sha256"]))
        inputs.add(fixture["train"])
        weights.add(fixture["initial_weights"])
        result = {}
        for method, row in runs.items():
            _metrics(row, steps, accelerator, runs[order[0]]["loss"])
            _phases(row)
            details = select(row, method, steps, accelerator, keys)
            result[method] = dict(wall_s=row["wall_s"], selection_s=row["selection_s"], phases_s=row["phases_s"],
                                  devices=row["devices"], source=row["source"] or "fixed", loss=row["loss"], **details)
        losses = [r["loss"] for r in result.values()]
        gap = max(losses) - min(losses)
        _require(gap <= data["tolerance"], "Pairwise validation failed")
        yield seed, steps, order, result, gap
    _require(len(keys) == len(shared) == 1 and len(inputs) == len(weights) == len(schedule),
             "Changed workload or repeated inputs")


def _summarize(comparisons):
    summary = {}
    for method in comparisons[0]["runs"]:
        rows = [c["runs"][method] for c in comparisons]
        gaps = [r["gap_percent"] for r in rows]
        summary[method] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                               median_wall_s=median(r["wall_s"] for r in rows),
                               median_selection_s=median(r["selection_s"] for r in rows))
    return summary


def replay(data):
    """Rebuild each fresh choice, admission and feedback without starting workers or reading private caches."""
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            comparisons = _comparisons(data)
        summary = _summarize(comparisons)
        savings = [c["guard_saved_percent"] for c in comparisons]
        result = dict(complete=True, training_runs=sum(len(c["runs"]) for c in comparisons),
                      accelerator=data["accelerator"], comparisons=comparisons, summary=summary,
                      median_guard_saved_percent=median(savings), worst_guard_saved_percent=min(savings),
                      max_validation_difference=max(c["validation_difference"] for c in comparisons))
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed probe budget report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("probe-budget-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
