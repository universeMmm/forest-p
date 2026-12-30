"""Verify the fixed TinyDecoder calibration agreement protocol without torch or local measurements."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _stored(row, selection, trial):
    from benchmarks.check_profile_reuse import _same
    from forest_p._selection_history import _batch

    record = row["stored"]
    elapsed, first = record["elapsed_s"], record["first_batch"]
    _number(elapsed, "stored duration", positive=True)
    _require(row["training_s"] <= elapsed <= row["wall_s"] - row["selection_s"] + 1.e-9,
             "Stored feedback is outside its launch")
    ranks = selection["selected_ranks"]
    if selection["source"] == "profiles":
        _require(first is None, "Profile winner became independent first-batch evidence")
    else:
        batch = _batch(first, len(ranks))
        _require(batch and "reference" not in batch and sum(batch["allocations"]) == 64
                 and max(batch["times_s"]) <= row["training_s"], "Invalid stored first batch")
        _same(first, batch, "first batch")
    prediction = next((c["projected_seconds"] for c in selection["candidates"] if c["ranks"] == ranks), None)
    if selection.get("plan", {}).get("expected_steps", selection["steps"]) != selection["steps"]:
        prediction = None
    _same(record, dict(steps=selection["steps"], ranks=ranks, source=selection["source"], elapsed_s=elapsed,
                       predicted_s=prediction, first_batch=first, calibration_sha256=_digest(trial) if trial else None),
          "history feedback")


def _history(previous, groups, *, steps=None, cached=None):
    from forest_p import _selection_history as history

    if not previous:
        return dict(invalidate=False, reason="no_history", observations=[], recommended_ranks=None)
    # Stamps are deliberately absent from public archives. Reconstruct just
    # the order: each cache was emitted immediately before the corresponding
    # job committed its history, and held-out runs use the latest such file.
    rows = [(history._ranks(row["ranks"]), row["source"], row["elapsed_s"], row["predicted_s"],
             None, row["steps"], None, json.dumps(row["first_batch"]), i + 1)
            for i, (row, _) in enumerate(previous)]
    return history._decision(groups, rows[::-1], .05, steps=steps or previous[-1][0]["steps"],
                             cached_winner=cached["selected_ranks"] if cached else None,
                             cached_at=len(previous) - .5 if cached else None)


def _trials(previous, groups):
    from forest_p import _selection_history as history

    rows = [(history._ranks(row["ranks"]), row["source"], row["elapsed_s"], row["predicted_s"], None,
             row["steps"], json.dumps(trial)) for row, trial in previous]
    trials = history._recent_calibrations(rows, groups, 5)
    _require(len(trials) == 2, "Two valid calibration records are required")
    return trials


def _selection(row, method, steps, accelerator, previous, key, baseline, cache_index=1):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_calibration_agreement import GROUPS, _policy_digest, _profiles
    from forest_p import _selection_history as history
    from forest_p._device_selection import AutoDevices, _probe_plan, _rescore_profiles, _score, _validated

    actual = row["device_selection"]
    if method in ("single", "joint"):
        _require(actual is None and row["selection_s"] == 0 and row["source"] is None, "Fixed arm selected")
        _same(row["devices"], [accelerator] if method == "single" else [accelerator, "cpu"], "fixed devices")
        return
    collect = method == "collect"
    policy = AutoDevices(lambda: None, steps, "tiny", history_dir="H", cache_dir=None if method == "budget" else "C",
                         repeats=5, root_node=0, inline_single=True, require_calibration_agreement=method == "strict",
                         max_probe_fraction=None if collect else .25, probe_budget_seconds=None if collect else 0.)
    groups = {history._ranks(group): list(group) for group in GROUPS}
    # Only the second 128-step collection can see a same-budget observation.
    info = _history(previous if collect else [], groups)
    plan = _probe_plan(policy, len(GROUPS))
    plan.update(candidate_count=3, completed_candidates=3 if collect else 0, pruned_candidates=0, overrun_seconds=0.)
    _require(row["selection_s"] > 0, "Missing selection duration")
    trial = None
    if collect:
        raw = _validated(_profiles(actual), GROUPS, 5)
        elapsed = sum(c["setup_seconds"] + sum(c["step_seconds"]) for c in raw)
        _require(elapsed <= row["selection_s"] + 1.e-8, "Candidate timings exceed calibration duration")
        decision, source = _score(policy, raw), "measured"
        trial = dict(seconds=row["selection_s"], candidates=raw)
        cache = row["cache"]
        _hash(cache["cache_sha256"], "cache")
        _hash(cache["cache_key"], "cache key")
        _require(_policy_digest((cache["cache_key"], ())) == key, "Cache and history keys differ")
        _same(cache, dict(cache_sha256=cache["cache_sha256"], cache_key=cache["cache_key"],
                          profiles_sha256=_digest(raw)), "cache profile")
    else:
        trials = _trials(previous, groups)
        control = dict(history_sha256=baseline["history_sha256"], trials_sha256=_digest(trials))
        _same(row["baseline"], control if method == "budget" else baseline, "frozen arm input")
        cached = _score(policy, trials[cache_index][1]["candidates"])
        decision = None
        if method == "cache":
            decision, source = cached, "cache"
        if method == "strict":
            decision, evidence = _rescore_profiles(policy, None, trials, info["observations"])
            plan["profile_reuse"] = dict(evidence, cache_status="matched",
                                         cache_selected_ranks=cached["selected_ranks"],
                                         cache_baseline_rank=cached["baseline_rank"])
            source = "profiles"
        if decision is None:
            source = "budget"
            decision = dict(selected_ranks=[0], baseline_rank=None, candidates=[], steps=steps,
                            reason=plan["skip_reason"], probe_steps=plan["probe_steps"])
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    action = {"cache": "reuse", "profiles": "reuse", "measured": "probe", "budget": "direct"}[source]
    decision.update(roster=roster, source=source, plan=plan, cache_written=collect, history=info, history_key=key,
                    calibration_seconds=row["selection_s"], action=action)
    _same(actual, decision, f"{method} decision")
    _same(row["devices"], [roster[i]["device"] for i in decision["selected_ranks"]], "selected devices")
    _require(row["source"] == source, "Wrong source")
    _stored(row, decision, trial)
    if collect:
        previous.append((row["stored"], trial))
        if len(previous) == 2:
            _hash(baseline["history_sha256"], "history snapshot")
            _same(baseline, dict(cache, history_sha256=baseline["history_sha256"],
                                 trials_sha256=_digest(_trials(previous, groups))), "frozen second calibration")


def _summary(comparisons):
    from benchmarks.run_calibration_agreement import ARMS

    results = {}
    for arm in ARMS:
        rows = [case["runs"][arm] for case in comparisons]
        metrics = dict(missed_best_fixed=sum(r["missed_best_fixed"] for r in rows))
        for field in ("wall_s", "gap_percent", "saved_vs_cache_percent", "saved_vs_budget_percent"):
            values = [r[field] for r in rows]
            metrics["median_" + field] = median(values)
            metrics["worst_" + field] = (min if field.startswith("saved") else max)(values)
        results[arm] = metrics
    return results


def _replay(data):
    from benchmarks.check_cpu_load import _observation
    from benchmarks.check_profile_reuse import CONFIG, _metrics, _same
    from benchmarks.run_calibration_agreement import CASES, EARLIER_CASES, EXTENDED, PROTOCOL, TOLERANCE

    accelerator = data["accelerator"]
    extended = data["protocol"] == EXTENDED
    _require(data["complete"] is True and (extended or data["protocol"] == PROTOCOL) and accelerator in ("mps", "cuda:0")
             and data["precision"] == "float32" and data["tolerance"] == TOLERANCE, "Incomplete or wrong protocol")
    _same([data["batch"], data["cpu_threads"]], [64, 4], "batch or CPU threads")
    cases = data["cases"]
    schedule = CASES + EARLIER_CASES if extended else CASES
    _require(type(cases) is list and len(cases) == len(schedule), "Missing or extra cases")
    if extended:
        primary = dict(data, cases=cases[:len(CASES)], protocol=PROTOCOL)
        first = primary.pop("earlier_baseline")
        digest = primary.pop("primary_sha256")
        _require(_digest(primary) == digest, "Primary study changed")
        _same(first, dict(data["baseline"], **cases[0]["runs"]["collect"]["cache"]), "first cache snapshot")
    key = cases[0]["runs"]["collect"]["device_selection"]["history_key"]
    _hash(key, "history key")
    shared, inputs, weights, cpus = set(), set(), set(), set()
    previous, attempts, comparisons = [], [], []
    for index, (case, (seed, steps, order)) in enumerate(zip(cases, schedule, strict=True)):
        earlier = index >= len(CASES)
        baseline = data["earlier_baseline" if earlier else "baseline"]
        runs = case["runs"]
        _same([case["seed"], case["steps"], case["order"], list(runs)],
              [seed, steps, list(order), list(order)], "launch order, seed, or steps")
        _same(case["workload_config"], CONFIG, "TinyDecoder settings")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, steps=steps, fused=False, foreach=False), "optimizer")
        _hash(case["source_sha256"], "source")
        fixture = case["fixture"]
        for label in ("corpus", "train", "valid", "initial_weights"):
            _hash(fixture[label], label)
        shared.add((fixture["corpus"], fixture["valid"], case["source_sha256"]))
        inputs.add(fixture["train"])
        weights.add(fixture["initial_weights"])
        result = {}
        for name, row in runs.items():
            _metrics(row, steps, accelerator, runs[order[0]]["loss"])
            _selection(row, name, steps, accelerator, previous, key, baseline, 0 if earlier else 1)
            load = {k: _observation(row[k], cpus) for k in ("before", "after")}
            result[name] = dict(wall_s=row["wall_s"], training_s=row["training_s"], selection_s=row["selection_s"],
                                devices=row["devices"], loss=row["loss"], source=row["source"] or "fixed", load=load)
        if order == ("collect",):
            attempts.append(dict(seed=seed, **result["collect"]))
            continue
        losses = [r["loss"] for r in result.values()]
        gap = max(losses) - min(losses)
        _require(gap <= TOLERANCE, "Pairwise validation failed")
        best = min(("single", "joint"), key=lambda arm: result[arm]["wall_s"])
        for row in result.values():
            row["gap_percent"] = 100 * (row["wall_s"] / result[best]["wall_s"] - 1)
            for arm in ("cache", "budget"):
                row[f"saved_vs_{arm}_percent"] = 100 * (1 - row["wall_s"] / result[arm]["wall_s"])
            row["missed_best_fixed"] = (row["devices"] != result[best]["devices"]
                                        and result["joint"]["wall_s"] != result["single"]["wall_s"])
        evidence = runs["strict"]["device_selection"]["plan"]["profile_reuse"]
        comparisons.append(dict(seed=seed, steps=steps, best_fixed=best, reason=evidence["reason"],
                                cache_seed=53901 if earlier else 53902,
                                disagreement=evidence["reason"] == "profile_disagreement",
                                trial_winners=evidence["trial_winners"], validation_difference=gap, runs=result))
    _require(len(cpus) <= 1 and len(shared) == 1 and len(inputs) == len(weights) == len(cases),
             "Changed CPU inventory, workload, source or reused fixture")
    by_vote = {}
    for label, flag in (("agreement", False), ("disagreement", True)):
        subset = [c for c in comparisons if c["disagreement"] == flag]
        by_vote[label] = dict(count=len(subset), summary=_summary(subset) if subset else None)
    by_cache = {str(seed): _summary([c for c in comparisons if c["cache_seed"] == seed])
                for seed in sorted({c["cache_seed"] for c in comparisons})}
    runs = [row for case in cases for row in case["runs"].values()]
    return dict(training_runs=len(runs), complete=True, accelerator=accelerator, attempts=attempts,
                calibration_s=sum(a["selection_s"] for a in attempts), collection_s=sum(a["wall_s"] for a in attempts),
                total_s=sum(r["wall_s"] for r in runs), comparisons=comparisons, summary=_summary(comparisons),
                by_cache=by_cache, by_vote=by_vote,
                max_validation_difference=max(c["validation_difference"] for c in comparisons))


def replay(data):
    """Recompute choices from the two frozen training receipts only."""
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed calibration agreement study ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("calibration-agreement-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
