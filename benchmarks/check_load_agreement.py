"""Verify checked calibrations, post-training writes and budget selection offline."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _load_checks(row, collect, cpus):
    from benchmarks.check_cpu_load import _observation
    from benchmarks.check_profile_reuse import _same

    report = row["device_selection"]["cpu_load"]
    states = {}
    phases = ("start", "after_probe", "after_training") if collect else ("start", "after_training")
    inside = 0.
    for phase in phases:
        current = report if phase == "start" else report[phase]
        host, = current["hosts"]
        state = states[phase] = _observation(host, cpus)
        if phase == "start":
            _same(current["status"], state, "initial CPU state")
        else:
            _same(current, dict(status=state, hosts=[host]), "CPU state")
        if phase != "after_training":
            inside += host["seconds"]
        if state != "clear":
            break
    _require(set(report) == {"hosts", "status"} | (set(states) - {"start"}), "Unexpected CPU observation phases")
    _require(("history_key" in row["device_selection"]) == ("after_training" in states),
             "History access does not match CPU observations")
    if "after_training" in states:
        elapsed = row["stored"]["elapsed_s"] if row["stored"] else row["training_s"]
        _require(row["selection_s"] + elapsed + host["seconds"] <= row["wall_s"] + 1.e-8,
                 "Training and CPU observation exceed wall time")
    return states, inside


def _feedback(row, collect, states, trial, prior_count):
    from benchmarks.check_calibration_agreement import _stored
    from benchmarks.check_profile_reuse import _same

    skipped = next((f"cpu_{phase}_{state}" for phase, state in states.items() if state != "clear"), None)
    recorded = row["stored"] is not None
    if skipped:
        _require(not recorded, "A guarded launch recorded feedback under load")
        status, reason = "skipped", skipped
    elif recorded:
        _stored(row, row["device_selection"], trial)
        status, reason = "recorded", "committed"
    else:
        status, reason = "failed", "storage_error"
    _same(row["history_write"], dict(status=status, reason=reason, full_calibration=collect and recorded),
          "history write receipt")
    _same(row["history_count"], prior_count + int(recorded), "SQLite launch count")


def _cache(row, trial, key):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_load_agreement import _policy_digest

    cache = row["cache"]
    if cache is None:
        _require(row["stored"] is None, "Missing committed calibration cache")
        return False
    _hash(cache["cache_key"], "cache key")
    _hash(cache["cache_sha256"], "cache")
    _require(_policy_digest((_policy_digest((cache["cache_key"], ())), "cpu-clear-v1")) == key,
             "Cache and guarded history do not match")
    _same(cache, dict(cache_key=cache["cache_key"], cache_sha256=cache["cache_sha256"],
                      profiles_sha256=_digest(trial["candidates"])), "guarded cache profiles")
    return True


def _trials(records, groups):
    from forest_p import _selection_history as history

    rows = [(history._ranks(stored["ranks"]), stored["source"], stored["elapsed_s"], stored["predicted_s"],
             None, stored["steps"], json.dumps(trial)) for stored, trial in records]
    return history._recent_calibrations(rows, groups, 5)


def _selection(row, method, steps, accelerator, groups, records, keys, cpus, baseline):
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_load_agreement import GROUPS, _policy, _profiles
    from forest_p._cluster_membership import ClusterMembership, ClusterRank
    from forest_p._device_selection import _load_fallback, _probe_plan, _reuse_profiles, _score, _validated

    actual = row["device_selection"]
    if method in ("single", "joint"):
        _require(actual is None and row["selection_s"] == 0 and row["source"] is None
                 and not row.keys() & {"stored", "history_write", "history_count", "baseline", "cache"},
                 "Fixed control used automatic selection or history")
        _same(row["devices"], [accelerator] if method == "single" else [accelerator, "cpu"], "fixed devices")
        return {}
    collect = method == "collect"
    policy = _policy(method, steps)
    states, elapsed = _load_checks(row, collect, cpus)
    key = actual.get("history_key")
    info = None
    if "history_key" in actual:
        _hash(key, "guarded history key")
        keys.add(key)
        cached = _score(policy, records[-1][1]["candidates"]) if records and not collect else None
        info = _history(records, groups, steps=steps, cached=cached)
        if info.get("discard_cache"):
            cached = None
    plan = _probe_plan(policy, len(GROUPS))
    plan.update(candidate_count=3, completed_candidates=3 if collect else 0, pruned_candidates=0, overrun_seconds=0.)
    trial, written = None, False
    if collect:
        _require("baseline" not in row, "Calibration must start without a raw cache")
        raw = _validated(_profiles(actual), GROUPS, 5)
        elapsed += sum(c["setup_seconds"] + sum(c["step_seconds"]) for c in raw)
        decision, source = _score(policy, raw), "measured"
        trial = dict(seconds=row["selection_s"], candidates=raw)
        written = _cache(row, trial, key)
    else:
        _require("cache" not in row, "Unexpected additional cache")
        _same(row["baseline"], baseline, "frozen evidence")
        if states["start"] != "clear":
            ranks = tuple(ClusterRank(i, i, 0, "A", d) for i, d in enumerate((accelerator, "cpu")))
            fallback = _load_fallback(ClusterMembership(1, 0, ranks), policy, GROUPS, actual["cpu_load"])
            decision = dict(selected_ranks=list(fallback), baseline_rank=None, candidates=[],
                            reason="cpu_" + states["start"], steps=steps)
            source = "load"
        else:
            decision, source = cached, "cache"
            if method == "strict":
                decision = _reuse_profiles(policy, None, GROUPS, key, info, plan,
                                           trials=_trials(records, groups), cached=cached)
                source = "profiles"
            if decision is None:
                decision = dict(selected_ranks=[0], baseline_rank=None, candidates=[], reason=plan["skip_reason"],
                                steps=steps, probe_steps=plan["probe_steps"])
                source = "budget"
    _require(0 < row["selection_s"] and elapsed <= row["selection_s"] + 1.e-8,
             "Probe and CPU observations exceed selection time")
    if info is not None:
        decision.update(history_key=key, history=info)
    action = {"measured": "probe", "cache": "reuse", "profiles": "reuse", "budget": "direct", "load": "direct"}
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    decision.update(source=source, action=action[source], plan=plan, roster=roster, cache_written=written,
                    cpu_load=actual["cpu_load"], calibration_seconds=row["selection_s"])
    _same(actual, decision, f"{method} decision")
    _same(row["devices"], [roster[i]["device"] for i in decision["selected_ranks"]], "selected devices")
    _require(row["source"] == source, "Incorrect source")
    _feedback(row, collect, states, trial, len(records))
    if collect and row["stored"] is not None:
        records.append((row["stored"], trial))
    return dict(load=states, history_write=row["history_write"], cache_written=written,
                reason=plan.get("profile_reuse", {}).get("reason", decision["reason"]))


def _summary(comparisons):
    from benchmarks.run_load_agreement import ARMS

    summary = {}
    for arm in ARMS:
        rows = [c["runs"][arm] for c in comparisons]
        metrics = dict(missed_best_fixed=sum(r["missed_best_fixed"] for r in rows))
        for field in ("wall_s", "gap_percent", "saved_vs_cache_percent"):
            values = [r[field] for r in rows]
            metrics["median_" + field] = median(values)
            metrics["worst_" + field] = (min if field.startswith("saved") else max)(values)
        summary[arm] = metrics
    return summary


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG, _metrics, _same
    from benchmarks.run_load_agreement import CASES, COLLECT, GROUPS, PROTOCOL, TOLERANCE, _choice
    from forest_p import _selection_history as history

    accelerator = data["accelerator"]
    _require(data["complete"] is True and data["protocol"] == PROTOCOL and accelerator in ("mps", "cuda:0")
             and data["precision"] == "float32" and data["tolerance"] == TOLERANCE, "Incomplete or wrong protocol")
    _same([data["batch"], data["cpu_threads"]], [64, 4], "batch or CPU threads")
    cases = data["cases"]
    count = len(cases) - len(CASES)
    _require(type(cases) is list and 2 <= count <= len(COLLECT), "Missing or extra launches")
    groups = {history._ranks(group): list(group) for group in GROUPS}
    protocol = [(seed, ("collect",)) for seed in COLLECT[:count]] + list(CASES)
    records, retained, attempts, comparisons = [], [], [], []
    keys, cpus, shared, inputs, weights = set(), set(), set(), set(), set()
    raw = None
    baseline = data["baseline"]
    for index, (case, (seed, order)) in enumerate(zip(cases, protocol, strict=True)):
        collect = index < count
        if collect:
            _require(len(records) < 2, "Collection must stop after two committed calibrations")
        if index == count:
            _require(len(records) == 2 or count == len(COLLECT), "Collection stopped prematurely")
            trials = _trials(records, groups)
            digest = baseline["history_sha256"]
            if records:
                _hash(digest, "history snapshot")
            else:
                _require(digest is None, "Unexpected nonempty history")
            _same(baseline, dict(seeds=retained, history_sha256=digest, eligible=len(trials),
                                 trials_sha256=_digest(trials), cache=raw), "frozen calibration baseline")
            _same(data["choice"], _choice(trials), "budget scores or first joint budget")
        steps = 128 if collect else data["choice"]["steps"]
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
        for method, row in runs.items():
            _metrics(row, steps, accelerator, runs[order[0]]["loss"])
            evidence = _selection(row, method, steps, accelerator, groups, records, keys, cpus, baseline)
            result[method] = dict(wall_s=row["wall_s"], training_s=row["training_s"], selection_s=row["selection_s"],
                                  devices=row["devices"], loss=row["loss"], source=row["source"] or "fixed", **evidence)
        if collect:
            attempts.append(dict(seed=seed, **result["collect"]))
            if runs["collect"]["stored"] is not None:
                retained.append(seed)
                raw = runs["collect"]["cache"]
            continue
        losses = [r["loss"] for r in result.values()]
        gap = max(losses) - min(losses)
        _require(gap <= TOLERANCE, "Pairwise validation failed")
        best = min(("single", "joint"), key=lambda m: result[m]["wall_s"])
        for row in result.values():
            row["gap_percent"] = 100 * (row["wall_s"] / result[best]["wall_s"] - 1)
            row["saved_vs_cache_percent"] = 100 * (1 - row["wall_s"] / result["cache"]["wall_s"])
            row["missed_best_fixed"] = (row["devices"] != result[best]["devices"]
                                        and result["single"]["wall_s"] != result["joint"]["wall_s"])
        comparisons.append(dict(seed=seed, steps=steps, best_fixed=best, validation_difference=gap, runs=result))
    _require(len(keys) <= 1 and len(cpus) <= 1 and len(shared) == 1 and len(inputs) == len(weights) == len(cases),
             "Changed history, host or source, or repeated inputs")
    runs = [r for case in cases for r in case["runs"].values()]
    return dict(complete=True, training_runs=len(runs), accelerator=accelerator, calibration_attempts=count,
                recorded_calibrations=len(records), eligible_calibrations=len(trials), retained_seeds=retained,
                calibration_s=sum(a["selection_s"] for a in attempts), collection_s=sum(a["wall_s"] for a in attempts),
                total_s=sum(r["wall_s"] for r in runs), choice=data["choice"], attempts=attempts,
                strict_joint_runs=sum(c["runs"]["strict"]["source"] == "profiles"
                                      and len(c["runs"]["strict"]["devices"]) == 2 for c in comparisons),
                comparisons=comparisons, summary=_summary(comparisons),
                max_validation_difference=max(c["validation_difference"] for c in comparisons))


def replay(data):
    """Reconstruct the exact history and CPU states without reading the live host or SQLite."""
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed load agreement study ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("load-agreement-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
