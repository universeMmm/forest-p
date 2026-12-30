"""Replay prior-only admission, time to target, held-out costs and worker accounting."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_launch_cost import _startup
from benchmarks.check_probe_budget import _feedback, _phases, _rebuild, _selection
from benchmarks.check_probe_windows import _formal, _same, _trial
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _quality(row, limit, targeted, spec=None):
    if spec is None:
        from benchmarks.run_probe_payback import design
        spec = design()

    q = row["quality"]
    steps = row["steps"]
    _require(type(steps) is int and 1 <= steps <= limit, "Invalid completed steps")
    _same(row["optimizer_steps"], steps, "optimizer updates")
    if not targeted:
        _require(q is None and steps == limit, "Fixed job stopped early")
        return {steps: row["loss"]}, row["training_s"]
    points = q["trajectory"]
    _require(type(points) is list and points and (steps == limit or steps % spec.every == 0),
             "Unexpected validation schedule")
    _same([p["step"] for p in points], [*range(spec.every, steps, spec.every), steps], "checks")
    elapsed, validation = 0., 0.
    for p in points:
        t, span = p["elapsed_seconds"], p["seconds"]
        _number(t, "time to validation", positive=True)
        _number(span, "validation cost", positive=True)
        _number(p["loss"], "validation loss")
        _same(p, dict(elapsed_seconds=t, seconds=span, step=p["step"], loss=p["loss"],
                      tokens=p["step"] * 64 * 128, cpu_threads=4), "validation checkpoint")
        _require(t > elapsed and t - elapsed + 1e-8 >= span, "Overlapping checks")
        _require(p["step"] == steps or p["loss"] > spec.target, "Training continued after reaching target")
        elapsed = t
        validation += span
    loop = q["training_with_validation_seconds"]
    _number(loop, "training with validation", positive=True)
    hit = row["loss"] <= spec.target
    _require(points[-1]["loss"] == row["loss"] and (hit or steps == limit)
             and elapsed <= loop and abs(loop - row["training_s"] - validation) <= 1e-8,
             "Invalid final check or validation accounting")
    _same(q, dict(target_loss=spec.target, validate_every=spec.every, max_steps=limit, reached=hit, trajectory=points,
                  first_hit_step=steps if hit else None, first_hit_seconds=elapsed if hit else None,
                  first_hit_tokens=row["tokens"] if hit else None, validation_seconds=validation,
                  training_with_validation_seconds=loop), "quality target")
    return {p["step"]: p["loss"] for p in points}, loop


def _workers(row, name):
    # A partially completed training run has no independent first-batch evidence.
    view = row if row.get("stored") else {k: v for k, v in row.items() if k != "stored"}
    formal = _formal(view, name, row["steps"])
    ranks = row["rank_seconds"]
    if row["formal"]["schedule"] == "native":
        _same(ranks, [], "native call timings")
        return {}
    _require(type(ranks) is list and len(ranks) == len(row["devices"]), "Missing worker clocks")
    _same(ranks[0], row["formal"]["trainer_seconds"], "coordinator clock")
    for values in ranks:
        _require(type(values) is list and len(values) == row["steps"], "Missing worker steps")
        for duration in values:
            _number(duration, "worker step", positive=True)
        # Rank zero releases the start barrier and waits for every worker
        # before stopping its clock. Calls on different ranks overlap.
        _require(sum(values) <= row["phases_s"]["training"] + 1e-8, "Worker times exceed training interval")
    if row["quality"]:
        step, start = 0, 0.
        for check in row["quality"]["trajectory"]:
            end = check["step"]
            required = sum(ranks[0][step:end]) + check["seconds"]
            _require(required <= check["elapsed_seconds"] - start + 1e-8,
                     "Validation checkpoint precedes its training updates")
            step, start = end, check["elapsed_seconds"]
    return dict(**formal, trainer_wall_s=[sum(v) for v in ranks], median_step_s=[median(v) for v in ranks])


def _reprice(policy, steps, samples):
    """Sensitivity only. The real launch knew the step limit, not the stop step."""
    from forest_p._device_selection import _apply_cost_history, _guard_start, _probe_plan
    from forest_p._selection_history import _independent_profiles

    revised = replace(policy, steps=steps, expected_steps=None)
    groups = ((0,), (0, 1))
    plan = _probe_plan(revised, len(groups))
    _apply_cost_history(revised, None, None, groups, (0,), plan,
                        snapshot=_independent_profiles(samples), payback_samples=samples)
    if revised.guard_probe_budget and revised.probe_budget_seconds:
        _guard_start(plan, [(n, s["seconds"]) for n, s in samples])
    return dict(steps=steps, approve=plan["skip_reason"] is None, reason=plan["skip_reason"],
                cost_s=plan["probe_cost_seconds"], saving_s=plan["saving_per_run_seconds"])


def _inputs(row, name, limit, prior, spec, expected_steps=None):
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.run_cpu_switch import _profiles
    from benchmarks.run_probe_payback import BUDGET
    from forest_p import _selection_history as history
    from forest_p._device_selection import AutoDevices

    n = spec.counts[name]
    previous = prior[:n]
    _require(len(previous) == n, "Missing preceding calibration")
    cached = previous[-1] if name == "cache" else None
    expected = dict(rows=n, history_sha256=previous[-1]["history_sha256"],
                    cache_sha256=cached["cache"]["cache_sha256"] if cached else None) if n else None
    _same(row["snapshot"], expected, "frozen history or timing cache")
    _require(row["forest_p_operators_enabled_in_training"] is True, "Unexpected operators")
    groups = {history._ranks(g): list(g) for g in ((0,), (0, 1))}
    pairs = [(r["stored"], dict(seconds=r["selection_s"], candidates=_profiles(r["device_selection"])))
             for r in previous]
    rows = [(history._ranks(s["ranks"]), s["source"], s["elapsed_s"], s["predicted_s"], None, s["steps"],
             json.dumps(trial)) for s, trial in pairs]
    # Replay all failure and drift barriers. Do not assume two rows imply two votes.
    samples = history._calibration_samples(rows, groups, 5, None, None)
    controls = _history(pairs, groups, steps=expected_steps or limit, cached=cached["device_selection"] if cached else None)
    _require(cached is None or not (controls["invalidate"] or controls.get("discard_cache")),
             "Cached control crosses a failure or drift boundary")
    policy = AutoDevices(lambda: None, limit, "tiny", root_node=0, inline_single=True, accelerator_primary=True,
                         repeats=5, max_probe_fraction=None if name in spec.collect else .25, expected_steps=expected_steps,
                         probe_payback=name.rsplit("_", 1)[-1] if name.endswith(("_median", "_eligible")) else "optimistic",
                         cache_dir="C", history_dir="H", guard_probe_budget=True,
                         probe_budget_seconds=0. if name in ("cache", "zero") else BUDGET)
    return n, expected, cached, policy, samples, controls


def _automatic(row, name, limit, accelerator, prior, keys, spec, *, expected_steps=None):
    from benchmarks.run_cpu_switch import _profiles
    from forest_p._device_selection import _digest as policy_digest

    n, expected, cached, policy, samples, controls = _inputs(row, name, limit, prior, spec, expected_steps)
    costs = [] if controls["invalidate"] else [(length, trial["seconds"]) for length, trial in samples]
    decision, raw = _rebuild(row, name, policy, accelerator, keys, costs=costs, samples=samples, controls=controls,
                             reused=cached)
    plan = decision["plan"]
    timing = plan.get("probe_timing", [])
    traces = row["trial_traces"]
    _require(type(traces) is list and len(traces) == len(timing), "Unmatched trial steps")
    for trace, record in zip(traces, timing, strict=True):
        _trial(record, trace, decision["roster"], 5, 1)
    if row["steps"] == limit:
        _hash(row["history_sha256"], "history file")
        _feedback(row, decision, raw, n, cached)
    else:
        _same(row["history_write"], dict(status="skipped", reason="partial_training", full_calibration=False,
                                         completed_steps=row["steps"]), "early-stop receipt")
        _same([row["stored"], row["history_count"], row["history_sha256"]],
              [None, n, expected["history_sha256"] if n else None], "partial launch history")
        _same(row["cache_count"], int(cached is not None or decision["cache_written"]), "cache count")
        if decision["cache_written"]:
            cache = row["cache"]
            _hash(cache["cache_key"], "cache key")
            _hash(cache["cache_sha256"], "cache file")
            _require(policy_digest((cache["cache_key"], ())) == decision["history_key"], "Wrong cache key")
            _same(cache, dict(cache_key=cache["cache_key"], cache_sha256=cache["cache_sha256"],
                              profiles_sha256=_digest(raw)), "completed trial cache")
        else:
            _same(row["cache"], cached["cache"] if cached else None, "untouched cache")
    if name in spec.collect:
        _require(decision["source"] == "measured" and row["stored"] and n == len(prior), "Invalid collection")
        prior.append(row)
    alternative = None
    if row["steps"] != limit and n and name != "cache":
        alternative = _reprice(policy, row["steps"], samples)
    return dict(available=len(samples), cost_source=plan["cost_source"], cost_prior=plan.get("cost_prior"),
                offline_at_stop=alternative,
                reason=decision["reason"], completed_candidates=plan["completed_candidates"],
                history_write=row["history_write"])


def _observations(case, accelerator, prior, keys, *, spec=None, forecasts=None, sequence=None):
    from benchmarks.check_profile_reuse import _metrics
    from benchmarks.run_probe_payback import FIXED, TOLERANCE, design

    spec = spec or design()
    result, curves = {}, []
    target = case["group"] != "fixed"
    rows = case["runs"]
    for name, row in rows.items():
        checks, loop = _quality(row, case["steps"], target, spec)
        curves.append(checks)
        # A quality job may finish earlier than the first job. Compare only
        # checkpoints seen by both jobs, including every shared validation.
        baseline = curves[0]
        delta = max(abs(checks[k] - baseline[k]) for k in checks.keys() & baseline.keys())
        _metrics(row, row["steps"], accelerator, rows[case["order"][0]]["loss"], trajectory_delta=delta)
        _phases(dict(row, training_s=loop))
        _startup(row)
        workers = _workers(row, name)
        if name in FIXED:
            _selection(row, "torch-" + accelerator if name == "torch" else name, case["steps"], accelerator, keys)
            _require(not row.keys() & {"snapshot", "trial_traces", "history_sha256"}, "Unexpected history")
            details = {}
        elif sequence is not None:
            details = sequence.check(row, name, keys)
        else:
            details = _automatic(row, name, case["steps"], accelerator, prior, keys, spec,
                                 expected_steps=(forecasts or {}).get(name))
        q = row["quality"]
        reached = q["reached"] if target else None
        first = row["phases_s"]["before_training"] + q["first_hit_seconds"] if reached else None
        result[name] = dict(wall_s=row["wall_s"], training_s=row["training_s"], selection_s=row["selection_s"],
                            steps=row["steps"], devices=row["devices"], source=row["source"] or "fixed",
                            loss=row["loss"], first_hit_s=first, reached=reached, workers=workers, **details)
    by_step = {}
    for curve in curves:
        for step, loss in curve.items():
            by_step.setdefault(step, []).append(loss)
    gap = max(max(v) - min(v) for v in by_step.values())
    _require(gap <= TOLERANCE, "Pairwise validation gap exceeds tolerance")
    return dict(group=case["group"], seed=case["seed"], limit=case["steps"], validation_difference=gap, runs=result)


def _compare(case, prior):
    from benchmarks.run_probe_payback import FIXED, PRIOR

    rows = case["runs"]
    eligible = [m for m in FIXED if rows[m]["reached"] is not False]
    winner = min(eligible, key=lambda m: rows[m]["wall_s"]) if eligible else None
    case["best_fixed"] = winner
    for name, row in rows.items():
        if not winner or row["reached"] is False:
            row.update(gap_percent=None, first_hit_gap_percent=None)
        else:
            row["gap_percent"] = 100 * (row["wall_s"] / rows[winner]["wall_s"] - 1)
            row["first_hit_gap_percent"] = (100 * (row["first_hit_s"] /
                min(rows[m]["first_hit_s"] for m in eligible) - 1) if row["reached"] else None)
        # These are two different scenarios. Existing histories are already
        # available. Dedicated collection pays for the whole earlier job.
        row["dedicated_collection_s"] = sum(v["wall_s"] for v in prior[:PRIOR.get(name, 0)])
        row["saving_vs_zero_s"] = (rows["zero"]["wall_s"] - row["wall_s"]
                                   if row["reached"] is not False and rows["zero"]["reached"] is not False else None)
    case["paired"] = {}
    for name in ("one", "two"):
        old, new = rows[name], rows[name + "_median"]
        if old["reached"] is not False and new["reached"] is not False:
            case["paired"][name] = dict(wall_saved_s=old["wall_s"] - new["wall_s"],
                                        selection_saved_s=old["selection_s"] - new["selection_s"],
                                        avoided_probe=(old["source"] == "measured" and new["source"] == "budget"
                                                       and new["completed_candidates"] == 0))


def _summaries(cases):
    summary = {}
    for name in cases[0]["runs"]:
        rows = [c["runs"][name] for c in cases]
        good = [row["gap_percent"] for row in rows if row["gap_percent"] is not None]
        timed = [row["first_hit_gap_percent"] for row in rows if row["first_hit_gap_percent"] is not None]
        summary[name] = dict(eligible=len(good), missed=sum(r["reached"] is False for r in rows),
                             fresh=sum(r["source"] == "measured" for r in rows),
                             partial=sum(r["source"] == "budget" and r["completed_candidates"] > 0 for r in rows),
                             median_gap_percent=median(good) if good else None,
                             worst_gap_percent=max(good) if good else None,
                             median_first_hit_gap_percent=median(timed) if timed else None,
                             worst_first_hit_gap_percent=max(timed) if timed else None)
    return summary


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG
    from benchmarks.run_probe_payback import BUDGET, CASES, PROTOCOL, TOLERANCE

    device = data["accelerator"]
    _require(device in ("mps", "cuda:0"), "Unknown accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "preparation")},
          dict(protocol=PROTOCOL, accelerator=device, batch=64, cpu_threads=4, precision="float32",
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "protocol")
    prep = data["preparation"]
    receipt = prep["receipt"]
    _require(set(prep) == {"wall_s", "receipt"} and set(receipt) == {"files", "bytes", "seconds"}
             and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("files", "bytes")), "Missing preparation")
    _number(prep["wall_s"], "import setup", positive=True)
    _number(receipt["seconds"], "compile time", positive=True)
    _require(prep["wall_s"] >= receipt["seconds"], "Setup exceeds command time")
    _require(type(data["cases"]) is list and len(data["cases"]) == len(CASES), "Wrong number of cases")
    originals, arms, sources, inputs, weights = {}, {}, set(), set(), {}
    short, fixed, targets = [], [], []
    for case, (group, seed, limit, order) in zip(data["cases"], CASES, strict=True):
        _same([case["group"], case["seed"], case["steps"], case["order"], list(case["runs"])],
              [group, seed, limit, list(order), list(order)], "workload, seed, steps or launch order")
        _same(case["workload_config"], CONFIG, "workload config")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False), "optimizer")
        _hash(case["source_sha256"], "source")
        f = case["fixture"]
        _require(set(f) == {"train", "valid", "initial_weights", "corpus"}, "Unexpected fixture")
        for k in f:
            _hash(f[k], k)
        sources.add((case["source_sha256"], f["corpus"], f["valid"]))
        inputs.add(f["train"])
        _require(weights.setdefault(seed, f["initial_weights"]) == f["initial_weights"], "Seed changed initial state")
        prior = originals.setdefault(group, [])
        result = _observations(case, device, prior, arms.setdefault(group, set()))
        if limit == 64:
            short.append(result)
        else:
            _compare(result, prior)
            (fixed if group == "fixed" else targets).append(result)
    _require(len(sources) == 1 and len(inputs) == len(CASES) and len(set(weights.values())) == len(weights),
             "Mismatched source, corpus, inputs or initial weights")
    _require(all(len(keys) == 1 for keys in arms.values()) and len(set.union(*arms.values())) == len(arms),
             "Incompatible history or lost target isolation")
    pairs = [r for group in originals.values() for r in group]
    _require(len(pairs) == len(originals) * 2 == len({r["history_sha256"] for r in pairs})
             == len({r["stored"]["calibration_sha256"] for r in pairs}), "Duplicated calibration evidence")
    return dict(complete=True, accelerator=device, preparation=prep, training_runs=sum(len(c[-1]) for c in CASES),
                calibration_runs=len(pairs), short=short, fixed=fixed, targets=targets,
                fixed_summary=_summaries(fixed), target_summary=_summaries(targets),
                all_targets_reached=all(row["reached"] for c in targets for row in c["runs"].values()),
                max_validation_difference=max(c["validation_difference"] for c in short + fixed + targets))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed probe payback report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("probe-payback-m5.json"))
    args = parser.parse_args(argv)
    try:
        result = replay(_load(args.input))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
