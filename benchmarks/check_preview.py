"""Check paired training, reconstruct pre-launch choices and distinguish actual launches from forecasts."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_payback import _inputs, _observations
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _forecast(row, name, prior, observation, runs):
    _same(sorted(observation), ["after", "before", "report", "runs", "wall_s"], "preview fields")
    _same(observation["runs"], runs, "preview order")
    _hash(observation["before"], "preview file inventory")
    _require(observation["before"] == observation["after"], "Preview mutated inputs or produced output")
    return _decision(row, name, prior, observation["report"], runs, observation["wall_s"])


def _decision(row, name, prior, report, runs, wall):
    from benchmarks.run_preview import SPEC
    from forest_p._device_selection import _admit_trial, _apply_cost_history, _guard_start, _probe_plan, _score
    from forest_p._selection_history import _independent_profiles
    from forest_p._selection_preview import summarize

    _number(wall, "preview wall time", positive=True)
    _number(report["preview_seconds"], "decision time", positive=True)
    _require(wall >= report["preview_seconds"], "Preview exceeds process time")
    _, _, _, policy, samples, controls = _inputs(row, name, row["steps"], prior, SPEC)
    groups = ((0,), (0, 1))
    policy = replace(policy, expected_runs=runs)
    plan = _probe_plan(policy, len(groups))
    votes = _independent_profiles(samples)
    if controls["invalidate"]:
        votes, samples = [], []
    _apply_cost_history(policy, None, None, groups, (0,), plan, snapshot=votes, payback_samples=samples)
    _guard_start(plan, [(length, trial["seconds"]) for length, trial in samples])
    actual = row["device_selection"]
    expected = dict(baseline_rank=None, candidates=[], steps=row["steps"], plan=plan,
                    history=controls, roster=actual["roster"], history_key=actual["history_key"])
    if plan["skip_reason"]:
        expected.update(source="budget", action="direct", selected_ranks=[0], reason=plan["skip_reason"],
                        probe_steps=plan["probe_steps"])
    else:
        expected.update(source="pending", action="probe", selected_ranks=None, reason="probe_required")
        elapsed = report["plan"]["budget_guard"]["checks"][0]["elapsed_seconds"]
        _number(elapsed, "admission time")
        plan.update(probe_timing=[], budget_guard=dict(method="fastest_completed", checks=[]))
        _require(elapsed <= report["preview_seconds"] and _admit_trial(plan, elapsed, 2), "Invalid first admission")
    plan.update(completed_candidates=0, pruned_candidates=1, candidate_count=2, overrun_seconds=0.)
    records = votes if policy.probe_payback == "optimistic" else samples
    scores = [_score(policy, trial["candidates"]) for _, trial in records]
    forecast = summarize(policy, expected, groups, (0,), perf_counter(), scores=scores)
    forecast["preview_seconds"] = report["preview_seconds"]
    _same(report, forecast, "decision before training")
    if runs == 1:
        # A pending preview predicts a trial, not its winner.
        _require(actual["source"] == ("measured" if expected["source"] == "pending" else "budget"),
                 "Preview did not anticipate actual admission")
        if expected["source"] == "budget":
            _same([actual["reason"], actual["selected_ranks"]], [expected["reason"], [0]], "direct launch")
    estimate = forecast["estimate"]
    return dict(runs=runs, wall_s=wall, decision_s=report["preview_seconds"],
                would_probe=estimate["would_probe"], reason=forecast["reason"],
                hypothetical=runs != 1, probe_cost_s=estimate["probe_cost_seconds"],
                saving_s=estimate["saving_per_run_seconds"], minimum_runs=estimate["minimum_runs"],
                net_s=estimate["net_saving_seconds"])


def _sensitivity(data):
    """Vary one forecast input at a time. No timings from the held-out trainings enter pricing."""
    from benchmarks.check_probe_payback import _reprice
    from benchmarks.run_preview import SPEC

    prior = [data["cases"][i]["runs"][key] for i, key in enumerate(SPEC.collect)]
    launch = data["cases"][2]["runs"]["two"]
    results = []
    for key in ("two", "two_median", "two_eligible"):
        _, _, _, policy, samples, history = _inputs(launch, key, 384, prior, SPEC)
        _require(not history["invalidate"], "Historical sensitivity window was invalidated")
        for steps in (256, 320, 384, 512, 768, 1024):
            for runs in (1, 3, 8):
                forecast = _reprice(replace(policy, expected_runs=runs), steps, samples)
                results.append(dict(policy=policy.probe_payback, expected_runs=runs, **forecast))
    return dict(hypothetical=True, prior_seeds=[c["seed"] for c in data["cases"][:2]], scenarios=results)


def previous(data):
    from benchmarks.check_probe_payback import replay as check

    check(data)
    with _offline_package(_PACKAGE):
        return _sensitivity(data)


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG
    from benchmarks.run_preview import BUDGET, CASES, ORDER, PROTOCOL, SPEC, TOLERANCE

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "preparation")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, cpu_threads=4, precision="float32",
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "preview study protocol")
    prep = data["preparation"]
    receipt = prep["receipt"]
    _require(set(prep) == {"wall_s", "receipt"} and set(receipt) == {"files", "bytes", "seconds"}
             and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("files", "bytes")), "Missing preparation")
    _number(prep["wall_s"], "preparation", positive=True)
    _number(receipt["seconds"], "compile time", positive=True)
    _require(prep["wall_s"] >= receipt["seconds"], "Compilation exceeds preparation")
    _require(type(data["cases"]) is list and len(data["cases"]) == len(CASES), "Wrong case count")
    sources, inputs, weights, keys, hashes = set(), set(), set(), set(), set()
    prior, previews, comparisons, matches = [], [], [], 0
    for case, (seed, limit, order) in zip(data["cases"], CASES, strict=True):
        _same([case["group"], case["seed"], case["steps"], case["order"], list(case["runs"])],
              ["fixed", seed, limit, list(order), list(order)], "seed, steps or launch order")
        _same(case["workload_config"], CONFIG, "workload config")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False), "optimizer")
        _hash(case["source_sha256"], "source")
        f = case["fixture"]
        _require(set(f) == {"train", "valid", "initial_weights", "corpus"}, "Unexpected fixture")
        for k in f:
            _hash(f[k], k)
        inputs.add(f["train"])
        weights.add(f["initial_weights"])
        sources.add((case["source_sha256"], f["corpus"], f["valid"]))
        result = _observations(case, accelerator, prior, keys, spec=SPEC)
        observed = {}
        for name, row in case["runs"].items():
            _hash(row["report_sha256"], "raw run")
            hashes.add(row["report_sha256"])
            _require(row["quality_prior"] is None, "Unexpected stopping priors")
            observed[name] = {k: result["runs"][name][k] for k in ("wall_s", "selection_s", "devices", "loss", "source")}
            if name not in SPEC.counts:
                _require("previews" not in row, "Manual job previewed")
                continue
            counts = (1, 3, 8) if name == "two_eligible" else (1,)
            records = row["previews"]
            _require(type(records) is list and len(records) == len(counts), "Missing previews")
            forecasts = [_forecast(row, name, prior, p, count) for count, p in zip(counts, records, strict=True)]
            _require(len({p["before"] for p in records}) == 1, "Changed evidence across forecasts")
            previews.extend(forecasts)
            observed[name]["previews"] = forecasts
            matches += 1
        if limit == 384:
            best = min(("single", "joint"), key=lambda k: observed[k]["wall_s"])
            baseline = observed[best]["wall_s"]
            for k in ORDER[2:]:
                item = observed[k]
                item["gap_percent"] = 100 * (item["wall_s"] / baseline - 1)
                item["with_one_preview_s"] = item["wall_s"] + item["previews"][0]["wall_s"]
            comparisons.append(dict(seed=seed, best_manual=best, validation_difference=result["validation_difference"],
                                    runs=observed))
    _require(len(sources) == len(keys) == 1 and len(inputs) == len(weights) == 4 and len(hashes) == 16,
             "Inconsistent workload or duplicate input, weights or report")
    _require(len(prior) == 2 and len({p["history_sha256"] for p in prior}) == 2, "Expected separate calibrations")
    gaps = {}
    for k in ORDER[2:]:
        values = [case["runs"][k]["gap_percent"] for case in comparisons]
        gaps[k] = dict(median=median(values), worst=max(values))
    # Keep realized opportunities separate from projected credits. Separate
    # processes can have different wall times even when both run one device.
    opportunities = []
    for case in comparisons:
        jobs = case["runs"]
        route = jobs["two_eligible"]
        if route["source"] == "budget":
            opportunities.append(dict(seed=case["seed"],
                                      joint_advantage_s=jobs["single"]["wall_s"] - jobs["joint"]["wall_s"],
                                      actual_probe_advantage_s={k: jobs["zero"]["wall_s"] - jobs[k]["wall_s"]
                                                                for k in ("cold", "two") if jobs[k]["source"] == "measured"},
                                      elapsed_vs_default_s=route["wall_s"] - jobs["two"]["wall_s"],
                                      elapsed_vs_zero_s=route["wall_s"] - jobs["zero"]["wall_s"]))
    return dict(complete=True, training_runs=len(hashes), previews=len(previews), comparison_groups=len(comparisons),
                matched_launches=matches, preparation_s=prep["wall_s"], prior_wall_s=sum(r["wall_s"] for r in prior),
                prior_selection_s=sum(r["selection_s"] for r in prior),
                preview_wall_median_s=median(p["wall_s"] for p in previews),
                preview_decision_median_s=median(p["decision_s"] for p in previews),
                preview_wall_total_s=sum(p["wall_s"] for p in previews), gap_percent=gaps, comparisons=comparisons,
                sensitivity=_sensitivity(data), skipped_probe_comparisons=opportunities)


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed preview report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, default=Path(__file__).with_name("preview-m5.json"))
    group.add_argument("--previous", action="store_true",
                       help="Verify the earlier probe payback archive and reprice its first two calibrations.")
    args = parser.parse_args(argv)
    try:
        result = (previous(_load(Path(__file__).with_name("probe-payback-m5.json")))
                  if args.previous else replay(_load(args.input)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
