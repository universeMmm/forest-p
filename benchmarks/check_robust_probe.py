"""Verify trials and cumulative, quality-matched times at both model widths without a device."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_payback import _observations
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.check_repeat_training import _case, _Chain, _inputs
from benchmarks.compare_qwen_cluster import _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _shape(workload):
    from benchmarks.check_profile_reuse import CONFIG

    if workload == "tiny":
        return CONFIG
    _require(workload == "wide", "Unknown model")
    return dict(CONFIG, name="wide", width=640, ffn=2560)


def _margin(decision):
    """Expose why a faster projection can still lose to the single accelerator."""
    if len(decision["candidates"]) != 2:
        return None
    base, joint = decision["candidates"]
    minimum = decision["min_gain"] * base["projected_seconds"]
    noise = base["uncertainty_seconds"] + joint["uncertainty_seconds"]
    saving = base["projected_seconds"] - joint["projected_seconds"]
    threshold = max(minimum, noise)
    _require((saving > threshold) == (decision["selected_ranks"] == joint["ranks"]), "Invalid joint margin")
    return dict(joint_saving_s=saving, minimum_gain_s=minimum, noise_s=noise, required_s=threshold,
                above_threshold_s=saving - threshold)


def _forecasts(prior, steps, jobs):
    """Reprice each prior separately at the requested length, before seeing the controls."""
    from benchmarks.run_cpu_switch import _profiles
    from benchmarks.robust_archive import _plans
    from forest_p._device_selection import AutoDevices, _rescore_profiles, _score
    from forest_p._selection_history import _independent_profiles

    policy = AutoDevices(lambda: None, steps, "tiny", root_node=0, accelerator_primary=True,
                         repeats=5, inline_single=True)
    trials, samples = [], []
    for seed, row in prior:
        profiles = _profiles(row["device_selection"])
        samples.append((row["steps"], dict(seconds=row["selection_s"], candidates=profiles)))
        decision = _score(policy, profiles)
        base, joint = decision["candidates"]
        trials.append(dict(seed=seed, selected=decision["selected_ranks"], single_s=base["projected_seconds"],
                           joint_s=joint["projected_seconds"], **_margin(decision)))
    result = _plans(prior, steps, True, jobs)
    # Only short trials existed at the first decision. No same-length
    # observations or feedback from the future holdouts are allowed here.
    decision, evidence = _rescore_profiles(policy, None, _independent_profiles(samples), [])
    result.update(trials=trials, median_joint_saving_s=median(r["joint_saving_s"] for r in trials),
                  hypothetical_profile_vote=dict(evidence=evidence,
                                                 selected_ranks=decision["selected_ranks"] if decision else None))
    return result


def _holdout(result, case, forecast):
    from benchmarks.run_robust_probe import AUTO

    observations = {}
    for name, row in case["runs"].items():
        info = result["runs"][name]
        report = {k: info[k] for k in ("loss", "wall_s", "training_s", "devices", "source", "selection_s")}
        observations[name] = report
        if name not in AUTO:
            continue
        plan, stored = row["device_selection"]["plan"], row["stored"]
        estimate = stored["predicted_s"]
        report.update(reason=info["reason"], invalidated=info["invalidated"], expected_runs=plan["expected_runs"],
                      scoring=_margin(row["device_selection"]),
                      probe_cost_s=plan["probe_cost_seconds"], projected_saving_s=plan["saving_per_run_seconds"],
                      selected_forecast_s=estimate, selected_elapsed_s=stored["elapsed_s"],
                      error_s=None if estimate is None else stored["elapsed_s"] - estimate)
        if name == "robust" and plan.get("cost_prior"):
            report.update(credits=plan["cost_prior"]["robust_savings"])

    best = min(("single", "joint"), key=lambda k: observations[k]["wall_s"])
    single, joint = (observations[k]["wall_s"] for k in ("single", "joint"))
    for name in AUTO:
        item = observations[name]
        item["gap_percent"] = 100 * (item["wall_s"] / observations[best]["wall_s"] - 1)
        item["saved_vs_zero_s"] = observations["zero"]["wall_s"] - item["wall_s"]
    loop_saving = observations["single"]["training_s"] - observations["joint"]["training_s"]
    return dict(seed=case["seed"], steps=case["steps"], best_manual=best, manual_joint_saving_s=single - joint,
                manual_loop_saving_s=loop_saving, manual_joint_extra_overhead_s=loop_saving - (single - joint),
                forecast_minus_manual_saving_s=forecast["median_joint_saving_s"] - (single - joint),
                validation_difference=result["validation_difference"], runs=observations)


def _accounting(cases, comparisons, prior):
    from benchmarks.run_robust_probe import AUTO
    from forest_p.payback import Run, compare_runs

    def compare(name, baseline, setup=0.):
        payload = _inputs(cases, name, baseline, prior_cost=setup)
        for key in ("baseline", "candidate"):
            payload[key] = [Run(**entry) for entry in payload[key]]
        return compare_runs(**payload)

    times = {k: math.fsum(c["runs"][k]["wall_s"] for c in comparisons) for k in ("single", "joint", *AUTO)}
    gaps = {}
    for name in AUTO:
        values = [c["runs"][name]["gap_percent"] for c in comparisons]
        gaps[name] = dict(median=median(values), worst=max(values))
    prior_wall = math.fsum(r["wall_s"] for r in prior)
    return dict(total_s=times, manual_gap_percent=gaps, prior_wall_s=prior_wall,
                prior_selection_s=math.fsum(r["selection_s"] for r in prior),
                against_zero={name: compare(name, "zero") for name in ("optimistic", "robust")},
                including_prior_vs_zero={name: compare(name, "zero", prior_wall) for name in ("optimistic", "robust")},
                robust_vs_default=compare("robust", "optimistic"))


def _workload(cases, accelerator, design):
    from benchmarks.run_robust_probe import AUTO, SPEC

    model, seed, calibration, steps, jobs, order = design
    config = _shape(model)
    prior, keys, comparisons = [], set(), []
    for index, name in enumerate(SPEC.collect):
        case = cases[index]
        _case(case, seed + index, calibration, (name,), config=config)
        _observations(case, accelerator, prior, keys, spec=SPEC)
    _require(len(prior) == 2 and len(keys) == 1, "Missing paired calibrations")
    _require(len({r["history_sha256"] for r in prior}) == len({r["stored"]["calibration_sha256"] for r in prior}) == 2,
             "Calibration history did not advance")
    forecast = _forecasts([(seed + i, row) for i, row in enumerate(prior)], steps, jobs)
    for offset, case in enumerate(cases[2:]):
        if offset % jobs == 0:
            chain = _Chain(accelerator, prior, steps=steps, jobs=jobs, arms=AUTO)
        chain.index = offset % jobs
        _case(case, seed + 10 + offset, steps, order if offset == 0 else order[::-1], config=config)
        result = _observations(case, accelerator, [], keys, sequence=chain)
        comparisons.append(_holdout(result, case, forecast))
    _require(len(keys) == 1, "History key changed within a workload")
    _require(len({case["fixture"]["valid"] for case in cases}) == 1, "Changed validation fixture")
    _require(all("previews" not in row for case in cases for row in case["runs"].values()),
             "Unexpected preview cost")
    return keys.pop(), dict(model=model, expected_runs=jobs, forecast=forecast, comparisons=comparisons,
                            accounting=_accounting(cases[2:], comparisons, prior))


def _replay(data):
    from benchmarks.run_robust_probe import BUDGET, DESIGNS, PROTOCOL, TOLERANCE

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _require(isinstance(data["trainer_version"], str) and data["trainer_version"].strip(), "Missing version")
    _same({k: v for k, v in data.items() if k not in ("cases", "preparation", "trainer_version")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "study protocol")
    cases = data["cases"]
    _require(type(cases) is list and len(cases) == 4 * len(DESIGNS), "Missing study runs")
    prep = data["preparation"]
    _number(prep["wall_s"], "preparation", positive=True)
    _number(prep["receipt"]["seconds"], "compilation", positive=True)
    _require(prep["wall_s"] >= prep["receipt"]["seconds"] and
             all(type(prep["receipt"][k]) is int and prep["receipt"][k] > 0 for k in ("bytes", "files")),
             "Invalid preparation receipt")
    keys, workloads = set(), {}
    for index, design in enumerate(DESIGNS):
        key, group = _workload(cases[4 * index:4 * index + 4], accelerator, design)
        keys.add(key)
        workloads[design[0]] = group
    _require(len(keys) == len(DESIGNS), "A different model used the same history key")
    _require(len({(c["source_sha256"], c["fixture"]["corpus"]) for c in cases}) == 1, "Changed source or corpus")
    for field in ("initial_weights", "train"):
        _require(len({c["fixture"][field] for c in cases}) == len(cases), "Duplicate seed fixture")
    ids = [r["report_sha256"] for c in cases for r in c["runs"].values()]
    _require(len(ids) == len(set(ids)), "Duplicate report")
    return dict(complete=True, trainer_version=data["trainer_version"], training_runs=len(ids),
                comparison_groups=sum(len(w["comparisons"]) for w in workloads.values()),
                preparation_s=prep["wall_s"], workloads=workloads)


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed robust probe study ({exc})") from exc


def _summary(report):
    """Show paired end-to-end costs separately from the cost of acquiring history."""
    lines = [f"{report['training_runs']} verified runs, {report['comparison_groups']} comparisons",
             "Wall seconds include selection. Positive savings mean faster than zero budget.",
             "Common import preparation excluded: %.3f s" % report["preparation_s"]]
    for model, group in report["workloads"].items():
        costs = group["accounting"]
        forecast = group["forecast"]
        lines.extend(["", f"{model}   {forecast['steps']} steps   expected runs {group['expected_runs']}"
                      f"   prior collection {costs['prior_wall_s']:.3f} s",
                      " seed    single     joint      zero   default    robust   loss range"])
        for comparison in group["comparisons"]:
            row = comparison["runs"]
            times = "".join(f"{row[key]['wall_s']:10.3f}" for key in ("single", "joint", "zero", "optimistic", "robust"))
            lines.append(f"{comparison['seed']:5d}{times}   {comparison['validation_difference']:.3g}")
        for arm in ("optimistic", "robust"):
            first = forecast["plans"][arm]
            decision = "probe" if first["probe"] else "skip"
            sources = ", ".join(item["runs"][arm]["source"] for item in group["comparisons"])
            saved = costs["against_zero"][arm]["total_saving_seconds"]
            extra = costs["including_prior_vs_zero"][arm]["total_saving_seconds"]
            lines.append(f"{arm}   first forecast {decision}   sources {sources}"
                         f"   saved {saved:+.3f} s   including prior {extra:+.3f} s")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("robust-probe-m5.json"))
    parser.add_argument("--summary", action="store_true", help="Print a compact comparison after full verification")
    args = parser.parse_args(argv)
    try:
        result = replay(_load(args.input))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(_summary(result) if args.summary else json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
