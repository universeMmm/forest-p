"""Audit the startup study and replay alternative seconds limits on complete traces."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_budget import _automatic, _cases, _selection, _summarize
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _forecast(selection, budget, tolerance):
    """Apply the live guard to an already verified complete comparison.

    The observed total is used to label a stop only after making the decision.
    A rejected run has no measured final duration at the alternate budget.
    """
    from forest_p._device_selection import _admit_trial

    rows = selection["plan"]["probe_timing"]
    _require(selection["source"] == "measured" and len(rows) == selection["plan"]["candidate_count"],
             "Replay requires all candidate times")
    guard = dict(checks=[])
    plan = dict(budget_guard=guard, budget_seconds=budget, probe_timing=[],
                probe_forecast_tolerance_seconds=tolerance)
    for index, row in enumerate(rows):
        if not _admit_trial(plan, row["elapsed_before_seconds"], len(rows) - index):
            break
        plan["probe_timing"].append(row)
    count = len(plan["probe_timing"])
    complete = count == len(rows)
    duration = selection["calibration_seconds"]
    fits = duration <= budget
    return dict(allowed_candidates=count, all_admitted=complete, would_fit=fits,
                premature_stop=not complete and fits, overrun_s=max(0., duration - budget) if complete else None,
                elapsed_at_stop_s=None if complete else guard["checks"][-1]["elapsed_seconds"])


def _contrast(decision, budget, tolerance):
    rows = decision["plan"]["probe_timing"]
    # Nominal budget needed to fit the measured total and every intervening
    # forecast. The total includes time after the last trial, such as scoring.
    duration = decision["calibration_seconds"]
    forecasts = [row["elapsed_before_seconds"] + (len(rows) - i) * min(x["wall_seconds"] for x in rows[:i])
                 for i, row in enumerate(rows) if i]
    return dict(observed_s=duration, budget_s=budget, tolerance_s=tolerance,
                nominal_budget_s=max([duration, *forecasts]),
                guard=_forecast(decision, budget, 0.), tolerant=_forecast(decision, budget, tolerance))


def _replay(data, budget, tolerance):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_probe_boundary import (ALLOWANCE, AUTO, BUDGET, CASES, FULL_BUDGET,
                                               PREPARED, PROTOCOL, TOLERANCE)
    from forest_p._device_selection import AutoDevices

    budget = BUDGET if budget is None else budget
    tolerance = ALLOWANCE if tolerance is None else tolerance
    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unexpected accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "preparation", "controls", "commands")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, forecast_tolerance_seconds=ALLOWANCE,
               full_budget_seconds=FULL_BUDGET, complete=True), "protocol or incomplete study")
    prep = data["preparation"]
    _require(type(prep) is dict and set(prep) == {"files", "bytes", "seconds"}
             and all(type(prep[k]) is int and prep[k] > 0 for k in ("files", "bytes")), "Invalid preparation")
    _number(prep["seconds"], "preparation cost", positive=True)
    _number(budget, "replay budget", positive=True)
    _number(tolerance, "replay tolerance")
    _require(tolerance <= budget < 1e20, "Invalid replay tolerance or budget")
    groups = {False: set(), True: set()}

    def select(row, method, steps, device, keys):
        if method not in AUTO:
            return _selection(row, method, steps, device, keys)
        full = method in ("full", "prepared")
        seconds = FULL_BUDGET if full else 0. if method in ("zero", "prepared_zero") else BUDGET
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                             cache_dir="C", history_dir="H", max_probe_fraction=None if seconds else .25,
                             probe_budget_seconds=seconds, guard_probe_budget=True,
                             probe_forecast_tolerance_seconds=ALLOWANCE if method == "tolerant" else 0.)
        prepared = method in PREPARED
        details = _automatic(row, method, policy, device, groups[prepared])
        if not prepared:
            keys.update(groups[False])
        if full:
            _require(row["source"] == "measured", "Missing full trial for boundary analysis")
            details["replay"] = _contrast(row["device_selection"], budget, tolerance)
        return details

    comparisons = []
    for seed, steps, order, runs, gap in _cases(data, CASES, select):
        best = min((k for k in order if k not in AUTO), key=lambda k: runs[k]["wall_s"])
        for row in runs.values():
            row["gap_percent"] = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1)
        comparisons.append(dict(seed=seed, steps=steps, best_fixed=best, validation_difference=gap, runs=runs))
    _require(len(groups[True]) == len(groups[False]) == 1 and not groups[False] & groups[True],
             "Unexpected sharing or change of history keys")
    savings = {}
    for before, after in (("full", "prepared"), ("guard", "prepared_guard"), ("zero", "prepared_zero")):
        wall = [c["runs"][before]["wall_s"] - c["runs"][after]["wall_s"] for c in comparisons]
        selection = [c["runs"][before]["selection_s"] - c["runs"][after]["selection_s"] for c in comparisons]
        savings[before] = dict(wall_saved_s=wall, selection_saved_s=selection,
                               net_first_s=wall[0] - prep["seconds"], net_both_s=sum(wall) - prep["seconds"])
    result = dict(complete=True, accelerator=accelerator, preparation=prep, comparisons=comparisons,
                  summary=_summarize(comparisons), savings=savings, training_runs=sum(len(o) for _, _, o in CASES),
                  max_validation_difference=max(c["validation_difference"] for c in comparisons))
    if "controls" in data:
        from benchmarks.run_prepared_controls import CONTROLS

        controls = data["controls"]
        _same({k: v for k, v in controls.items() if k != "cases"},
              dict(protocol=PROTOCOL + "-controls", accelerator=accelerator, batch=64, precision="float32",
                   cpu_threads=4, tolerance=TOLERANCE, complete=True), "prepared controls")

        def prepared_choice(row, method, steps, device, keys):
            detail = select(row, method, steps, device, keys)
            if method in PREPARED:
                keys.update(groups[True])
            return detail

        matched = []
        for i, (seed, steps, _, runs, gap) in enumerate(_cases(controls, CONTROLS, prepared_choice)):
            for field in ("fixture", "source_sha256"):
                _same(controls["cases"][i][field], data["cases"][i][field], "same inputs and code across studies")
            original = comparisons[i]["runs"]
            losses = [r["loss"] for group in (original, runs) for r in group.values()]
            spread = max(losses) - min(losses)
            _require(spread <= TOLERANCE, "Quality differs across prepared controls")
            best = min(("single", "cpu", "joint"), key=lambda k: runs[k]["wall_s"])
            # Keep the fresh zero-budget trial distinct from the first pass.
            rows = dict(runs, repeated_zero=runs["prepared_zero"])
            rows.update({k: dict(original[k]) for k in PREPARED})
            for row in rows.values():
                row["gap_percent"] = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1)
            matched.append(dict(seed=seed, steps=steps, best_fixed=best, validation_difference=gap,
                                combined_validation_difference=spread, runs=rows))
        result.update(prepared_controls=matched, prepared_summary=_summarize(matched),
                      training_runs=result["training_runs"] + sum(len(o) for _, _, o in CONTROLS),
                      max_validation_difference=max(c["combined_validation_difference"] for c in matched))
    if "commands" in data:
        commands = data["commands"]
        _require("controls" in data and type(commands) is list and len(commands) == 4,
                 "Expected all training controls and both preparation orders")
        costs = {"module": [], "script": []}
        for name, record in zip(("module", "script", "script", "module"), commands, strict=True):
            receipt, wall = record["receipt"], record["wall_s"]
            _number(wall, "preparation command", positive=True)
            _number(receipt["seconds"], "preparation function", positive=True)
            _require(wall >= receipt["seconds"] and all(type(receipt[k]) is int and receipt[k] > 0
                                                      for k in ("bytes", "files")), "Invalid preparation accounting")
            _same(record, dict(method=name, wall_s=wall, receipt={k: receipt[k] for k in ("bytes", "files", "seconds")}),
                  "preparation order or receipt")
            costs[name].append(wall)
        result["command_costs"] = {}
        for name, samples in costs.items():
            seconds = median(samples)
            net = {k: dict(net_first_s=r["wall_saved_s"][0] - seconds,
                           net_both_s=sum(r["wall_saved_s"]) - seconds,
                           net_both_with_slower_command_s=sum(r["wall_saved_s"]) - max(samples))
                   for k, r in savings.items()}
            result["command_costs"][name] = dict(wall_s=samples, median_s=seconds, savings=net)
    return result


def replay(data, *, budget=None, tolerance=None):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data, budget, tolerance)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed boundary report ({exc})") from exc


def prior_boundaries():
    """Stress the exact-fit boundary on old, independently verified timings.

    This deliberately chooses the observed cost after the fact. It diagnoses
    guard error and cannot predict savings or the right budget for a new job.
    """
    from benchmarks import check_probe_history, check_step_cycle

    root = Path(__file__).parent
    history = _load(root / "probe-history-m5.json")
    cycle = _load(root / "step-cycle-m5.json")
    check_probe_history.replay(history)
    check_step_cycle.replay(cycle)
    traces = []
    with _offline_package(_PACKAGE):
        from benchmarks.run_probe_boundary import ALLOWANCE

        for i, study in enumerate([*history["rounds"], cycle]):
            for case in study["cases"]:
                for name, row in case["runs"].items():
                    if row["source"] != "measured":
                        continue
                    selection = row["device_selection"]
                    _require(not selection["plan"].get("probe_history"), "Unexpected historical admission")
                    replayed = _contrast(selection, selection["calibration_seconds"], ALLOWANCE)
                    traces.append(dict(study=("forward", "reverse", "cycle")[i], seed=case["seed"],
                                       method=name, **replayed))
    return dict(traces=traces, exact_fit_premature_stops={
        name: sum(r[name]["premature_stop"] for r in traces) for name in ("guard", "tolerant")
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("probe-boundary-m5.json"))
    parser.add_argument("--replay-budget", type=float, help="Seconds for replay only")
    parser.add_argument("--replay-tolerance", type=float, help="Forecast tolerance for replay only")
    parser.add_argument("--prior-boundaries", action="store_true",
                        help="Also test the exact-fit case on prior archives with a fixed one-second tolerance")
    args = parser.parse_args(argv)
    try:
        result = replay(_load(args.input), budget=args.replay_budget, tolerance=args.replay_tolerance)
        if args.prior_boundaries:
            result["prior"] = prior_boundaries()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
