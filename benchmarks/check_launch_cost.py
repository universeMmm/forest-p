"""Reconstruct startup phases and net time saved on short and long TinyDecoder jobs."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_budget import _automatic, _cases, _feedback, _selection, _summarize
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _startup(row):
    from benchmarks.run_launch_cost import PHASES

    parts = row["startup_s"]
    _require(type(parts) is dict and set(parts) == {*PHASES, "selection"}, "Unexpected launch phase")
    for k, v in parts.items():
        _number(v, k)
    stages = row["phases_s"]
    totals = dict(before_training=sum(parts[k] for k in PHASES[:5]) + parts["selection"],
                  training=parts["training"], before_validation=parts["before_validation"],
                  validation=parts["validation"], before_publication=parts["before_publication"],
                  publication_and_exit=parts["publication"] + parts["exit"])
    _require(all(abs(stages[k] - v) <= 1.e-8 for k, v in totals.items())
             and abs(parts["selection"] - row["selection_s"]) <= 1.e-8
             and abs(sum(parts.values()) - row["wall_s"]) <= 1.e-8, "Inconsistent startup phases")
    return parts


def _pinned(row, policy, accelerator, keys):
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.check_profile_reuse import GROUPS, _same
    from forest_p._device_selection import _probe_plan

    key = row["device_selection"]["history_key"]
    _hash(key, "history key")
    keys.add(key)
    plan = _probe_plan(policy, len(GROUPS))
    plan.update(completed_candidates=0, pruned_candidates=0, candidate_count=len(GROUPS), overrun_seconds=0.)
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    ranks = list(policy.fixed_ranks or (0,))
    expected = dict(selected_ranks=ranks, baseline_rank=None, candidates=[], reason="explicit_group", steps=policy.steps,
                    roster=roster, source="manual", cache_written=False, plan=plan, action="direct",
                    calibration_seconds=row["selection_s"], history_key=key, history=_history([], {}))
    _same(row["device_selection"], expected, "manual decision")
    _same(row["devices"], [roster[i]["device"] for i in ranks], "pinned device")
    _require(row["source"] == "manual", "Manual choice was overridden")
    _feedback(row, expected, [], 0, None)
    return {}


def _preparation(data):
    from benchmarks.run_launch_cost import ENTRIES

    records = data["preparation"]
    _require(type(records) is list and len(records) == len(ENTRIES), "Missing preparation orders")
    costs = {}
    for method, row in zip(ENTRIES, records, strict=True):
        receipt = row["receipt"]
        _require(type(row) is dict and set(row) == {"method", "wall_s", "receipt"} and row["method"] == method
                 and type(receipt) is dict and set(receipt) == {"seconds", "bytes", "files"}
                 and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("bytes", "files")),
                 "Invalid preparation or launch order")
        _number(row["wall_s"], "command wall", positive=True)
        _number(receipt["seconds"], "internal preparation", positive=True)
        _require(receipt["seconds"] <= row["wall_s"], "Preparation exceeds command time")
        _require(all(receipt[k] == records[0]["receipt"][k] for k in ("files", "bytes")),
                 "Preparation commands produced different file counts or sizes")
        costs.setdefault(method, []).append(row["wall_s"])
    return {k: dict(wall_s=v, median_s=median(v), worst_s=max(v)) for k, v in costs.items()}


def _steps(data):
    """Compare forecasts to the same trainer path, keeping the launch overhead separate."""
    from benchmarks.check_profile_reuse import _same

    records = data["trainer_steps"]
    _require(type(records) is list and len(records) == len(data["cases"]), "Missing trainer steps")
    diagnostics = []
    for case, observation in zip(data["cases"], records, strict=True):
        runs, count = case["runs"], case["steps"]
        _require(set(observation) == {"seed", "zero", "joint"} and observation["seed"] == case["seed"],
                 "Mismatched trainer measurements")
        row = dict(seed=case["seed"])
        for name, ranks in (("zero", [0]), ("joint", [0, 1])):
            actual = runs[name]
            measured = observation[name]
            times, sizes = measured["seconds"], measured["cpu_samples"]
            _require(set(measured) == {"seconds", "cpu_samples"} and type(times) is list and type(sizes) is list
                     and len(times) == len(sizes) == count, "Invalid step samples")
            for t in times:
                _number(t, "step duration", positive=True)
            _require(sum(times) <= actual["training_s"] + 1.e-8, "Step durations exceed enclosing training")
            _require(all(type(n) is int and 0 <= n <= 64 for n in sizes), "Unexpected CPU allocation")
            if name == "zero":
                _require(sum(sizes) == 0 and actual["devices"] == [data["accelerator"]], "Unexpected fallback")
            else:
                _same(actual["samples_by_worker"], [count * 64 - sum(sizes), sum(sizes)], "per-worker samples")
            # Only the coordinator is timed in the formal loop. Trials synchronize
            # devices after every update and take the slowest worker. The difference
            # includes both the sampling interval and those timing conventions.
            forecasts = {}
            for arm in (("collect",) if count == 64 else ("fresh", "cache")):
                choice = runs[arm]["device_selection"]
                candidate, = [c for c in choice["candidates"] if c["ranks"] == ranks]
                projected = candidate["projected_seconds"] - candidate["setup_seconds"] - candidate["root_cost_seconds"]
                forecasts[arm] = dict(training_s=projected, error_percent=100 * (projected / actual["training_s"] - 1),
                                      median_step_s=candidate["median_step_seconds"])
            row[name] = dict(first_s=times[0], early_median_s=median(times[1:6]),
                             later_median_s=median(times[6:]), mean_cpu_batch=sum(sizes) / count,
                             cpu_batch_changes=sum(a != b for a, b in zip(sizes, sizes[1:])),
                             forecasts=forecasts)
        diagnostics.append(row)
    return diagnostics


def _against_zero(runs, method, choice):
    """Split the observed difference, without substituting a fixed run for an automatic one."""
    zero, trial = runs["zero"], runs[method]
    estimates = {tuple(c["ranks"]): c["projected_seconds"] for c in choice["candidates"]}
    predicted = estimates[(0,)] - estimates[tuple(choice["selected_ranks"])]
    net = zero["wall_s"] - trial["wall_s"]
    training = zero["startup_s"]["training"] - trial["startup_s"]["training"]
    selection = trial["selection_s"] - zero["selection_s"]
    return dict(predicted_before_selection_s=predicted, training_saved_s=training,
                other_phases_saved_s=net + selection - training, extra_selection_s=selection,
                net_saved_s=net)


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_launch_cost import BUDGET, CASES, PROTOCOL, TOLERANCE
    from forest_p._device_selection import AutoDevices

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Invalid accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "baselines", "preparation", "trainer_steps")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, prepared_index=1, complete=True), "study protocol")
    preparation = _preparation(data)
    actual_prep = data["preparation"][data["prepared_index"]]["wall_s"]
    _require(type(data["baselines"]) is list and len(data["baselines"]) == 2, "Expected both calibration snapshots")
    snapshots, short, long = [], [], []

    def select(row, method, steps, device, keys):
        detail = dict(startup_s=_startup(row))
        if method != "cache":
            _require("snapshot" not in row, "Unexpected history copy")
        if method in ("single", "joint", "cpu", "torch"):
            name = "torch-" + device if method == "torch" else method
            _selection(row, name, steps, device, keys)
            return detail
        _require(row["forest_p_operators_enabled_in_training"] is True, "Wrong training operators")
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                             cache_dir="C", history_dir="H", guard_probe_budget=True,
                             fixed_ranks=(0,) if method == "manual" else None,
                             max_probe_fraction=None if method == "collect" else .25,
                             probe_budget_seconds=BUDGET if method in ("fresh", "collect") else 0.)
        if method == "manual":
            _pinned(row, policy, device, keys)
            return detail
        original = None
        if method == "cache":
            original, base = snapshots[len(long)]
            _same(row["snapshot"], dict(history_sha256=base["history_sha256"], cache_sha256=base["cache_sha256"]),
                  "matching earlier calibration")
        detail.update(_automatic(row, method, policy, device, keys, previous=int(original is not None), reused=original))
        if method == "collect":
            base = data["baselines"][len(snapshots)]
            _hash(base["history_sha256"], "original history")
            _same(base, dict(history_sha256=base["history_sha256"], **row["cache"]), "original cache")
            snapshots.append((row, base))
        if method in ("fresh", "collect"):
            _require(row["source"] == "measured" and detail["cache_written"], "Missing cold comparison")
        return detail

    for seed, steps, order, runs, gap in _cases(data, CASES, select):
        choices = data["cases"][len(short) + len(long)]["runs"]
        fixed = [k for k in order if k in ("torch", "single", "cpu", "joint", "manual")]
        best = min(fixed, key=lambda k: runs[k]["wall_s"])
        best_single = min((k for k in fixed if k != "joint"), key=lambda k: runs[k]["wall_s"])
        for row in runs.values():
            row["gap_percent"] = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1)
        case = dict(seed=seed, steps=steps, best_fixed=best, best_single=best_single, runs=runs,
                    validation_difference=gap)
        arms = ("collect",) if steps == 64 else ("fresh", "cache")
        case["against_zero"] = {k: _against_zero(runs, k, choices[k]["device_selection"]) for k in arms}
        if steps == 64:
            short.append(case)
            continue
        prior = short[len(long)]
        collect = prior["runs"]["collect"]
        fresh, zero, reuse = (runs[k] for k in ("fresh", "zero", "cache"))
        # Observed differences only. No replacement of a trial's execution time
        # with a counterfactual fixed run, even for identical device choices.
        case["payback"] = dict(
            prior_seed=prior["seed"],
            fresh_vs_best_single_s=runs[best_single]["wall_s"] - fresh["wall_s"],
            fresh_vs_zero_s=zero["wall_s"] - fresh["wall_s"],
            fresh_vs_zero_after_exclusive_prep_s=zero["wall_s"] - fresh["wall_s"] - actual_prep,
            reuse_vs_zero_s=zero["wall_s"] - reuse["wall_s"],
            reuse_after_selection_s=zero["wall_s"] - reuse["wall_s"] - collect["selection_s"],
            reuse_after_extra_job_s=zero["wall_s"] - reuse["wall_s"] - collect["wall_s"],
            paired_vs_zero_s=prior["runs"]["zero"]["wall_s"] + zero["wall_s"] - collect["wall_s"] - reuse["wall_s"])
        long.append(case)
    _require(len({s[1]["history_sha256"] for s in snapshots}) == 2, "Duplicate histories")
    return dict(complete=True, accelerator=accelerator, preparation=preparation, preparation_charged_s=actual_prep,
                step_diagnostics=_steps(data) if "trainer_steps" in data else [],
                short=short, long=long, short_summary=_summarize(short), long_summary=_summarize(long),
                training_runs=sum(len(order) for _, _, order in CASES),
                max_validation_difference=max(c["validation_difference"] for c in short + long))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed launch cost report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("launch-cost-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
