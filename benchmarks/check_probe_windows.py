"""Offline audit of TinyDecoder candidate pruning, step windows and matched cache reuse."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_launch_cost import _startup
from benchmarks.check_probe_budget import _automatic, _cases, _selection, _summarize
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _same(actual, expected, label):
    _require(_digest(actual) == _digest(expected), f"Unexpected {label}")


def _summary(times, sizes, challenged):
    """The first six observations and later ones are kept separate for both lengths."""
    return dict(first_s=times[0], next_five_s=median(times[1:6]),
                later_s=median(times[6:]) if len(times) > 6 else None,
                mean_cpu_batch=mean(sizes), cpu_batch_changes=sum(a != b for a, b in zip(sizes, sizes[1:])),
                challenger_steps=len(challenged), warm_mean_s=mean(times[1:]))


def _formal(row, name, steps):
    formal = row["formal"]
    sizes, times, challengers = (formal[k] for k in ("cpu_samples", "trainer_seconds", "challenger_steps"))
    schedule = "native" if name in ("single", "cpu", "torch") else "fixed" if name == "static" else "dynamic"
    _require(type(formal) is dict and set(formal) == {"cpu_samples", "trainer_seconds", "challenger_steps", "schedule"}
             and formal["schedule"] == schedule, "Invalid training schedule")
    _require(type(sizes) is list and len(sizes) == steps
             and all(type(n) is int and 0 <= n <= 64 for n in sizes), "Invalid CPU sample count")
    cpu = sum(n for n, d in zip(row["samples_by_worker"], row["devices"], strict=True) if d == "cpu")
    _require(sum(sizes) == cpu and (name != "static" or set(sizes) == {32}), "Inconsistent allocations")
    _require(type(challengers) is list and all(type(n) is int and 1 <= n <= steps for n in challengers)
             and challengers == sorted(set(challengers)), "Invalid routing evidence")
    _require(type(times) is list and len(times) == (0 if schedule == "native" else steps), "Missing formal steps")
    if schedule != "dynamic" or len(row["devices"]) == 1:
        _require(not challengers, "Unexpected trainer events")
    if not times:
        return {}
    for t in times:
        _number(t, "training step", positive=True)
    _require(sum(times) <= row["training_s"] + 1.e-8, "Training steps exceed training time")
    if "stored" in row and row.get("source") == "profiles":
        # Replaying past timings must not manufacture independent evidence.
        _require(row["stored"]["first_batch"] is None, "Profile reuse created first-batch evidence")
    elif "stored" in row:
        first = row["stored"]["first_batch"]["allocations"]
        counts = [sizes[0] if d == "cpu" else 64 - sizes[0] for d in row["devices"]]
        _same(first, counts, "first allocation")
    return _summary(times, sizes, challengers)


def _trial(record, trace, roster, repeats, width):
    ranks, seconds = record["ranks"], record["step_seconds"]
    devices = [roster[i]["device"] for i in ranks]
    events = trace["steps"]
    _same({k: v for k, v in trace.items() if k != "steps"},
          dict(ranks=ranks, devices=devices, repeats=repeats, probe_window_steps=width), "probe trial identity")
    _require(type(events) is list and len(events) == repeats + 1, "Incomplete probe trace")
    times, sizes, challengers = [], [], []
    for i, event in enumerate(events):
        _require(type(event) is dict and set(event) == {"index", "allocations", "rank0_trainer_step_seconds",
                                                        "route_challengers"}
                 and type(event["index"]) is int and event["index"] == i and type(event["route_challengers"]) is bool,
                 "Invalid probe step")
        allocations = event["allocations"]
        _require(type(allocations) is list and len(allocations) == len(devices)
                 and all(type(n) is int and n >= 0 for n in allocations) and sum(allocations) == 64,
                 "Invalid probe allocation")
        t = event["rank0_trainer_step_seconds"]
        _number(t, "trial step", positive=True)
        times.append(t)
        sizes.append(allocations[devices.index("cpu")] if "cpu" in devices else 0)
        if event["route_challengers"]:
            _require(len(devices) > 1, "Single-device probes do not report routing feedback")
            challengers.append(i + 1)
    # One rank-zero step may exceed the mean for its window. Bound the sum
    # against the corresponding slowest-worker total, never the individual mean.
    for start in [0, *range(1, len(times), width)]:
        end = start + (width if start else 1)
        _require(sum(times[start:end]) <= sum(seconds[start:end]) + 1.e-8,
                 "Coordinator time exceeds probe window")
    _require(sum(times) <= record["modeled_seconds"] + 1.e-8, "Coordinator time exceeds candidate runtime")
    return dict(**_summary(times, sizes, challengers), window_count=repeats // width,
                trial_wall_s=record["wall_seconds"], warm_outer_mean_s=mean(seconds[1:]),
                mean_timing_difference_s=mean(seconds[1:]) - mean(times[1:]))


def _forecasts(decision, runs):
    result = {}
    for row in decision["candidates"]:
        control = {(0,): "zero", (1,): "cpu", (0, 1): "joint"}[tuple(row["ranks"])]
        predicted = row["projected_seconds"] - row["setup_seconds"] - row["root_cost_seconds"]
        observed = runs[control]["phases_s"]["training"]
        result[control] = dict(predicted_training_s=predicted, error_percent=100 * (predicted / observed - 1),
                               median_step_s=row["median_step_seconds"], uncertainty_s=row["uncertainty_seconds"])
    return result


def _smoothed(policy, decision):
    """Reprice aligned triples of per-step maxima without claiming a measured speedup."""
    from benchmarks.run_cpu_switch import _profiles
    from forest_p._device_selection import _score

    raw = _profiles(decision)
    for trial in raw:
        times = trial["step_seconds"]
        trial["step_seconds"] = [times[0]]
        for i in range(1, len(times), 3):
            trial["step_seconds"].extend([mean(times[i:i + 3])] * 3)
    after = _score(policy, raw)
    return dict(selected_ranks=after["selected_ranks"], joint_median_s=after["candidates"][-1]["median_step_seconds"],
                projected_saving_s=after["projected_saving_seconds"])


def _budget_replay(data):
    """Would the existing history gate have admitted a fresh holdout calibration?

    The two earlier jobs used isolated directories. Replay assumes both records
    are available and current and no raw cache is present. No holdout timings
    enter this estimate. It does not represent an additional training run.
    """
    from benchmarks.run_cpu_switch import _profiles
    from benchmarks.run_probe_windows import BUDGET, SETTINGS
    from forest_p import _selection_history as history
    from forest_p._device_selection import AutoDevices, _apply_cost_history, _guard_start, _probe_plan

    predictions = {}
    for name, (primary, repeats, width) in SETTINGS.items():
        rows = []
        for case in data["cases"][:2]:
            row = case["runs"][name]
            record = row["stored"]
            trial = dict(seconds=row["selection_s"], candidates=_profiles(row["device_selection"]))
            rows.append((history._ranks(record["ranks"]), record["source"], record["elapsed_s"],
                         record["predicted_s"], None, case["steps"], json.dumps(trial)))
        groups = [(0,), (0, 1)] if primary else [(0,), (1,), (0, 1)]
        lookup = {history._ranks(g): list(g) for g in groups}
        costs = history._calibration_samples(rows, lookup, repeats, None, None, probe_window_steps=width)
        profiles = history._independent_profiles(costs)
        policy = AutoDevices(lambda: None, data["cases"][2]["steps"], "tiny", repeats=repeats, root_node=0,
                             accelerator_primary=primary, probe_window_steps=width, inline_single=True,
                             history_dir="H", guard_probe_budget=True, probe_budget_seconds=BUDGET)
        plan = _probe_plan(policy, len(groups))
        _apply_cost_history(policy, None, None, groups, (0,), plan, snapshot=profiles)
        _guard_start(plan, [(n, item["seconds"]) for n, item in costs])
        predictions[name] = dict(eligible_profiles=len(profiles), admit=plan["skip_reason"] is None,
                                 reason=plan["skip_reason"], probe_cost_s=plan["probe_cost_seconds"],
                                 optimistic_saving_s=plan["saving_per_run_seconds"])
    return predictions


def _replay(data):
    from benchmarks.run_probe_windows import BUDGET, CASES, FIXED, PROTOCOL, SETTINGS, TOLERANCE
    from forest_p._device_selection import AutoDevices

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Invalid accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "preparation")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "study protocol")
    prep = data["preparation"]
    receipt = prep["receipt"]
    _require(set(prep) == {"wall_s", "receipt"} and set(receipt) == {"files", "bytes", "seconds"}
             and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("files", "bytes")), "Missing import preparation")
    _number(prep["wall_s"], "preparation wall", positive=True)
    _number(receipt["seconds"], "preparation", positive=True)
    _require(prep["wall_s"] >= receipt["seconds"], "Preparation exceeds command time")
    identities = {name: set() for name in SETTINGS}
    short, long, histories = [], [], set()

    def select(row, name, steps, device, keys):
        # _cases checks a shared workload identity. The baseline and zero
        # runs share that identity, while each new policy has a distinct key.
        details = dict(startup_s=_startup(row), formal=_formal(row, name, steps))
        if name in FIXED:
            label = {"torch": "torch-" + device, "static": "joint"}.get(name, name)
            _selection(row, label, steps, device, keys)
            _require(not any(k in row for k in ("trial_traces", "snapshot", "baseline")), "Unexpected fixed trial")
            return details
        cached = name.startswith("cache_")
        profile = name.removeprefix("cache_") if name != "zero" else "baseline"
        primary, repeats, width = SETTINGS[profile]
        forced = steps == 64 and name != "zero"
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=repeats, root_node=0, inline_single=True,
                             accelerator_primary=primary, probe_window_steps=width, cache_dir="C", history_dir="H",
                             max_probe_fraction=None if forced else .25, guard_probe_budget=True,
                             probe_budget_seconds=0. if cached or name == "zero" else BUDGET)
        decision = row["device_selection"]
        _require(row["forest_p_operators_enabled_in_training"] is True, "Changed training operators")
        prior = None
        if cached:
            prior = data["cases"][len(long)]["runs"][profile]
            _same(row["snapshot"], {k: prior["baseline"][k] for k in ("history_sha256", "cache_sha256")},
                  "calibration snapshot")
        else:
            _require("snapshot" not in row, "Unexpected copied evidence")
        details.update(_automatic(row, name, policy, device, identities[profile], previous=int(cached), reused=prior))
        if profile == "baseline":
            keys.add(decision["history_key"])
        expected = "cache" if cached else "budget" if name == "zero" else "measured"
        _require(row["source"] == expected, "Missing planned measurement")
        if forced:
            digest = row["baseline"]["history_sha256"]
            _hash(digest, "calibration history")
            _same(row["baseline"], dict(**row["cache"], history_sha256=digest), "baseline snapshot")
            histories.add(digest)
        else:
            _require("baseline" not in row, "Unexpected baseline")
        traces = row["trial_traces"]
        timing = decision["plan"].get("probe_timing", [])
        _require(type(traces) is list and len(traces) == len(timing), "Unmatched probe traces")
        labels = {(0,): "zero", (1,): "cpu", (0, 1): "joint"}
        details["trials"] = {labels[tuple(record["ranks"])]: _trial(record, trace, decision["roster"], repeats, width)
                             for trace, record in zip(traces, timing, strict=True)}
        if name == "extended":
            details["smoothed_replay"] = _smoothed(policy, decision)
        return details

    for seed, steps, order, runs, gap in _cases(data, CASES, select):
        original = data["cases"][len(short) + len(long)]["runs"]
        best = min(FIXED, key=lambda k: runs[k]["wall_s"])
        for name, row in runs.items():
            row["gap_percent"] = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1)
            if name not in FIXED and name != "zero":
                decision = original[name]["device_selection"]
                row["forecasts"] = _forecasts(decision, runs)
                # Rank zero is the observed zero-budget fallback. The policy's
                # own baseline could be the CPU, so use the accelerator
                # projection directly when comparing with the zero-budget run.
                estimates = {tuple(c["ranks"]): c["projected_seconds"] for c in decision["candidates"]}
                predicted = estimates[(0,)] - estimates[tuple(decision["selected_ranks"])]
                fee = row["selection_s"] - runs["zero"]["selection_s"]
                row["against_zero"] = dict(projected_before_selection_s=predicted, extra_selection_s=fee,
                                           projected_after_selection_s=predicted - fee,
                                           saved_s=runs["zero"]["wall_s"] - row["wall_s"])
        comparisons = {}
        for a, b in (("baseline", "primary"), ("primary", "extended"), ("extended", "window"),
                     ("static", "joint"), ("zero", "baseline"), ("zero", "primary"), ("zero", "window")):
            lhs, rhs = runs[a], runs[b]
            comparisons[a + "_to_" + b] = dict(saved_s=lhs["wall_s"] - rhs["wall_s"],
                                                selection_saved_s=lhs["selection_s"] - rhs["selection_s"],
                                                training_saved_s=lhs["phases_s"]["training"] - rhs["phases_s"]["training"])
        case = dict(seed=seed, steps=steps, runs=runs, validation_difference=gap, best_fixed=best,
                    differences=comparisons)
        if steps == 64:
            short.append(case)
        else:
            prior = short[len(long)]
            case["prior_seed"] = prior["seed"]
            payback = case["payback"] = {}
            for name in order:
                if name.startswith("cache_"):
                    cold = prior["runs"][name.removeprefix("cache_")]
                    saved = runs["zero"]["wall_s"] - runs[name]["wall_s"]
                    payback[name] = dict(reuse_saved_s=saved, after_extra_job_s=saved - cold["wall_s"],
                                         paired_saved_s=saved + prior["runs"]["zero"]["wall_s"] - cold["wall_s"])
            long.append(case)
    _require(len(histories) == 2 * len(SETTINGS), "Repeated calibration snapshots")
    _require(all(len(keys) == 1 for keys in identities.values())
             and len(set.union(*identities.values())) == len(SETTINGS), "Mixed policy or environment")
    return dict(complete=True, accelerator=accelerator, preparation=prep, short=short, long=long,
                prior_budget_replay=_budget_replay(data),
                short_summary=_summarize(short), long_summary=_summarize(long),
                training_runs=sum(len(order) for _, _, order in CASES), max_validation_difference=max(
                    case["validation_difference"] for case in short + long))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed probe window report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("probe-windows-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
