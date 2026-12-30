"""Measure local budget decisions, including imports and independent fixed baselines.

Run --output on a CPU + MPS Mac with forest-p[hf]. --check needs only Python.
Only 'recent' keeps history, in a separate directory for each workload and length.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.compare_trial_order import DEVICES, _score
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "local-budget-v1"
BASE = ("cpu", "mps", "zero", "full", "worker", "clock", "recent")
TIGHT = ("guard", "reserved")
TARGET = {("copy", 192): 2., ("copy", 512): 3., ("gpt2", 192): 8.5}


def _blocks():
    for i in range(6):
        arms = BASE + TIGHT
        yield "copy", (192, 512)[i % 2], 56021+i, arms[::-1] if (i+i//2) % 2 else arms
    for i in range(4):
        yield "gpt2", 192, 56031+i, BASE[::-1] if i % 2 else BASE


def _settings(model, steps, arm):
    order = "cpu_first" if model == "copy" else "registered"
    cap = 0. if arm == "zero" else .10 if arm in TIGHT else 30.
    goal = TARGET[model, steps] if arm in ("worker", "clock", "recent", "reserved") else None
    return order, cap, goal


def _run(env, work, model, steps, seed, arm, index):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--model", model, "--steps", str(steps),
               "--seed", str(seed), "--timing-window-steps", "512"]
    direct = arm in DEVICES
    folder = work / (f"{model}-{steps}-recent" if arm == "recent" else f"{seed}-{arm}")
    _require(folder.exists() == (arm == "recent" and index > 0), "Unexpected starting history")
    if direct:
        command.extend(("--device", arm))
    else:
        order, cap, goal = _settings(model, steps, arm)
        command.extend(("--cluster", "--local-single-trials", "--local-trial-order", order,
                        "--probe-budget-seconds", str(cap), "--history-dir", str(folder)))
        if goal:
            command.extend(("--selection-target-seconds", str(goal)))
            if arm != "worker":
                command.append("--target-include-startup")
        if arm in TIGHT or arm == "recent":
            command.append("--guard-probe-budget")
        if arm == "recent":
            command.append("--local-budget-history")
        if arm == "reserved":
            command.extend(("--local-probe-reserve", "mps=0.20"))
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter() - start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    count = index + 1 if arm == "recent" else 1
    saved = None if direct else _stored(folder, count, m["startup"]["history_key"])
    print(model, steps, seed, arm, m["devices"][0], m["selection"], round(wall, 3), file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved,
                phases_s=_phases(wall, m), prior=index if arm == "recent" else 0)


def _mad(values):
    mid = median(values)
    return median(abs(v-mid) for v in values)


def _ceiling(values):
    return max(values[-1], median(values)+_mad(values)) if values else 0.


def _usable(earlier):
    """Replay the device-specific drift barrier, including a third miss in a row."""
    rows, directions, stale = [], {}, False
    for row in earlier:
        if row["metrics"]["selection"] == "measured":
            saved = row["stored"]
            rank, = saved["ranks"]
            elapsed, prediction = saved["elapsed_s"], saved["predicted_s"]
            direction = 1 if elapsed >= 1.5*prediction else -1 if elapsed <= .5*prediction else 0
            stale = bool(direction) and directions.get(rank) == direction
            directions[rank] = direction
            if stale:
                rows.clear()
        if not stale:
            rows.append(row)
    return rows


def _prior(earlier, order):
    """Reconstruct the local estimates from raw measurements, never from a previous summary."""
    estimates = []
    for rank in order:
        prices, durations = [], []
        for row in _usable(earlier):
            m = row["metrics"]
            if m["selection"] == "measured":
                t = next(t for t in m["probe_timing"] if t["ranks"] == [rank])
                prices.append(max(1e-9, t["modeled_seconds"] - sum(t["step_seconds"])) + sum(t["step_seconds"]))
            if m["selection"] in ("measured", "target") and m["devices"] == [DEVICES[rank]]:
                durations.append(row["stored"]["elapsed_s"])
        probe = _ceiling(prices)
        estimates.append(dict(ranks=[rank], device=DEVICES[rank], probe_samples=len(prices), probe_seconds=probe,
                              reserve_seconds=probe, worker_samples=len(durations),
                              worker_floor_seconds=_ceiling(durations) if len(durations) >= 2 else 0.))
    return estimates


def _would_pay(earlier):
    """The ordinary payback gate can skip a full comparison before considering the target."""
    costs, gains, noise = [], [], []
    for row in _usable(earlier):
        if row["metrics"]["selection"] != "measured":
            continue
        d = row["metrics"]["selection_explanation"]
        left, right = d["candidates"]
        costs.append(d["selection_seconds"])
        gains.append(left["projected_seconds"] - right["projected_seconds"])
        noise.append(left["uncertainty_seconds"] + right["uncertainty_seconds"])
    if len(costs) < 2:
        return True
    cost = max(min(costs), median(costs)-_mad(costs))
    saving = max(0., median(gains)+_mad(gains)+median(noise)/math.sqrt(len(costs)))
    return saving > math.nextafter(cost, math.inf)


def _guard(m, arm, earlier, order, cap, trials):
    if arm not in (*TIGHT, "recent") or arm == "recent" and not _would_pay(earlier):
        _require("budget_guard" not in m and "local_budget" not in m, "Unexpected per-device forecast")
        return 0.
    guard = m["budget_guard"]
    per_device = arm != "guard"
    expected = _prior(earlier, order)
    if arm == "reserved":
        expected[1]["reserve_seconds"] = .20
    if per_device:
        _require(m["local_budget"] == dict(history=arm == "recent", scope="next", candidates=expected),
                 "Forecast inconsistent with prior worker and trial times")
    else:
        _require("local_budget" not in m, "Unexpected reserve")
    checks = guard["checks"]
    _require(guard["method"] == ("local_candidates" if per_device else "fastest_completed")
             and len(checks) == (1 if m["selection"] == "target" else min(len(trials)+1, 2)),
             "Missing admission check")
    for i, check in enumerate(checks):
        elapsed = check["elapsed_seconds"]
        lower = trials[0]["elapsed_before_seconds"] + trials[0]["wall_seconds"] if i else 0.
        _require(lower <= elapsed <= m["selection_explanation"]["selection_seconds"],
                 "Budget guard timestamp outside selection")
        predicted = expected[i]["reserve_seconds"] or (trials[0]["wall_seconds"] if i else None)
        verdict = "run"
        if elapsed >= cap:
            verdict = "exhausted"
        elif predicted and elapsed + predicted > math.nextafter(cap, math.inf):
            verdict = "estimated_over_budget"
        _require(check["estimated_seconds"] == predicted and check["remaining_candidates"] == 2-i
                 and check["decision"] == verdict and (i < len(trials)) == (verdict == "run")
                 and (i >= len(trials) or elapsed == trials[i]["elapsed_before_seconds"]),
                 "Incorrect local probe admission")
    return expected[0]["worker_floor_seconds"]



def _check_target(m, arm, goal, cap, trials, scores, floor):
    d, trace = m["selection_explanation"], m["startup"]
    if not goal:
        _require("target" not in d and "selection_target" not in m and m["selection"] != "target",
                 "Unexpected early acceptance")
        return
    evidence = d["target"]
    clocked = arm != "worker"
    startup = evidence.get("startup_seconds", 0.)
    charge = d["selection_seconds"]
    if clocked:
        _require(trace["launch_start"] - trace["script_start"] <= startup <=
                 trace["worker_start"] - trace["script_start"] - charge + 1e-8, "Invalid startup charge")
    expected = dict(limit_seconds=goal, checks=[])
    if clocked:
        expected["startup_seconds"] = startup
    accepted = False
    if trials:
        first, trial = scores[0], trials[0]
        check, = evidence["checks"]
        t = check["elapsed_seconds"]
        _require(trial["elapsed_before_seconds"] + trial["wall_seconds"] <= t <= charge,
                 "Target timestamp outside selection")
        if len(trials) > 1:
            _require(t <= trials[1]["elapsed_before_seconds"], "Target evaluated after next trial")
        admission = m.get("budget_guard", {}).get("checks", [])
        if len(admission) > 1:
            _require(t <= admission[1]["elapsed_seconds"], "Target evaluated after next admission")
        cost, noise = first["projected_seconds"], first["uncertainty_seconds"]
        estimate = max(startup+t+cost+noise, startup+t+floor)
        accepted = estimate <= goal and t < cap
        decision = "over_budget" if t >= cap else "accept" if accepted else "continue"
        expected_check = dict(ranks=first["ranks"], elapsed_seconds=t, projected_seconds=cost,
                              uncertainty_seconds=noise, estimated_seconds=estimate, decision=decision)
        if arm == "recent":
            expected_check["worker_floor_seconds"] = floor
        expected["checks"].append(expected_check)
    _require(m["selection_target"] == expected and (m["selection"] == "target") == accepted,
             "Incorrect early acceptance or projection")
    expected["accepted"] = accepted
    if accepted:
        actual = startup + charge + d["actual"]["elapsed_seconds"]
        expected.update(actual_seconds=actual, root_cost_seconds=0., within_target=actual <= goal)
        _require(len(trials) == 1 and d["reason"] == "selection_target_met", "Partial comparison mislabeled")
    _require(evidence == expected, "Incorrect target accounting")


def _check_records(m, stored, batch):
    plan, d = m["trial_plan"], m["selection_explanation"]
    source, trace, actual = m["selection"], m["startup"], d["actual"]
    parts = [d["execution"][key+"_seconds"] for key in ("dispatch", "callback", "return")]
    clock = d.get("target", {})
    start = (trace["script_start"] + clock["startup_seconds"]
             if "startup_seconds" in clock else trace["launch_start"])
    _require(all(type(x) in (int, float) and 0 <= x < 1e6 for x in parts)
             and math.isclose(sum(parts), actual["elapsed_seconds"], abs_tol=1e-7)
             and parts[1] >= trace["worker_end"] - trace["worker_start"]
             and start + d["selection_seconds"] + parts[0] <= trace["worker_start"] + 1e-8
             and trace["worker_end"] + parts[2] <= trace["launcher_end"] + 1e-8
             and actual["other_seconds"] == actual["elapsed_seconds"] - actual["training_seconds"],
             "Inconsistent callback or worker times")
    for key in ("probe_steps", "local_single_trials", "candidate_count", "pruned_candidates", "completed_candidates"):
        _require(type(plan[key]) is type(m[key]) and plan[key] == m[key], "Inconsistent trial counts")
    _require(m["history_write"] == dict(status="recorded", reason="committed", full_calibration=source=="measured")
             and m.get("selection_reason", d["reason"]) == d["reason"]
             and m.get("skip_reason") == (d["reason"] if source == "budget" else None),
             "Inconsistent history or selection reason")
    if source == "measured":
        _require(d["reason"] == "best_single_or_insufficient_gain", "Unexpected single device reason")
    first = stored["first_batch"]
    if source == "target":
        _require(first is None, "An early target cannot contribute partition feedback")
    else:
        _require(isinstance(first, dict) and set(first) == {"allocations", "times_s"}
                 and first["allocations"] == [batch] and len(first["times_s"]) == 1
                 and 0 <= first["times_s"][0] <= actual["elapsed_seconds"], "Invalid first-batch evidence")


def _check_explanation(d, earlier):
    history = [row["metrics"]["selection_explanation"] for row in _usable(earlier)
               if row["metrics"]["selection"] == "measured"]
    prior = []
    if history:
        for i in range(2):
            estimates = [x["candidates"][i] for x in history]
            item = {key: median(row[key] for row in estimates) for key in estimates[0] if key != "ranks"}
            prior.append(dict(item, ranks=[i]))
    _require(d["prior_count"] == len(history) and d["prior_candidates"] == prior
             and d["prior_winners"] == [x["selected_ranks"] for x in history], "Incorrect calibration provenance")
    if d["source"] != "measured":
        _require(d["error"] is None and d["vs_fallback"] is None and d["comparison_status"] == "no_forecast",
                 "No complete comparison for this forecast")
        return
    actual = d["actual"]
    winner = d["candidates"][d["selected_ranks"][0]]
    projected = winner["projected_seconds"]
    error = dict(elapsed_seconds=actual["elapsed_seconds"] - projected,
                 training_seconds=actual["training_seconds"] - winner["training_seconds"],
                 other_seconds=actual["other_seconds"] - winner["setup_seconds"],
                 aggregation_seconds=winner["training_seconds"] + winner["setup_seconds"] - projected)
    comparison = d["vs_fallback"]
    saving = d["candidates"][0]["projected_seconds"] - projected
    charge = d["selection_seconds"]
    runs = comparison["minimum_runs"]
    bound = math.nextafter(charge, math.inf)
    _require(d["comparison_status"] == "components" and d["error"] == error
             and comparison["projected_saving_seconds"] == saving
             and comparison["after_selection_seconds"] == saving - charge
             and ((runs is None and saving*(2**31-1) <= bound)
                  or (type(runs) is int and 1 <= runs <= 2**31-1 and saving*(runs-1) <= bound < saving*runs)),
             "Incorrect predicted saving or actual error")


def _check_selection(row, model, steps, earlier):
    m, arm, stored = row["metrics"], row["arm"], row["stored"]
    name, cap, goal = _settings(model, steps, arm)
    order = (1, 0) if name == "cpu_first" else (0, 1)
    d, plan = m["selection_explanation"], m["trial_plan"]
    trace, actual = m["startup"], d["actual"]
    source, charge = m["selection"], d["selection_seconds"]
    trials = m.get("probe_timing", [])
    _check_records(m, stored, 7 if model == "copy" else 16)
    for item in (d["selected_ranks"], d["fallback_ranks"], stored["ranks"],
                 *(s["ranks"] for s in trials), *(s["ranks"] for s in d["candidates"])):
        _require(len(item) == 1 and type(item[0]) is int, "Invalid device rank")
    _require(plan["candidate_count"] == 2 and plan["pruned_candidates"] == 1
             and plan["completed_candidates"] == len(trials) <= 2 and plan["probe_steps"] == 8
             and plan["budget_seconds"] == cap and plan["local_single_trials"] is True
             and plan["local_trial_order"] == name and _positive(charge)
             and plan["overrun_seconds"] == (max(0., charge-cap) if trials else 0.)
             and d["fallback_ranks"] == [0] and d["projected_steps"] == steps,
             "Trial count, budget or fallback changed")
    elapsed = 0.
    for i, trial in enumerate(trials):
        _require(trial["ranks"] == [order[i]] and elapsed <= trial["elapsed_before_seconds"] < cap
                 and sum(trial["step_seconds"]) <= trial["modeled_seconds"] <= trial["wall_seconds"],
                 "Unexpected trial order or step times outside the worker interval")
        elapsed = trial["elapsed_before_seconds"] + trial["wall_seconds"]
    _require(elapsed <= charge, "Trial timing exceeds total selection")
    scores = []
    for trial in trials:
        score = _score(trial, steps)
        cold, *warm = trial["step_seconds"]
        # Match the scorer's addition order even for clocks with a fine resolution.
        score["projected_seconds"] = score["setup_seconds"] + cold + (steps-1)*median(warm)
        scores.append(score)
    floor = _guard(m, arm, earlier, order, cap, trials)
    _check_target(m, arm, goal, cap, trials, scores, floor)
    digest = prediction = None
    if len(trials) == 2:
        canonical = sorted(scores, key=lambda s: s["ranks"])
        _require(source == "measured" and d["candidates"] == canonical, "Invalid full comparison")
        winner = min(canonical, key=lambda s: s["projected_seconds"])
        selected, prediction = winner["ranks"], winner["projected_seconds"]
        profiles = [dict(ranks=t["ranks"], step_seconds=t["step_seconds"], setup_seconds=s["setup_seconds"])
                    for t, s in zip(trials, scores, strict=True)]
        payload = dict(seconds=charge, candidates=sorted(profiles, key=lambda p: p["ranks"]))
        digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        _require(not d["candidates"] and source in ("budget", "target"), "Unexpected partial calibration")
        selected = [order[0]] if source == "target" else [0]
    _check_explanation(d, earlier)
    if arm == "zero":
        _require(not trials and source == "budget" and d["reason"] == "seconds_budget_exceeded",
                 "Zero budget did not retain the fallback")
    elif arm == "recent" and not _would_pay(earlier):
        _require(not trials and source == "budget" and d["reason"] == "estimated_cost_exceeds_savings",
                 "Historical savings incorrectly applied")
    elif arm not in TIGHT:
        _require(source in ("measured", "target"), "The 30-second control must finish or accept a target")
    elif source == "budget":
        last = m["budget_guard"]["checks"][-1]["decision"]
        expected = "seconds_budget_exhausted" if last == "exhausted" else "estimated_probe_over_budget"
        _require(last != "run" and d["reason"] == expected, "Unverified guard fallback")
    _require(trace["execution"] == d["execution"]["mode"] == "inline"
             and m["devices"] == [DEVICES[selected[0]]] and d["selected_ranks"] == stored["ranks"] == selected
             and source == d["source"] == stored["source"] and m["history_write"]["status"] == "recorded"
             and m["history_write"]["full_calibration"] is (source == "measured")
             and stored["calibration_sha256"] == digest and stored["predicted_s"] == prediction
             and stored["steps"] == actual["steps"] == steps
             and stored["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and actual["training_seconds"] == row["phases_s"]["training"]
             and charge + actual["elapsed_seconds"] <= trace["launcher_end"] - trace["launch_start"]
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"),
             "Selected ranks, worker time or SQLite evidence changed")



def _verify(row, model, steps, seed, arm, earlier):
    m = row["metrics"]
    window, = m["timing_windows"]
    batch = 7 if model == "copy" else 16
    _require(row["model"] == model and row["arm"] == arm and row["seed"] == m["startup"]["seed"] == seed
             and row["prior"] == len(earlier) and _positive(row["wall_s"])
             and row["phases_s"] == _phases(row["wall_s"], m) and _positive(window["training_seconds"])
             and _positive(m["validation"]) and _positive(m["loss"]) and window["first_step"] == 1
             and window["samples_by_rank"] == [batch*steps]
             and steps == m["steps"] == window["last_step"] == window["optimizer_steps"]
             and m["startup"]["threads"] == 4 and m["startup"]["worker_import_s"] == 0
             and m["resumed_from_step"] is None, "Workload, seed or timing changed")
    if model == "gpt2":
        _require(m["valid_tokens"] == 16*127*steps and m["trainable"] == 2435328
                 and _positive(m["initial_loss"]) and m["validation"] < m["initial_loss"], "GPT-2 work changed")
    else:
        _require("valid_tokens" not in m, "Unexpected token objective")
    if arm in DEVICES:
        fields = {"devices", "steps", "resumed_from_step", "loss", "validation", "timing_windows",
                  "startup", "selection"}
        if model == "gpt2":
            fields.update(("valid_tokens", "initial_loss", "trainable"))
        _require(set(m) == fields and "history_key" not in m["startup"], "Unexpected direct selection fields")
        _require(m["devices"] == [arm] and m["selection"] is None and m["startup"]["execution"] == "direct"
                 and row["stored"] is None, "Invalid direct baseline")
    else:
        _check_selection(row, model, steps, earlier)


def _totals(groups, arms):
    summary = {}
    best = [min(DEVICES, key=lambda k: g[k]["wall_s"]) for g in groups]
    for arm in arms:
        rows = [g[arm] for g in groups]
        gaps = [100 * (r["wall_s"] / g[b]["wall_s"] - 1) for r, g, b in zip(rows, groups, best, strict=True)]
        selected = [r["metrics"]["devices"][0] for r in rows]
        excess = [r["metrics"].get("trial_plan", {}).get("overrun_seconds", 0.) for r in rows]
        pairs = [(r, b) for r, b in zip(rows, best, strict=True) if r["metrics"]["selection"] == "target"]
        decisions = [r["metrics"]["selection_explanation"]["target"] for r, _ in pairs]
        errors = [d["actual_seconds"] - d["checks"][0]["estimated_seconds"] for d in decisions]
        summary[arm] = dict(
            jobs=len(rows), total_s=sum(r["wall_s"] for r in rows), median_gap_pct=median(gaps),
            worst_gap_pct=max(gaps), selection_s=sum(r["phases_s"]["selection"] for r in rows),
            training_s=sum(r["phases_s"]["training"] for r in rows), cpu=selected.count("cpu"),
            fastest_hits=sum(device == b for device, b in zip(selected, best, strict=True)),
            completed=sum(len(r["metrics"].get("probe_timing", [])) for r in rows),
            overruns=sum(t > 0 for t in excess), max_overrun_s=max(excess), targets=len(decisions),
            slower_accepts=sum(r["metrics"]["devices"] != [b] for r, b in pairs),
            within_target=sum(d["within_target"] for d in decisions),
            process_within_target=sum(r["wall_s"] <= d["limit_seconds"]
                                      for (r, _), d in zip(pairs, decisions, strict=True)),
            underestimates=sum(error > 0 for error in errors),
            median_abs_error_s=median(map(abs, errors)) if errors else None)
    return summary


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing dependency version or import preparation")
    earlier = {key: [] for key in TARGET}
    seen = {"copy": set(), "gpt2": set()}
    groups = {"copy_192": [], "copy_512": [], "copy": [], "gpt2": []}
    for case, (model, steps, seed, order) in zip(data["cases"], _blocks(), strict=True):
        group = case["runs"]
        _require(case["model"] == model and case["steps"] == steps and case["seed"] == seed
                 and tuple(case["order"]) == order and set(group) == set(order), "Missing or reordered runs")
        for arm, row in group.items():
            _verify(row, model, steps, seed, arm, earlier[model, steps] if arm == "recent" else [])
            if arm not in DEVICES:
                seen[model].add(_key(row))
        _require(_gap(group.values()) == case["validation_gap"] <= TOLERANCE, "Validation quality changed")
        if model == "gpt2":
            initial = [r["metrics"]["initial_loss"] for r in group.values()]
            _require(max(initial) - min(initial) <= TOLERANCE, "GPT-2 initialization changed")
        else:
            groups[f"copy_{steps}"].append(group)
        groups[model].append(group)
        earlier[model, steps].append(group["recent"])
    _require(all(len(keys) == 1 for keys in seen.values()) and seen["copy"] != seen["gpt2"],
             "Workload identity or history scope changed")
    return {k: _totals(g, BASE if k == "gpt2" else BASE + TIGHT) for k, g in groups.items()}


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed budget accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    earlier = {key: [] for key in TARGET}
    for model, steps, seed, order in _blocks():
        group = {}
        past = earlier[model, steps]
        for arm in order:
            row = _run(env, work, model, steps, seed, arm, len(past))
            _verify(row, model, steps, seed, arm, past if arm == "recent" else [])
            group[arm] = row
        past.append(group["recent"])
        gap = _gap(group.values())
        _require(gap <= TOLERANCE, "Unequal validation quality")
        data["cases"].append(dict(model=model, steps=steps, seed=seed, order=list(order),
                                  runs=group, validation_gap=gap))
    data.update(summary=_summary(data), passed=True)
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--output", type=Path)
    option.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        result = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as folder:
            result = measure(Path(folder))
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
