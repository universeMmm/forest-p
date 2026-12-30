"""Compare early stops with complete CPU trials in separate CPU/MPS processes.

Use forest-p[hf] to measure. Replay decisions and accounting offline with -B -S.
"""
import argparse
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

from benchmarks.compare_challenge_budget import CAP, _admission
from benchmarks.compare_local_budget import _check_explanation, _check_target, _totals
from benchmarks.compare_local_fallback import MANUAL, _expected, _goal
from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.compare_trial_order import DEVICES
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "probe-cutoff-v1"
ARMS = ("cpu", "mps", "off", "elapsed", "bound")
STEPS = 129
GOALS = {"copy": _goal(STEPS), "gpt2": 4.5}


def _blocks():
    # Two independently seeded controls per device, only for alternating inputs.
    for j in range(2):
        for i, model in enumerate(("copy", "gpt2")):
            a, b = (4, 12) if not i else (32, 128)
            yield model, (a, b, a, b), 59300 + j*2+i, MANUAL if i == j else MANUAL[::-1]
    for j in range(6):
        for i, model in enumerate(("copy", "gpt2")):
            a, b = (4, 12) if not i else (32, 128)
            lengths = ((), (a, b, a, b), (b, b, b, a))[j % 3]
            arms = ARMS + (("reuse",) if j % 3 == 1 else ())
            start = (i+j % 3) % len(arms)
            order = arms[start:] + arms[:start]
            yield model, lengths, 59310+j*2+i, order if j < 3 else order[::-1]


def _run(env, work, model, lengths, seed, arm, prior):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--model", model,
               "--steps", str(STEPS), "--seed", str(seed), "--timing-window-steps", "512"]
    if lengths:
        command.extend(("--sequence-cycle", ",".join(map(str, lengths))))
    shared = arm in MANUAL or arm == "reuse"
    folder = work / (model if shared else f"{seed}-{arm}")
    _require(folder.exists() == (prior > 0), "Unexpected initial history")
    if arm in DEVICES:
        command.extend(("--device", arm))
    else:
        command.extend(("--cluster", "--local-single-trials", "--history-dir", str(folder),
                        "--probe-budget-seconds", str(0. if shared else CAP)))
        if lengths:
            command.extend(("--probe-repeats", "5"))
        if arm in MANUAL:
            command.extend(("--fixed-device", arm.removeprefix("fixed_")))
        elif arm == "reuse":
            command.extend(("--local-fallback", "auto"))
        else:
            command.extend(("--local-trial-order", "challenge", "--selection-target-seconds", str(GOALS[model]),
                            "--target-include-startup", "--guard-challenge-target", "--challenge-cutoff", arm))
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter()-start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    saved = None if arm in DEVICES else _stored(folder, prior+1, m["startup"]["history_key"])
    print(model, seed, arm, m["devices"][0], m.get("selection_reason", m["selection"]), round(wall, 3),
          file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved, prior=prior,
                phases_s=_phases(wall, m))


def _schedule(lengths):
    if not lengths:
        return None
    if lengths[0] == lengths[1]:
        indices, classes, rare = [0, 1, 2, 3, 7, 11], [0, 0, 0, 1, 1, 1], STEPS//4
    else:
        indices, classes, rare = list(range(6)), [0, 1]*3, STEPS//2
    return dict(covered=True, distinct=2, indices=indices, classes=classes, counts=[STEPS-rare, rare])


def _loop(values, schedule):
    """Independent fit for these three predeclared schedules, with one update per window."""
    if not schedule:
        first, *warm = values
        typical = median(warm)
        return first+(STEPS-1)*typical, (STEPS-1)*median(abs(t-typical) for t in warm)
    loop = spread = 0.
    for label, count in enumerate(schedule["counts"]):
        first, a, b = [t for t, k in zip(values, schedule["classes"], strict=True) if k == label]
        typical = (a+b)/2
        loop += first+(count-1)*typical
        spread += (count-3)*((abs(a-typical)+abs(b-typical))/2)
    return loop, spread


def _prefix(m, arm, attempts, schedule, goal):
    """Reconstruct each decision with raw per-update clocks, including an abandoned trial."""
    partial = "partial_probe" in m
    evidence = m["selection_explanation"]
    if arm == "off" or not attempts:
        _require("probe_cutoff" not in m and "probe_cutoff" not in evidence and not partial,
                 "Unexpected cutoff on disabled or unstarted probe")
    if not attempts:
        return None
    trial, = attempts
    values = trial["step_seconds"]
    size = 6 if schedule else 4
    _require(trial["ranks"] == [1] and trial["execution"] == "inline" and 0 < len(values) <= size
             and all(map(_positive, values)) and (len(values) < size) == partial
             and sum(values) <= trial["modeled_seconds"] <= trial["wall_seconds"],
             "Inconsistent probe timing or length")
    begin = trial["elapsed_before_seconds"]
    start = trial.get("trial_started_seconds", begin)
    end = start+trial["wall_seconds"]
    _require(0 <= begin < CAP and begin <= start and end <= evidence["selection_seconds"]+1e-8,
             "Probe outside selection")
    if arm == "off":
        _require("trial_started_seconds" not in trial, "Unexpected cutoff clock")
        return None
    cutoff = m["probe_cutoff"]
    checks = cutoff["checks"]
    _require("trial_started_seconds" in trial and evidence["probe_cutoff"] == cutoff and
             len(checks) == min(size-1, len(values)), "Incomplete cutoff evidence")
    previous = start
    startup = m["selection_target"]["startup_seconds"]
    stop = None
    for n, check in enumerate(checks, 1):
        t = check["elapsed_seconds"]
        _require(previous+values[n-1] <= t+1e-8 and t <= end+1e-8, "Invalid window clock")
        previous = t
        floor = 0. if arm == "elapsed" else _loop(values[:n]+[0.]*(size-n), schedule)[0]
        minimum = startup+t+floor
        decision = ("seconds_budget_exhausted" if t >= CAP else
                    "challenge_target_exhausted" if startup+t >= goal else
                    "challenge_projection_over_target" if minimum > goal and
                    not math.isclose(minimum, goal, rel_tol=1e-12) else "continue")
        _require(check == dict(completed_steps=n, elapsed_seconds=t, training_floor_seconds=floor,
                               estimated_min_seconds=minimum, decision=decision)
                 and (decision != "continue") == (partial and n == len(values)),
                 "Wrong bound or stop position")
        if decision != "continue":
            stop = decision
    _require((partial or previous+values[-1] <= end+1e-8) and
             cutoff == dict(mode=arm, checks=checks, window_seconds=values, reason=stop,
                            completed_steps=len(values), planned_steps=size,
                            worker_floor_seconds=0., root_cost_seconds=0.), "Incorrect cutoff receipt")
    return stop


def _challenge(m, arm, schedule, goal):
    d = m["selection_explanation"]
    trials = m["probe_timing"]
    attempts = trials + ([m["partial_probe"]] if "partial_probe" in m else [])
    _require(m["challenge_ranks"] == [1] and len(attempts) <= 1, "Unexpected challenger")
    skip = _admission(m, goal, True, 0., attempts)
    stopped = _prefix(m, arm, attempts, schedule, goal)
    scores = []
    for trial in trials:
        values = trial["step_seconds"]
        setup = max(1e-9, trial["modeled_seconds"]-sum(values))
        loop, spread = _loop(values, schedule)
        estimate = setup+loop if schedule else setup+values[0]+(STEPS-1)*median(values[1:])
        scores.append(dict(ranks=[1], projected_seconds=estimate, uncertainty_seconds=spread))
    target, explanation = dict(m["selection_target"]), dict(d["target"])
    for item in (target, explanation):
        item.pop("precheck", None)
    post = dict(m, selection_target=target, selection_explanation=dict(d, target=explanation))
    _check_target(post, arm, goal, CAP, trials, scores, 0.)
    if m["selection"] == "target":
        return "selection_target_met"
    if trials and target["checks"][0]["elapsed_seconds"] < CAP:
        return "challenge_target_missed"
    _require(attempts or skip or d["selection_seconds"] >= CAP, "Unexplained skip")
    return stopped or skip or "seconds_budget_exhausted"


def _selection(row, schedule, controls):
    m, saved, arm = row["metrics"], row["stored"], row["arm"]
    d, trace = m["selection_explanation"], m["startup"]
    manual = arm in MANUAL
    challenge = arm in ARMS
    cap = CAP if challenge else 0.
    prior = _expected("reuse", controls) if arm == "reuse" else None
    fallback = None if manual else prior["selected_ranks"] if prior else [0]
    _require(m.get("local_fallback") == prior and d["fallback_ranks"] == fallback
             and m.get("step_cycle") == schedule, "Unexpected history, schedule or fallback")
    if challenge:
        reason = _challenge(m, arm, schedule, GOALS[row["model"]])
        selected = [1] if reason == "selection_target_met" else [0]
    else:
        _require(all(k not in m for k in ("probe_timing", "challenge_ranks", "probe_cutoff", "partial_probe"))
                 and "probe_cutoff" not in d, "Unexpected probe")
        _check_target(m, arm, None, cap, [], [], 0.)
        reason = "explicit_group" if manual else "seconds_budget_exceeded"
        selected = [DEVICES.index(arm.removeprefix("fixed_"))] if manual else fallback
    _check_explanation(d, [])
    source = "manual" if manual else "target" if reason == "selection_target_met" else "budget"
    charge = d["selection_seconds"]
    _require(m["selection"] == d["source"] == source and d["reason"] == m.get("selection_reason", reason) == reason
             and d["selected_ranks"] == selected and m["devices"] == [DEVICES[selected[0]]]
             and m.get("skip_reason") == (None if source == "target" else "seconds_budget_exceeded" if manual else reason)
             and d["projected_steps"] == STEPS and not d["candidates"] and _positive(charge),
             "Wrong device, reason or source")
    attempted = m.get("probe_timing") or "partial_probe" in m
    counts = dict(candidate_count=1 if manual else 2, pruned_candidates=0 if manual else 1,
                  local_single_trials=True, completed_candidates=len(m.get("probe_timing", [])),
                  probe_steps=(6 if schedule else 4)*(2 if arm == "reuse" else 1))
    _require(all(m[k] == v for k, v in counts.items())
             and m["trial_plan"] == dict(**counts, budget_seconds=cap,
                                         local_trial_order="challenge" if challenge else "registered",
                                         overrun_seconds=max(0., charge-cap) if attempted else 0.),
             "Incorrect accounting for attempted or completed probes")
    actual, phases = d["actual"], d["execution"]
    _require(m["history_write"] == dict(status="recorded", reason="committed", full_calibration=False)
             and saved["source"] == ("fallback" if source == "budget" else source)
             and saved["calibration_sha256"] is None and saved["predicted_s"] is None
             and saved["steps"] == actual["steps"] == STEPS and saved["ranks"] == selected
             and saved["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and actual["training_seconds"] == row["phases_s"]["training"]
             and actual["other_seconds"] == saved["elapsed_s"]-actual["training_seconds"]
             and charge+saved["elapsed_s"] <= trace["launcher_end"]-trace["launch_start"]
             and phases["mode"] == trace["execution"] == "inline"
             and math.isclose(sum(phases[k+"_seconds"] for k in ("dispatch", "callback", "return")),
                              saved["elapsed_s"], abs_tol=1e-7)
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"), "Invalid worker receipt")
    first = saved["first_batch"]
    if manual:
        _require(first["allocations"] == [7 if row["model"] == "copy" else 16] and
                 0 <= first["times_s"][0] <= saved["elapsed_s"], "Invalid manual first batch")
    else:
        _require(first is None, "Incomplete selection must not publish a split")


def _validate(row, model, lengths, seed, arm, prior, controls):
    m = row["metrics"]
    trace = m["startup"]
    window, = m["timing_windows"]
    batch = 7 if model == "copy" else 16
    _require(row["model"] == model and row["arm"] == arm and row["seed"] == trace["seed"] == seed
             and row["prior"] == prior and _positive(row["wall_s"]) and row["phases_s"] == _phases(row["wall_s"], m)
             and 0 < trace["validation_s"] <= row["phases_s"]["callback_other"]
             and _positive(window["training_seconds"]) and _positive(m["loss"]) and _positive(m["validation"])
             and window["first_step"] == 1 and window["samples_by_rank"] == [STEPS*batch]
             and window["last_step"] == window["optimizer_steps"] == STEPS == m["steps"]
             and trace["threads"] == 4 and trace["worker_import_s"] == 0. and m["resumed_from_step"] is None
             and m.get("sequence_cycle", []) == list(lengths), "Unexpected workload or clocks")
    if model == "gpt2":
        cycle = lengths or (128,)
        tokens = 16*sum(cycle[i % len(cycle)] - 1 for i in range(STEPS))
        _require(window["valid_tokens"] == m["valid_tokens"] == tokens and m["trainable"] == 2435328
                 and _positive(m["initial_loss"]) and m["validation"] < m["initial_loss"],
                 "Unexpected targets, training size or quality")
    else:
        _require("valid_tokens" not in m, "Unexpected token objective")
    if arm in DEVICES:
        _require(m["selection"] is None and trace["execution"] == "direct" and row["stored"] is None
                 and m["devices"] == [arm] and "history_key" not in trace and "selection_explanation" not in m
                 and "step_cycle" not in m, "Unexpected direct selection")
    else:
        _selection(row, _schedule(lengths), controls)


def _stats(groups, arms):
    summary = _totals(groups, arms)
    for arm in arms:
        rows = [g[arm] for g in groups]
        metrics = [r["metrics"] for r in rows]
        stops = [m["probe_cutoff"]["reason"] for m in metrics if "partial_probe" in m]
        trials = [t for m in metrics for t in m.get("probe_timing", []) +
                  ([m["partial_probe"]] if "partial_probe" in m else [])]
        launches = [m["startup"]["launch_start"] for m in metrics]
        errors, loop_errors = [], []
        for group, m in zip(groups, metrics, strict=True):
            # Compare all complete probes, including declined CPU estimates,
            # against the same-seed direct CPU process, never a partial prefix.
            for trial in m.get("probe_timing", []):
                trace = group["cpu"]["metrics"]["startup"]
                worker = trace["worker_end"]-trace["worker_start"]
                estimate = m["selection_target"]["checks"][0]["projected_seconds"]
                loop, _ = _loop(trial["step_seconds"], m.get("step_cycle"))
                errors.append(100*(estimate/worker-1))
                loop_errors.append(100*(loop/group["cpu"]["phases_s"]["training"]-1))
        summary[arm].update(
            startup_s=sum(launches), min_startup_s=min(launches), max_startup_s=max(launches),
            validation_s=sum(m["startup"]["validation_s"] for m in metrics),
            partial=len(stops), stopped={s: stops.count(s) for s in sorted(set(stops))},
            attempted=len(trials), updates=sum(len(t["step_seconds"]) for t in trials),
            trial_s=sum(t["wall_seconds"] for t in trials),
            no_start=len(rows)-len(trials) if arm in ("off", "elapsed", "bound") else 0,
            cpu_worker_error_pct=errors, cpu_training_error_pct=loop_errors,
            median_abs_cpu_error_pct=median(map(abs, errors)) if errors else None,
            worst_abs_cpu_error_pct=max(map(abs, errors), default=None))
    return summary


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing dependency version or prepared imports")
    controls = {k: [] for k in GOALS}
    prior = dict.fromkeys(GOALS, 0)
    groups, identity = {}, {}
    for case, (model, lengths, seed, order) in zip(data["cases"], _blocks(), strict=True):
        rows = case["runs"]
        _require(case["model"] == model and case["steps"] == STEPS and case["seed"] == seed
                 and case["cycle"] == list(lengths) and tuple(case["order"]) == order and set(rows) == set(order),
                 "Missing workload or arm")
        shape = "fixed" if not lengths else "long" if lengths[0] == lengths[1] else "alternating"
        label = model+"_"+shape
        for arm in order:
            shared = arm in MANUAL or arm == "reuse"
            row = rows[arm]
            _validate(row, model, lengths, seed, arm, prior[model] if shared else 0, controls[model])
            if shared:
                prior[model] += 1
            if arm in MANUAL:
                controls[model].append(row)
            if arm not in DEVICES:
                identity.setdefault(label, set()).add(_key(row))
        _require(_gap(rows.values()) == case["validation_gap"] <= TOLERANCE, "Unequal validation quality")
        if model == "gpt2":
            initial = [r["metrics"]["initial_loss"] for r in rows.values()]
            _require(max(initial)-min(initial) <= TOLERANCE, "Different GPT-2 initialization")
        if order[0] not in MANUAL:
            for name in (model, label):
                groups.setdefault(name, []).append(rows)
    _require(all(len(keys) == 1 for keys in identity.values()) and len(set.union(*identity.values())) == 6,
             "History keys are inconsistent across lengths or arms")
    totals = {k: _stats(rows, ARMS + (("reuse",) if "reuse" in rows[0] else ())) for k, rows in groups.items()}
    for model, rows in controls.items():
        cost = sum(row["wall_s"] for row in rows)
        reuse = totals[model+"_alternating"]["reuse"]
        reuse.update(control_s=cost, with_controls_s=cost+reuse["total_s"],
                     control_reason=groups[model+"_alternating"][0]["reuse"]["metrics"]["local_fallback"]["reason"])
    return totals


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed cutoff accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    prior = dict.fromkeys(GOALS, 0)
    controls = {k: [] for k in GOALS}
    for model, lengths, seed, order in _blocks():
        rows = {}
        for arm in order:
            shared = arm in MANUAL or arm == "reuse"
            count = prior[model] if shared else 0
            row = _run(env, work, model, lengths, seed, arm, count)
            _validate(row, model, lengths, seed, arm, count, controls[model])
            if shared:
                prior[model] += 1
            if arm in MANUAL:
                controls[model].append(row)
            rows[arm] = row
        gap = _gap(rows.values())
        _require(gap <= TOLERANCE, "Unequal validation quality")
        data["cases"].append(dict(model=model, cycle=list(lengths), steps=STEPS, seed=seed,
                                  order=list(order), runs=rows, validation_gap=gap))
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
