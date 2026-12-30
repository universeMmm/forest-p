"""Check target admission on fixed and variable-length CPU/MPS training.

Measure with forest-p[hf]. Recompute --check with only the standard library.
All automatic launches start without history. Artificially expired goals and
a reserve stress case are reported separately from ordinary timing targets.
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

from benchmarks.compare_local_budget import _check_explanation, _check_target, _totals
from benchmarks.compare_local_fallback import _goal
from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.compare_trial_order import DEVICES, _score
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "challenge-budget-v1"
ARMS = ("cpu", "mps", "zero", "plain", "guard", "expired_plain", "expired_guard", "reserved")
CYCLES = {"copy": (4, 4, 4, 12), "gpt2": (32, 32, 32, 128)}
CAP = .30


def _blocks():
    for i in range(10):
        model = "gpt2" if i % 2 else "copy"
        j = i // 2
        steps = (128, 128, 192, 192, 129)[j]
        lengths = CYCLES[model] if j in (1, 3, 4) else ()
        # Rotate only between pairs. Each shape and model must have
        # forward and reversed measurements, including both baselines.
        start = (0, 2, 3, 5, 7)[(j + i % 2) % 5]
        arms = ARMS[start:] + ARMS[:start]
        yield model, lengths, steps, 58320+i, arms[::-1] if (i+j//2) % 2 else arms


def _settings(arm, steps):
    if arm in DEVICES or arm == "zero":
        return None, False, 0.
    if arm == "reserved":
        return .20, True, .25
    return (.001 if arm.startswith("expired_") else _goal(steps)), arm.endswith("guard"), 0.


def _run(env, work, model, lengths, steps, seed, arm):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--model", model, "--steps", str(steps),
               "--seed", str(seed), "--timing-window-steps", "512"]
    if lengths:
        command.extend(("--sequence-cycle", ",".join(map(str, lengths))))
    folder = work / f"{seed}-{arm}"
    _require(not folder.exists(), "Expected empty history")
    if arm in DEVICES:
        command.extend(("--device", arm))
    else:
        goal, guard, reserve = _settings(arm, steps)
        command.extend(("--cluster", "--local-single-trials", "--history-dir", str(folder),
                        "--probe-budget-seconds", str(CAP if goal else 0.)))
        if lengths:
            command.extend(("--probe-repeats", "5"))
        if goal:
            command.extend(("--local-trial-order", "challenge", "--selection-target-seconds", str(goal)))
            if arm != "reserved":
                command.append("--target-include-startup")
            if guard:
                command.append("--guard-challenge-target")
            if reserve:
                command.extend(("--local-probe-reserve", f"cpu={reserve}"))
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter()-start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    saved = None if arm in DEVICES else _stored(folder, 1, m["startup"]["history_key"])
    print(model, steps, seed, arm, m["devices"][0], m.get("selection_reason", m["selection"]), round(wall, 3),
          file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved, phases_s=_phases(wall, m))


def _schedule(steps):
    # For the short-short-short-long pattern the first three observations
    # of each length fall at known, nonconsecutive global steps.
    return dict(covered=True, distinct=2, indices=[0, 1, 2, 3, 7, 11],
                classes=[0, 0, 0, 1, 1, 1], counts=[steps-steps//4, steps//4])


def _project(trial, steps, lengths):
    values = trial["step_seconds"]
    _require(trial["ranks"] == [1] and trial["execution"] == "inline" and all(map(_positive, values))
             and 0 <= trial["elapsed_before_seconds"] < CAP
             and 0 < sum(values) <= trial["modeled_seconds"] <= trial["wall_seconds"],
             "Invalid challenger or trial timing")
    if not lengths:
        score = _score(trial, steps)
        first, *warm = values
        score["projected_seconds"] = score["setup_seconds"] + first + (steps-1)*median(warm)
        return score
    _require(len(values) == 6, "Need three samples per length")
    setup = max(1e-9, trial["modeled_seconds"]-sum(values))
    loop = spread = 0.
    for times, count in zip((values[:3], values[3:]), _schedule(steps)["counts"], strict=True):
        first, a, b = times
        typical = (a+b)/2
        loop += first+(count-1)*typical
        spread += (count-3)*((abs(a-typical)+abs(b-typical))/2)
    return dict(ranks=[1], projected_seconds=setup+loop, uncertainty_seconds=spread)


def _admission(m, goal, guard, reserve, trials):
    """Verify the pre-trial decision separately from the post-trial target."""
    d = m["selection_explanation"]
    t = m["selection_target"]
    evidence = d["target"]
    check = t.get("precheck")
    if reserve:
        cpu = dict(ranks=[1], device="cpu", probe_samples=0, probe_seconds=0., reserve_seconds=reserve,
                   worker_samples=0, worker_floor_seconds=0.)
        _require(m["local_budget"] == dict(history=False, scope="next", candidates=[cpu]), "Wrong device reserve")
    else:
        _require("local_budget" not in m, "Unexpected reserve")
    if not guard:
        _require("precheck" not in t and "precheck" not in evidence, "Precheck on unguarded trial")
        return None
    if check is None:
        _require(not trials and d["selection_seconds"] >= CAP and "precheck" not in evidence,
                 "Missing in-budget target precheck")
        return None
    elapsed = check["elapsed_seconds"]
    _require(0 <= elapsed < CAP and elapsed <= d["selection_seconds"] and evidence["precheck"] == check,
             "Invalid precheck time or evidence")
    committed = t.get("startup_seconds", 0.) + elapsed
    reason = ("challenge_target_exhausted" if committed >= goal else
              "challenge_probe_over_target" if committed + reserve > goal else None)
    _require(check == dict(ranks=[1], elapsed_seconds=elapsed, root_cost_seconds=0.,
                           remaining_seconds=goal-committed, worker_floor_seconds=0., reserve_seconds=reserve,
                           decision=reason or "run") and bool(trials) == (reason is None)
             and (not trials or elapsed == trials[0]["elapsed_before_seconds"]),
             "Target decision or actual trial contradicts remaining time")
    return reason


def _selection(row, steps, lengths):
    m, saved, arm = row["metrics"], row["stored"], row["arm"]
    d, plan = m["selection_explanation"], m["trial_plan"]
    goal, guard, reserve = _settings(arm, steps)
    trials = m.get("probe_timing", [])
    cap = CAP if goal else 0.
    charge = d["selection_seconds"]
    expected = "seconds_budget_exceeded"
    if goal is None:
        _require(not trials and "challenge_ranks" not in m and "local_budget" not in m,
                 "Unexpected zero-budget trial")
        _check_target(m, arm, goal, cap, [], [], 0.)
    else:
        _require(m["challenge_ranks"] == [1] and len(m["probe_timing"]) <= 1, "Extra trial or wrong challenger")
        skip = _admission(m, goal, guard, reserve, trials)
        # Reuse the independent dev40 post-trial projection and clock check.
        target = dict(m["selection_target"])
        evidence = dict(d["target"])
        target.pop("precheck", None)
        evidence.pop("precheck", None)
        post = dict(m, selection_target=target, selection_explanation=dict(d, target=evidence))
        _check_target(post, "worker" if reserve else arm, goal, cap, trials,
                      [_project(t, steps, lengths) for t in trials], 0.)
        expected = skip or "seconds_budget_exhausted"
        if trials:
            end = target["checks"][0]["elapsed_seconds"]
            if m["selection"] == "target":
                expected = "selection_target_met"
            elif end < cap:
                expected = "challenge_target_missed"
        elif not skip:
            _require(charge >= cap, "No trial or valid rejection")
    source = "target" if expected == "selection_target_met" else "budget"
    rank = 1 if source == "target" else 0
    _require(source == m["selection"] == d["source"] and d["reason"] == m.get("selection_reason", expected) == expected
             and m.get("skip_reason") == (None if source == "target" else expected)
             and d["fallback_ranks"] == [0] and d["selected_ranks"] == [rank] and m["devices"] == [DEVICES[rank]]
             and not d["candidates"] and d["projected_steps"] == steps and _positive(charge),
             "Unexpected fallback, source or reason")
    _check_explanation(d, [])
    counts = dict(candidate_count=2, pruned_candidates=1, local_single_trials=True,
                  completed_candidates=len(trials), probe_steps=(6 if lengths else 4)*(1 if goal else 2))
    _require(all(m[k] == v for k, v in counts.items())
             and plan == dict(**counts, budget_seconds=cap, local_trial_order="challenge" if goal else "registered",
                              overrun_seconds=max(0., charge-cap) if trials else 0.)
             and m.get("step_cycle") == (_schedule(steps) if lengths else None), "Incorrect schedule or budget")
    actual = d["actual"]
    trace = m["startup"]
    phases = d["execution"]
    _require(m["history_write"] == dict(status="recorded", reason="committed", full_calibration=False)
             and saved["source"] == ("fallback" if goal and source == "budget" else source)
             and saved["calibration_sha256"] is None and saved["predicted_s"] is None
             and saved["steps"] == actual["steps"] == steps and saved["ranks"] == [rank]
             and saved["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and actual["training_seconds"] == row["phases_s"]["training"]
             and actual["other_seconds"] == saved["elapsed_s"]-actual["training_seconds"]
             and charge+saved["elapsed_s"] <= trace["launcher_end"]-trace["launch_start"]
             and phases["mode"] == trace["execution"] == "inline"
             and math.isclose(sum(phases[k+"_seconds"] for k in ("dispatch", "callback", "return")),
                              saved["elapsed_s"], abs_tol=1e-7)
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"), "Invalid worker receipt")
    if goal:
        _require(saved["first_batch"] is None, "Challenge must not contribute a split")


def _validate(row, model, lengths, steps, seed, arm):
    m = row["metrics"]
    trace = m["startup"]
    window, = m["timing_windows"]
    batch = 7 if model == "copy" else 16
    _require(row["model"] == model and row["arm"] == arm and row["seed"] == trace["seed"] == seed
             and _positive(row["wall_s"]) and row["phases_s"] == _phases(row["wall_s"], m)
             and _positive(window["training_seconds"]) and _positive(m["loss"]) and _positive(m["validation"])
             and window["first_step"] == 1 and window["samples_by_rank"] == [steps*batch]
             and window["last_step"] == window["optimizer_steps"] == steps == m["steps"]
             and trace["threads"] == 4 and trace["worker_import_s"] == 0. and m["resumed_from_step"] is None
             and m.get("sequence_cycle", []) == list(lengths), "Unexpected workload or clocks")
    if model == "gpt2":
        cycle = lengths or (128,)
        tokens = 16*sum(cycle[i % len(cycle)] - 1 for i in range(steps))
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
        _selection(row, steps, lengths)


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing dependency version or prepared imports")
    groups = {}
    identity = {}
    for case, (model, lengths, steps, seed, arms) in zip(data["cases"], _blocks(), strict=True):
        rows = case["runs"]
        _require(case["model"] == model and case["steps"] == steps and case["seed"] == seed
                 and case["cycle"] == list(lengths) and tuple(case["order"]) == arms and set(rows) == set(arms),
                 "Workload or arm missing")
        label = model + ("_cycle" if lengths else "_fixed")
        for arm, row in rows.items():
            _validate(row, model, lengths, steps, seed, arm)
            if arm not in DEVICES:
                identity.setdefault(label, set()).add(_key(row))
        _require(_gap(rows.values()) == case["validation_gap"] <= TOLERANCE, "Validation quality changed")
        if model == "gpt2":
            initial = [r["metrics"]["initial_loss"] for r in rows.values()]
            _require(max(initial) - min(initial) <= TOLERANCE, "Different GPT-2 initialization")
        for k in (label, model):
            groups.setdefault(k, []).append(rows)
    _require(all(len(keys) == 1 for keys in identity.values()) and len(set.union(*identity.values())) == 4,
             "Length cycle history identity changed")
    summary = {}
    for name, batches in groups.items():
        records = _totals(batches, ARMS)
        for arm in ARMS:
            metrics = [g[arm]["metrics"] for g in batches]
            reasons = [m.get("selection_reason") for m in metrics]
            records[arm].update(target_skips=reasons.count("challenge_target_exhausted"),
                                reserve_skips=reasons.count("challenge_probe_over_target"),
                                trial_s=sum(t["wall_seconds"] for m in metrics for t in m.get("probe_timing", ())))
        summary[name] = records
    return summary


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed challenge accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    for model, lengths, steps, seed, arms in _blocks():
        group = {}
        for arm in arms:
            row = _run(env, work, model, lengths, steps, seed, arm)
            _validate(row, model, lengths, steps, seed, arm)
            group[arm] = row
        gap = _gap(group.values())
        _require(gap <= TOLERANCE, "Unequal validation quality")
        data["cases"].append(dict(model=model, cycle=list(lengths), steps=steps, seed=seed, order=list(arms),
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
