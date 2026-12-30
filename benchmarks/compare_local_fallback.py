"""Local budget fallbacks on Apple MPS and CPU, with separate reference and held-out seeds.

Run --output with forest-p[hf]. Use --check offline with only the Python standard library.
Fixed manual controls contribute cold worker times, never the challenge or its outcome.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_local_budget import _check_explanation, _check_target, _totals, _verify
from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.compare_trial_order import DEVICES, _score
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "local-fallback-v1"
MANUAL = ("fixed_cpu", "fixed_mps")
ARMS = ("cpu", "mps", "zero", "hint", "challenge", "reuse")
CAP = .30
TASKS = (("copy", 192), ("copy", 512), ("gpt2", 128), ("gpt2", 192))


def _goal(steps):
    # One declared tolerance across both models. Never infer it from the holdout.
    return 1.5 + .006 * steps


def _blocks():
    for i, (model, steps) in enumerate(TASKS):
        for j in range(2):
            yield model, steps, 57100+2*i+j, MANUAL[::-1] if (i+j) % 2 else MANUAL
    for i in range(10):
        model, steps = TASKS[i % 2 + 2*(i >= 6)]
        # Vary both the position and the direction of the baselines.
        offset = (i//2) % len(ARMS)
        arms = ARMS[offset:] + ARMS[:offset]
        yield model, steps, 57200+i, arms[::-1] if (i+i//2) % 2 else arms


def _run(env, work, model, steps, seed, arm, prior):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--model", model, "--steps", str(steps),
               "--seed", str(seed), "--timing-window-steps", "512"]
    # Mix lengths in the same database. Formal controls must be length-specific.
    shared = arm in MANUAL or arm == "reuse"
    folder = work / (model if shared else f"{seed}-{arm}")
    _require(folder.exists() == (prior > 0), "Unexpected initial history")
    if arm in DEVICES:
        command.extend(("--device", arm))
    else:
        command.extend(("--cluster", "--local-single-trials", "--history-dir", str(folder),
                        "--probe-budget-seconds", str(CAP if arm == "challenge" else 0.)))
        if arm in MANUAL:
            command.extend(("--fixed-device", arm.removeprefix("fixed_")))
        if arm == "challenge":
            command.extend(("--local-trial-order", "challenge", "--selection-target-seconds", str(_goal(steps)),
                            "--target-include-startup"))
        if arm in ("hint", "reuse", "challenge"):
            command.extend(("--local-fallback", "cpu" if arm == "hint" else "auto"))
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter() - start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    saved = None if arm in DEVICES else _stored(folder, prior+1, m["startup"]["history_key"])
    print(model, steps, seed, arm, m["devices"][0], m["selection"], round(wall, 3), file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved,
                phases_s=_phases(wall, m), prior=prior)


def _expected(arm, controls):
    """Replay controls directly from the earlier SQLite receipts, including both noisy endpoints."""
    prior = dict(requested="cpu" if arm == "hint" else "auto", default_ranks=[0], controls=[],
                 root_cost_seconds=0., selected_ranks=[0], reason="insufficient_controls")
    if arm == "hint":
        prior.update(selected_ranks=[1], reason="device_hint")
    if arm != "reuse":
        return prior
    for rank in range(2):
        a, b = [r["stored"]["elapsed_s"] for r in controls if r["stored"]["ranks"] == [rank]]
        mid = median((a, b))
        prior["controls"].append(dict(ranks=[rank], runs=2, last_seconds=[a, b], median_seconds=mid,
                                      mad_seconds=median((abs(a-mid), abs(b-mid)))))
    best, other = sorted(prior["controls"], key=lambda r: r["median_seconds"])
    saving = min(min(other["last_seconds"])-max(best["last_seconds"]),
                 other["median_seconds"]-best["median_seconds"])
    required = max(.05*other["median_seconds"], best["mad_seconds"]+other["mad_seconds"])
    if saving > required:
        prior.update(reason="manual_controls", selected_ranks=best["ranks"])
    else:
        prior.update(reason="uncertain_controls", competing_ranks=other["ranks"],
                     saving_seconds=saving, required_seconds=required)
    return prior


def _verify_choice(row, steps, controls):
    m, arm, saved = row["metrics"], row["arm"], row["stored"]
    d, plan, trace = m["selection_explanation"], m["trial_plan"], m["startup"]
    manual, challenge = arm in MANUAL, arm == "challenge"
    source = m["selection"]
    prior = None if manual or arm == "zero" else _expected(arm, controls)
    fallback = None if manual else [0] if prior is None else prior["selected_ranks"]
    _require(m.get("local_fallback") == prior and d["fallback_ranks"] == fallback,
             "Fallback does not match independent manual controls or hint")
    reason = "explicit_group" if manual else "seconds_budget_exceeded"
    selected = [DEVICES.index(arm.removeprefix("fixed_"))] if manual else fallback
    trials = m.get("probe_timing", [])
    cap, charge = (CAP if challenge else 0.), d["selection_seconds"]
    scores = []
    if challenge:
        _require(m["challenge_ranks"] == [1] and len(trials) <= 1, "Incorrect challenger or trial count")
        reason = "seconds_budget_exhausted"
        if trials:
            trial, = trials
            _require(trial["ranks"] == [1] and 0 <= trial["elapsed_before_seconds"] < CAP
                     and sum(trial["step_seconds"]) <= trial["modeled_seconds"], "Incorrect CPU probe")
            score = _score(trial, steps)
            cold, *warm = trial["step_seconds"]
            score["projected_seconds"] = score["setup_seconds"] + cold + (steps-1)*median(warm)
            scores.append(score)
            if source == "target":
                selected, reason = [1], "selection_target_met"
            elif m["selection_target"]["checks"][0]["elapsed_seconds"] < CAP:
                reason = "challenge_target_missed"
        else:
            _require(charge >= CAP, "Missing challenger within budget")
    else:
        _require("probe_timing" not in m and "challenge_ranks" not in m, "Unexpected trial")
    _check_target(m, arm, _goal(steps) if challenge else None, cap, trials, scores, 0.)
    _check_explanation(d, [])
    expected = "manual" if manual else "target" if reason == "selection_target_met" else "budget"
    _require(source == expected == d["source"] and reason == d["reason"] == m.get("selection_reason", reason)
             and d["selected_ranks"] == selected and m["devices"] == [DEVICES[selected[0]]]
             and m.get("skip_reason") == (None if expected == "target" else "seconds_budget_exceeded" if manual else reason)
             and d["projected_steps"] == steps and not d["candidates"] and _positive(charge),
             "Selection is inconsistent with the probe, controls or budget")
    counts = dict(candidate_count=1 if manual else 2, pruned_candidates=0 if manual else 1,
                  local_single_trials=True, completed_candidates=len(trials), probe_steps=4 if manual or challenge else 8)
    _require(all(m[k] == v for k, v in counts.items())
             and plan == dict(**counts, budget_seconds=cap, local_trial_order="challenge" if challenge else "registered",
                              overrun_seconds=max(0., charge-cap) if trials else 0.), "Incorrect trial accounting")
    recorded = "fallback" if expected == "budget" and arm != "zero" else expected
    actual = d["actual"]
    _require(saved["source"] == recorded and saved["predicted_s"] is None and saved["calibration_sha256"] is None
             and saved["ranks"] == selected and saved["steps"] == actual["steps"] == steps
             and m["history_write"] == dict(status="recorded", reason="committed", full_calibration=False)
             and saved["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and actual["other_seconds"] == saved["elapsed_s"] - actual["training_seconds"]
             and actual["training_seconds"] == row["phases_s"]["training"]
             and charge+saved["elapsed_s"] <= trace["launcher_end"]-trace["launch_start"]
             and d["execution"]["mode"] == trace["execution"] == "inline"
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"),
             "Unexpected vote, calibration or worker time")
    first = saved["first_batch"]
    if recorded in ("fallback", "target"):
        _require(first is None, "Partial choice cannot publish a split")
    else:
        _require(first["allocations"] == [7 if row["model"] == "copy" else 16]
                 and 0 <= first["times_s"][0] <= saved["elapsed_s"], "Incorrect first batch")


def _validate(row, model, steps, seed, arm, prior, controls):
    if arm in DEVICES:
        _verify(row, model, steps, seed, arm, [])
        return
    m = row["metrics"]
    window, = m["timing_windows"]
    batch = 7 if model == "copy" else 16
    _require(row["model"] == model and row["arm"] == arm and row["seed"] == m["startup"]["seed"] == seed
             and row["prior"] == prior and _positive(row["wall_s"]) and row["phases_s"] == _phases(row["wall_s"], m)
             and _positive(window["training_seconds"]) and _positive(m["validation"]) and _positive(m["loss"])
             and window["first_step"] == 1 and window["samples_by_rank"] == [batch*steps]
             and steps == m["steps"] == window["last_step"] == window["optimizer_steps"]
             and m["startup"]["threads"] == 4 and m["startup"]["worker_import_s"] == 0
             and m["resumed_from_step"] is None, "Unexpected workload, seed or timing")
    if model == "gpt2":
        _require(m["valid_tokens"] == window["valid_tokens"] == 16*127*steps and m["trainable"] == 2435328
                 and _positive(m["initial_loss"]) and m["validation"] < m["initial_loss"], "GPT-2 work changed")
    else:
        _require("valid_tokens" not in m, "Unexpected token objective")
    _verify_choice(row, steps, controls)


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing dependency version or import preparation")
    controls = {task: [] for task in TASKS}
    prior = {"copy": 0, "gpt2": 0}
    seen = {model: set() for model in prior}
    groups = {task: [] for task in TASKS}
    for case, (model, steps, seed, order) in zip(data["cases"], _blocks(), strict=True):
        group = case["runs"]
        _require(case["model"] == model and case["steps"] == steps and case["seed"] == seed
                 and tuple(case["order"]) == order and set(group) == set(order), "Missing or reordered runs")
        records = controls[model, steps]
        for arm in order:
            shared = arm in MANUAL or arm == "reuse"
            row = group[arm]
            _validate(row, model, steps, seed, arm, prior[model] if shared else 0, records)
            if arm not in DEVICES:
                seen[model].add(_key(row))
            if arm in MANUAL:
                records.append(row)
            if shared:
                prior[model] += 1
        _require(_gap(group.values()) == case["validation_gap"] <= TOLERANCE, "Validation quality changed")
        if model == "gpt2":
            initial = [r["metrics"]["initial_loss"] for r in group.values()]
            _require(max(initial)-min(initial) <= TOLERANCE, "GPT-2 initialization changed")
        if "reuse" in group:
            groups[model, steps].append(group)
    _require(all(len(keys) == 1 for keys in seen.values()) and seen["copy"] != seen["gpt2"],
             "Control and holdout workloads do not match")

    def summarize(tasks):
        jobs = [g for task in tasks for g in groups[task]]
        summary = _totals(jobs, ARMS)
        acquisition = sum(r["wall_s"] for task in tasks for r in controls[task])
        reuse = summary["reuse"]
        reuse["control_s"] = acquisition
        reuse["including_controls_s"] = acquisition + reuse["total_s"]
        reuse["supported"] = sum(g["reuse"]["metrics"]["local_fallback"]["reason"] == "manual_controls"
                                 for g in jobs)
        return summary

    output = {f"{m}_{n}": summarize([(m, n)]) for m, n in TASKS}
    for name in prior:
        output[name] = summarize([task for task in TASKS if task[0] == name])
    return output


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed fallback accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    prior = {"copy": 0, "gpt2": 0}
    controls = {task: [] for task in TASKS}
    for model, steps, seed, order in _blocks():
        group = {}
        for arm in order:
            shared = arm in MANUAL or arm == "reuse"
            count = prior[model] if shared else 0
            row = _run(env, work, model, steps, seed, arm, count)
            _validate(row, model, steps, seed, arm, count, controls[model, steps])
            if arm in MANUAL:
                controls[model, steps].append(row)
            if shared:
                prior[model] += 1
            group[arm] = row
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
