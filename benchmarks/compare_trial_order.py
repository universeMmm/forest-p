"""Paired local MPS and CPU trials. Each command gets an empty cache and history.

Collect with forest-p[hf] on a Mac. --check replays the experiment using the
standard library only. Limits apply to selection and worker estimates; all
published comparisons independently use process start to exit.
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

from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "local-trial-order-v1"
BASE = ("cpu", "mps", "registered", "cpu_first", "target")
GUARDED = ("guard_mps", "guard_cpu", "tight_cpu")
TARGET = 2.
DEVICES = ("mps", "cpu")


def _blocks():
    for i in range(6):
        paths = BASE + GUARDED
        yield "copy", (192, 512)[i % 2], 55911 + i, paths[::-1] if (i + i//2) % 2 else paths
    yield "gpt2", 192, 55931, BASE
    yield "gpt2", 192, 55932, BASE[::-1]


def _settings(arm):
    order = "registered" if arm in ("registered", "guard_mps") else "cpu_first"
    seconds = .10 if arm == "tight_cpu" else .30 if arm in GUARDED else 30.
    return order, seconds


def _run(env, work, model, steps, seed, arm):
    from benchmarks.run_calibration_agreement import _stored

    folder = work / f"{seed}-{arm}"
    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--model", model, "--steps", str(steps),
               "--seed", str(seed), "--timing-window-steps", "512"]
    direct = arm in DEVICES
    if direct:
        command.extend(("--device", arm))
    else:
        order, seconds = _settings(arm)
        command.extend(("--cluster", "--local-single-trials", "--local-trial-order", order,
                        "--probe-budget-seconds", str(seconds), "--history-dir", str(folder / "history"),
                        "--cache-dir", str(folder / "cache")))
        if arm in GUARDED:
            command.append("--guard-probe-budget")
        if arm == "target":
            command.extend(("--selection-target-seconds", str(TARGET)))
    _require(not folder.exists(), "Expected an empty starting point")
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter() - start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    saved = None if direct else _stored(folder / "history", 1, m["startup"]["history_key"])
    files = list((folder / "cache").glob("*.json"))
    _require(len(files) <= 1, "Unexpected extra cache files")
    profiles = _load(files[0])["profiles"] if files else None
    print(model, steps, seed, arm, m["devices"][0], m["selection"], round(wall, 3), file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved,
                phases_s=_phases(wall, m), profiles=profiles)


def _score(trial, steps):
    t = trial["step_seconds"]
    _require(len(t) == 4 and all(map(_positive, t)) and trial["execution"] == "inline"
             and 0 < trial["modeled_seconds"] <= trial["wall_seconds"], "Invalid probe clock")
    setup = max(1e-9, trial["modeled_seconds"] - sum(t))
    typical = median(t[1:])
    loop = t[0] + (steps - 1) * typical
    spread = (steps - 1) * median(abs(v - typical) for v in t[1:])
    return dict(ranks=trial["ranks"], setup_seconds=setup, training_seconds=loop, root_cost_seconds=0.,
                uncertainty_seconds=spread, projected_seconds=setup + loop)


def _verify_guard(m, trials, budget):
    guard = m["budget_guard"]
    checks = guard["checks"]
    _require(guard["method"] == "fastest_completed" and len(checks) == min(2, len(trials)+1),
             "Incomplete guard decisions")
    for i, check in enumerate(checks):
        elapsed = check["elapsed_seconds"]
        estimate = trials[0]["wall_seconds"] if i else None
        verdict = "run"
        if elapsed >= budget:
            verdict = "exhausted"
        elif estimate is not None and elapsed + estimate > math.nextafter(budget, math.inf):
            verdict = "estimated_over_budget"
        _require(check["decision"] == verdict and check["remaining_candidates"] == 2-i
                 and check["estimated_seconds"] == estimate and (i < len(trials)) == (verdict == "run")
                 and (i >= len(trials) or elapsed == trials[i]["elapsed_before_seconds"]),
                 "Guard disagrees with observed probe times")


def _verify_target(m, scores, trials):
    detail = m["selection_explanation"]
    evidence = detail["target"]
    check, = evidence["checks"]
    t = check["elapsed_seconds"]
    first = scores[0]
    estimate = t + first["projected_seconds"] + first["uncertainty_seconds"]
    accepted = estimate <= TARGET and t < 30.
    expected = "over_budget" if t >= 30. else "accept" if accepted else "continue"
    _require(evidence["limit_seconds"] == TARGET and check["ranks"] == [1]
             and check["projected_seconds"] == first["projected_seconds"]
             and check["uncertainty_seconds"] == first["uncertainty_seconds"]
             and check["estimated_seconds"] == estimate and check["decision"] == expected
             and m["selection_target"] == dict(limit_seconds=TARGET, checks=[check])
             and trials[0]["wall_seconds"] + trials[0]["elapsed_before_seconds"] <= t <= detail["selection_seconds"]
             and evidence["accepted"] is accepted and (m["selection"] == "target") == accepted,
             "Target evaluation disagrees with the CPU trial")
    if accepted:
        actual = detail["selection_seconds"] + detail["actual"]["elapsed_seconds"]
        _require(detail["reason"] == "selection_target_met" and len(trials) == 1
                 and evidence["root_cost_seconds"] == 0 and evidence["actual_seconds"] == actual
                 and evidence["within_target"] == (actual <= TARGET), "Incorrect target outcome")


def _verify_choice(row, steps):
    m, saved = row["metrics"], row["stored"]
    arm = row["arm"]
    order, budget = _settings(arm)
    plan, detail = m["trial_plan"], m["selection_explanation"]
    actual = detail["actual"]
    trials = m["probe_timing"]
    source = m["selection"]
    charge = detail["selection_seconds"]
    _require(plan["candidate_count"] == 2 and plan["pruned_candidates"] == 1
             and plan["completed_candidates"] == len(trials) <= 2 and plan["probe_steps"] == 8
             and plan["budget_seconds"] == budget and plan["local_single_trials"] is True
             and plan["local_trial_order"] == order and _positive(charge)
             and plan["overrun_seconds"] == (max(0., charge - budget) if trials else 0.)
             and detail["fallback_ranks"] == [0] and detail["projected_steps"] == steps,
             "Candidate search, order or budget changed")
    expected_order = (0, 1) if order == "registered" else (1, 0)
    elapsed = 0.
    for i, t in enumerate(trials):
        _require(t["ranks"] == [expected_order[i]] and elapsed <= t["elapsed_before_seconds"] < budget,
                 "Wrong actual trial order")
        elapsed = t["elapsed_before_seconds"] + t["wall_seconds"]
    _require(elapsed <= charge and (arm in GUARDED) == ("budget_guard" in m), "Selection clock changed")
    scores = [_score(t, steps) for t in trials]
    if arm in GUARDED:
        _verify_guard(m, trials, budget)
    if arm == "target":
        _verify_target(m, scores, trials)
    else:
        _require("target" not in detail and source != "target", "Unexpected target")
    if len(trials) == 2:
        canonical = sorted(scores, key=lambda v: v["ranks"])
        profiles = [dict(ranks=t["ranks"], step_seconds=t["step_seconds"], setup_seconds=s["setup_seconds"])
                    for t, s in zip(trials, scores, strict=True)]
        _require(source == "measured" and canonical == detail["candidates"]
                 and sorted(profiles, key=lambda p: p["ranks"]) == row["profiles"]
                 and saved["calibration_sha256"] and m["history_write"]["full_calibration"] is True,
                 "Incomplete or reordered calibration")
        selected = min(canonical, key=lambda s: s["projected_seconds"])["ranks"]
    else:
        _require((source == "budget" and arm in GUARDED or source == "target" and arm == "target")
                 and not detail["candidates"] and row["profiles"] is None
                 and saved["calibration_sha256"] is None and saved["predicted_s"] is None
                 and m["history_write"]["full_calibration"] is False, "Partial calibration was reused")
        selected = [1] if source == "target" else [0]
    _require(m["devices"] == [DEVICES[selected[0]]] and detail["selected_ranks"] == selected == saved["ranks"]
             and detail["source"] == saved["source"] == source and m["history_write"]["status"] == "recorded"
             and detail["execution"]["mode"] == "inline" and m["startup"]["execution"] == "inline"
             and saved["steps"] == actual["steps"] == steps
             and saved["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and actual["training_seconds"] == row["phases_s"]["training"]
             and charge + actual["elapsed_seconds"] <= m["startup"]["launcher_end"] - m["startup"]["launch_start"]
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"),
             "Selected ranks, worker timing or persisted result disagree")


def _verify(row, model, steps, seed, arm):
    m = row["metrics"]
    window, = m["timing_windows"]
    count = 7 if model == "copy" else 16
    _require(row["model"] == model and row["arm"] == arm and row["seed"] == m["startup"]["seed"] == seed
             and _positive(row["wall_s"]) and row["phases_s"] == _phases(row["wall_s"], m)
             and _positive(m["validation"]) and _positive(m["loss"]) and _positive(window["training_seconds"])
             and window["first_step"] == 1 and window["samples_by_rank"] == [count*steps]
             and steps == m["steps"] == window["last_step"] == window["optimizer_steps"]
             and m["startup"]["threads"] == 4 and m["startup"]["worker_import_s"] == 0
             and m["resumed_from_step"] is None, "Changed training configuration or timing")
    if model == "gpt2":
        _require(m["valid_tokens"] == 16*127*steps and m["trainable"] == 2435328
                 and _positive(m["initial_loss"]) and m["validation"] < m["initial_loss"], "GPT-2 work changed")
    else:
        _require("valid_tokens" not in m, "Wrong normalization for sample-based training")
    if arm in DEVICES:
        _require(m["devices"] == [arm] and m["selection"] is None and m["startup"]["execution"] == "direct"
                 and row["profiles"] is None and row["stored"] is None, "Direct device changed")
    else:
        _verify_choice(row, steps)


def _totals(groups, arms):
    output = {}
    best = [min(DEVICES, key=lambda name: g[name]["wall_s"]) for g in groups]
    for arm in arms:
        rows = [g[arm] for g in groups]
        chosen = [r["metrics"]["devices"][0] for r in rows]
        gaps = [100 * (r["wall_s"] / g[device]["wall_s"] - 1)
                for r, g, device in zip(rows, groups, best, strict=True)]
        plans = [r["metrics"].get("trial_plan", {}) for r in rows]
        over = [p.get("overrun_seconds", 0.) for p in plans]
        targets = [r["metrics"]["selection_explanation"]["target"] for r in rows
                   if r["metrics"]["selection"] == "target"]
        output[arm] = dict(jobs=len(rows), total_s=sum(r["wall_s"] for r in rows),
                           selection_s=sum(r["phases_s"]["selection"] for r in rows),
                           training_s=sum(r["phases_s"]["training"] for r in rows),
                           median_gap_pct=median(gaps), worst_gap_pct=max(gaps), cpu=chosen.count("cpu"),
                           fastest_hits=sum(x == y for x, y in zip(chosen, best, strict=True)),
                           completed=sum(p.get("completed_candidates", 0) for p in plans),
                           overruns=sum(t > 0 for t in over), overrun_s=sum(over),
                           targets=len(targets), within_target=sum(t["within_target"] for t in targets))
    return output


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing dependency version or import preparation")
    seen = {}
    groups = {"copy_192": [], "copy_512": [], "copy": [], "gpt2": []}
    for case, (model, steps, seed, order) in zip(data["cases"], _blocks(), strict=True):
        group = case["runs"]
        _require(case["model"] == model and case["steps"] == steps and case["seed"] == seed
                 and tuple(case["order"]) == order and set(group) == set(order), "Missing or reordered runs")
        for arm, row in group.items():
            _verify(row, model, steps, seed, arm)
            if arm not in DEVICES:
                seen.setdefault((model, _settings(arm)[0]), set()).add(_key(row))
        _require(_gap(group.values()) == case["validation_gap"] <= TOLERANCE, "Validation quality changed")
        if model == "gpt2":
            initial = [r["metrics"]["initial_loss"] for r in group.values()]
            _require(max(initial) - min(initial) <= TOLERANCE, "GPT-2 initialization changed")
        else:
            groups[f"copy_{steps}"].append(group)
        groups[model].append(group)
    _require(len(seen) == 4 and all(len(keys) == 1 for keys in seen.values())
             and len(set.union(*seen.values())) == 4, "Trial order or workload identity changed")
    return {k: _totals(g, BASE if k == "gpt2" else BASE + GUARDED) for k, g in groups.items()}


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed trial accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    for model, steps, seed, order in _blocks():
        group = {}
        for arm in order:
            row = _run(env, work, model, steps, seed, arm)
            _verify(row, model, steps, seed, arm)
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
