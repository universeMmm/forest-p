"""Apple MPS + CPU: fresh-process Transformer trials and independent history controls.

The first six blocks supply actual work on both devices. Holdouts start
from copies of immutable launch history or a cache from one local trial.
--check needs the source tree and the standard library only.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from shutil import copytree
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

PROTOCOL = "transformer-local-trials-v1"
LENGTHS = (192, 512)
FIRST = ("cpu", "mps", "manual", "zero", "isolated", "local")
LATER = ("cpu", "mps", "zero", "history", "cache")
BUDGET = 30.
RANKS = (["mps"], ["cpu"])


def _schedule():
    for index in range(5):
        arms = FIRST if index < 3 else LATER
        for slot, steps in enumerate(LENGTHS):
            yield index, steps, 55811 + index * 2 + slot, arms if (slot + index) % 2 == 0 else arms[::-1]


def _fingerprint(folder):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def _run(env, work, index, steps, seed, arm):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples/train_transformer.py"
    command = [sys.executable, "-B", str(script), "--trace-startup", "--steps", str(steps),
               "--seed", str(seed), "--timing-window-steps", str(max(LENGTHS))]
    folder = work / f"{seed}-{arm}"
    history = folder / "history"
    controls = work / f"controls-{steps}"
    cache = folder / "cache"
    prior = work / f"{55815 + LENGTHS.index(steps)}-local" / "cache"
    count = 1
    if arm in ("cpu", "mps"):
        command.extend(("--device", arm))
    else:
        paid = arm in ("isolated", "local")
        command.extend(("--cluster", "--probe-budget-seconds", str(BUDGET if paid else 0.)))
        if arm == "isolated":
            command.extend(("--inline-single", "--max-candidates", "2"))
        else:
            command.append("--local-single-trials")
        if arm == "manual":
            command.extend(("--fixed-device", "cpu"))
        if index < 3 and arm in ("manual", "zero"):
            history = controls
            first = "manual" if (index + LENGTHS.index(steps)) % 2 == 0 else "zero"
            count = index * 2 + (1 if arm == first else 2)
        if arm == "history":
            copytree(controls, history)
            _require(_fingerprint(history) == _fingerprint(controls), "History copy changed")
            count = 7
        if arm == "cache":
            copytree(prior, cache)
            _require(_fingerprint(cache) == _fingerprint(prior), "Cache copy changed")
        if arm in ("cache", "local"):
            command.extend(("--cache-dir", str(cache)))
        command.extend(("--history-dir", str(history)))
    started = perf_counter()
    out = subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE)
    wall = perf_counter() - started
    metrics = json.loads(out.stdout)
    trace = metrics["startup"]
    for field in CLOCKS:
        trace[field] -= started
    stored = _stored(history, count, trace["history_key"]) if arm not in ("cpu", "mps") else None
    print(steps, seed, arm, metrics["devices"], metrics["selection"], round(wall, 3),
          file=sys.stderr, flush=True)
    return dict(arm=arm, seed=seed, wall_s=wall, phases_s=_phases(wall, metrics), metrics=metrics, stored=stored)


def _verify_trial(m, steps):
    times = m["probe_timing"]
    detail = m["selection_explanation"]
    scores = detail["candidates"]
    _require(len(times) == len(scores) == 2, "Incomplete singleton comparison")
    elapsed = 0.
    for i, (trial, score) in enumerate(zip(times, scores, strict=True)):
        t = trial["step_seconds"]
        mode = "inline" if m["trial_plan"].get("local_single_trials") else "spawn"
        _require(len(t) == 4 and all(map(_positive, t)) and score["ranks"] == trial["ranks"] == [i]
                 and trial["execution"] == mode
                 and elapsed <= trial["elapsed_before_seconds"] < BUDGET
                 and 0 < trial["modeled_seconds"] <= trial["wall_seconds"], "Invalid trial clock or device")
        elapsed = trial["elapsed_before_seconds"] + trial["wall_seconds"]
        setup = max(1e-9, trial["modeled_seconds"] - sum(t))
        loop = t[0] + (steps - 1) * median(t[1:])
        _require(score["setup_seconds"] == setup and score["training_seconds"] == loop
                 and score["projected_seconds"] == setup + loop, "Changed cold or steady-step projection")
    _require(elapsed <= detail["selection_seconds"] and
             detail["selected_ranks"] == min(scores, key=lambda r: r["projected_seconds"])["ranks"],
             "Trial winner or elapsed time differs from evidence")


def _verify(row, arm, steps, seed):
    m, stored = row["metrics"], row["stored"]
    kind = m["selection"]
    trace = m["startup"]
    window, = m["timing_windows"]
    _require(row["seed"] == trace["seed"] == seed and row["arm"] == arm and _positive(row["wall_s"])
             and trace["threads"] == 4 and trace["worker_import_s"] == 0
             and m["steps"] == window["last_step"] == window["optimizer_steps"] == steps
             and window["first_step"] == 1 and window["samples_by_rank"] == [7 * steps]
             and _positive(window["training_seconds"]) and m["resumed_from_step"] is None
             and _positive(m["validation"]) and _positive(m["loss"])
             and row["phases_s"] == _phases(row["wall_s"], m), "Changed seed, work or process timings")
    if arm in ("cpu", "mps"):
        _require(m["devices"] == [arm] and trace["execution"] == "direct" and kind is None
                 and stored is None and "selection_explanation" not in m, "Invalid direct control")
        return
    detail, plan = m["selection_explanation"], m["trial_plan"]
    clock, actual = detail["execution"], detail["actual"]
    paid = arm in ("local", "isolated")
    ranks = detail["selected_ranks"]
    _require(ranks in ([0], [1]) and m["devices"] == RANKS[ranks[0]]
             and trace["execution"] == clock["mode"] == "inline" and actual["steps"] == steps
             and actual["training_seconds"] == window["training_seconds"]
             and stored["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and stored["steps"] == steps and stored["ranks"] == ranks
             and stored["source"] == kind == detail["source"] and detail["projected_steps"] == steps
             and _positive(detail["selection_seconds"]) and
             actual["elapsed_seconds"] + detail["selection_seconds"] <= trace["launcher_end"] - trace["launch_start"]
             and m["history_write"]["status"] == "recorded" and m["history_write"]["full_calibration"] is paid
             and (stored["calibration_sha256"] is not None) == paid, "Launch and recorded training differ")
    parts = [clock[k + "_seconds"] for k in ("dispatch", "callback", "return")]
    _require(all(t >= 0 for t in parts) and math.isclose(sum(parts), actual["elapsed_seconds"], abs_tol=1e-7)
             and parts[1] >= trace["worker_end"] - trace["worker_start"], "Invalid callback time")
    _require(plan.get("local_single_trials", False) is (arm != "isolated")
             and plan["candidate_count"] == (1 if arm == "manual" else 2)
             and plan["completed_candidates"] == (2 if paid else 0)
             and plan["probe_steps"] == plan["candidate_count"] * 4
             and plan["budget_seconds"] == (BUDGET if paid else 0)
             and plan["overrun_seconds"] == max(0., detail["selection_seconds"] - BUDGET)
             and len(_key(row)) == 64 and set(_key(row)) <= set("0123456789abcdef"), "Incorrect budget or history")
    if paid:
        _require(kind == "measured", "Unexpected warm or incomplete trial")
        _verify_trial(m, steps)
    else:
        _require(not m.get("probe_timing"), "Unexpected paid work")
        if arm == "manual":
            _require(kind == "manual" and ranks == [1], "Explicit CPU was displaced")
        elif arm == "zero":
            _require(kind == "budget" and ranks == [0], "Unexpected cold fallback")
        elif arm == "cache":
            _require(kind == "cache", "Warm cache did not supply the result")
        else:
            _require(kind in ("history", "budget"), "Unexpected history selection source")


def _check_history(row, earlier):
    # The two arms contribute three completed launches apiece. Recreate the
    # historical gain test from *worker* times, never per-script wall times.
    samples = [[group[name]["stored"]["elapsed_s"] for group in earlier] for name in ("zero", "manual")]
    centers = list(map(median, samples))
    spread = [median(abs(x - c) for x in values) for c, values in zip(centers, samples, strict=True)]
    winner = centers.index(min(centers))
    allowed = max(centers) - min(centers) > max(.05 * max(centers), sum(spread))
    detail = row["metrics"]["selection_explanation"]
    if allowed:
        _require(detail["source"] == "history" and detail["selected_ranks"] == [winner]
                 and detail["reason"] == "historical_gain" and detail["candidates"] == [
                     dict(ranks=[i], projected_seconds=c) for i, c in enumerate(centers)]
                 and row["stored"]["predicted_s"] == centers[winner], "History does not match actual controls")
    else:
        _require(detail["source"] == "budget" and detail["selected_ranks"] == [0]
                 and not detail["candidates"], "Weak history displaced the fallback")


def _totals(groups, arms):
    result = {}
    for arm in arms:
        rows = [g[arm] for g in groups]
        gaps = [100 * (r["wall_s"] / min(g[a]["wall_s"] for a in ("cpu", "mps")) - 1)
                for r, g in zip(rows, groups, strict=True)]
        result[arm] = dict(jobs=len(rows), total_s=sum(r["wall_s"] for r in rows),
                           selection_s=sum(r["phases_s"]["selection"] for r in rows),
                           training_s=sum(r["phases_s"]["training"] for r in rows),
                           median_gap_pct=median(gaps), worst_gap_pct=max(gaps),
                           cpu=sum(r["metrics"]["devices"] == ["cpu"] for r in rows),
                           history_hits=sum(r["metrics"]["selection"] == "history" for r in rows))
    return result


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Missing import preparation or version")
    seen = {"local": set(), "isolated": set()}
    train = {n: [] for n in LENGTHS}
    held = {n: [] for n in LENGTHS}
    for case, (index, steps, seed, order) in zip(data["cases"], _schedule(), strict=True):
        group = case["runs"]
        _require(case["steps"] == steps and case["seed"] == seed and tuple(case["order"]) == order
                 and set(group) == set(order), "Missing or reordered comparison")
        for arm, row in group.items():
            _verify(row, arm, steps, seed)
            if row["stored"]:
                seen["isolated" if arm == "isolated" else "local"].add(_key(row))
        _require(_gap(group.values()) == case["validation_gap"] <= TOLERANCE, "Validation quality changed")
        if index < 3:
            train[steps].append(group)
        else:
            held[steps].append(group)
            _check_history(group["history"], train[steps])
            cached = group["cache"]["metrics"]["selection_explanation"]
            prior = train[steps][-1]["local"]["metrics"]["selection_explanation"]
            _require(cached["candidates"] == prior["candidates"] and cached["selected_ranks"] == prior["selected_ranks"],
                     "Cached evidence differs from the last local calibration")
    _require(all(len(keys) == 1 for keys in seen.values()) and seen["local"] != seen["isolated"],
             "Incompatible devices or unexpected sharing across execution modes")
    summary = {}
    for steps in LENGTHS:
        controls = _totals(train[steps], FIRST)
        later = _totals(held[steps], LATER)
        extra = controls["manual"]["total_s"] + controls["zero"]["total_s"]
        initial = train[steps][-1]["local"]["wall_s"]
        summary[str(steps)] = dict(initial=controls, holdout=later, control_collection_s=extra,
                                   history_including_collection_s=extra + later["history"]["total_s"],
                                   cache_initial_s=initial, cache_including_first_s=initial + later["cache"]["total_s"])
    return summary


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed trial accounting")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), preparation=prep, cases=[])
    for index, steps, seed, order in _schedule():
        group = {}
        for arm in order:
            row = _run(env, work, index, steps, seed, arm)
            _verify(row, arm, steps, seed)
            group[arm] = row
        gap = _gap(group.values())
        _require(gap <= TOLERANCE, "Unequal validation quality")
        data["cases"].append(dict(seed=seed, steps=steps, order=list(order), runs=group, validation_gap=gap))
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
