"""Compare isolation, single-worker dispatch and reuse in fresh Python processes.

Run with an installed wheel, one MPS device and the matching example script.
The checker only needs Python's standard library and the companion source tree.
"""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "transformer-single-launch-v1"
STEPS, SHORT = 512, 96
PRIOR, HOLDOUT = (55741, 55742), (55751, 55752)
MODES = ("spawn", "inline")
ARMS = ("cpu", "mps", "spawn_cpu", "inline_cpu", "spawn_zero", "inline_zero", "spawn_reuse", "inline_reuse")
CLOCKS = ("script_start", "imports_end", "launch_start", "worker_start", "worker_end", "launcher_end")
TOLERANCE = 2e-4


def _positive(x):
    return type(x) in (float, int) and 0 < x < 1e6


def _phases(wall, m):
    trace = m["startup"]
    start, ready, launch, enter, leave, end = (trace[key] for key in CLOCKS)
    selection = m.get("selection_explanation", {}).get("selection_seconds", 0.)
    imports = trace["worker_import_s"]
    window, = m["timing_windows"]
    loop = window["training_seconds"]
    phases = dict(interpreter=start, imports=ready-start, prepare=launch-ready, selection=selection,
                  dispatch=enter-launch-selection-imports, worker_imports=imports, training=loop,
                  callback_other=leave-enter-loop, return_to_launcher=end-leave, exit=wall-end)
    _require(all(type(t) in (int, float) and 0 <= t < 1e6 for t in phases.values())
             and math.isclose(math.fsum(phases.values()), wall, abs_tol=1e-7),
             "Inconsistent single-host monotonic clocks")
    return phases


def _run(env, directory, seed, arm, count):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    mode, _, action = arm.partition("_")
    steps = SHORT if action == "collect" else STEPS
    cmd = [sys.executable, "-B", str(script), "--trace-startup", "--steps", str(steps),
           "--seed", str(seed), "--timing-window-steps", str(STEPS)]
    if not action:
        cmd.extend(("--device", arm))
    else:
        cmd.extend(("--cluster", "--history-dir", str(directory)))
        if mode == "inline":
            cmd.append("--inline-single")
        if action == "collect":
            cmd.append("--calibrate")
        else:
            cmd.extend(("--probe-budget-seconds", "0"))
            if action == "cpu":
                cmd.extend(("--fixed-device", "cpu"))
            if action == "reuse":
                cmd.append("--reuse-calibrations")
    started = perf_counter()
    out = subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE)
    wall = perf_counter() - started
    m = json.loads(out.stdout)
    trace = m["startup"]
    # The same-host monotonic origin is unnecessary in the shared report.
    for field in CLOCKS:
        trace[field] -= started
    stored = _stored(directory, count, trace["history_key"]) if action else None
    print(seed, arm, m["devices"], m["selection"], round(wall, 3), file=sys.stderr, flush=True)
    return dict(arm=arm, seed=seed, wall_s=wall, phases_s=_phases(wall, m), metrics=m, stored=stored)


def _verify(row, seed, arm):
    mode, _, action = arm.partition("_")
    m, saved = row["metrics"], row["stored"]
    trace = m["startup"]
    devices, source = m["devices"], m["selection"]
    steps = SHORT if action == "collect" else STEPS
    window, = m["timing_windows"]
    _require(row["seed"] == trace["seed"] == seed and row["arm"] == arm and _positive(row["wall_s"])
             and m["steps"] == steps == window["last_step"] == window["optimizer_steps"]
             and window["first_step"] == 1 and sum(window["samples_by_rank"]) == 7 * steps
             and len(window["samples_by_rank"]) == len(devices) and _positive(window["training_seconds"])
             and _positive(m["validation"]) and _positive(m["loss"]) and trace["threads"] == 4
             and row["phases_s"] == _phases(row["wall_s"], m), "Changed workload, seed, timings or thread count")
    expected = ("direct" if not action else "spawn" if len(devices) > 1 else mode)
    _require(trace["execution"] == expected and
             (_positive(trace["worker_import_s"]) if expected == "spawn" else trace["worker_import_s"] == 0.),
             "Worker isolation does not match observed execution")
    if not action:
        _require(devices == [arm] and source is None and saved is None and "selection_explanation" not in m,
                 "Wrong single-device control")
        return
    detail = m["selection_explanation"]
    actual = detail["actual"]
    key = trace["history_key"]
    _require(type(key) is str and len(key) == 64 and set(key) <= set("0123456789abcdef")
             and devices in (["cpu"], ["mps"], ["mps", "cpu"])
             and devices == [["mps", "cpu"][rank] for rank in detail["selected_ranks"]]
             and saved["source"] == detail["source"] == source and saved["ranks"] == detail["selected_ranks"]
             and actual["steps"] == saved["steps"] == steps and _positive(detail["selection_seconds"])
             and actual["training_seconds"] == window["training_seconds"]
             and actual["training_seconds"] <= actual["elapsed_seconds"] == saved["elapsed_s"]
             and actual["elapsed_seconds"] + detail["selection_seconds"] <= trace["launcher_end"] - trace["launch_start"]
             and m["history_write"]["status"] == "recorded", "Mismatch between history, selection and training")
    if len(devices) == 1:
        runtime = detail["execution"]
        times = [runtime[k + "_seconds"] for k in ("dispatch", "callback", "return")]
        _require(runtime["mode"] == expected and all(t >= 0 for t in times)
                 and math.isclose(sum(times), actual["elapsed_seconds"], abs_tol=1e-7)
                 and times[0] >= trace["worker_import_s"] and times[1] >= trace["worker_end"] - trace["worker_start"],
                 "The worker clock and launcher clock disagree")
    else:
        _require("execution" not in detail, "Unexpected single-worker clock for a group")
    if action == "collect":
        _require(source == "measured" and m["history_write"]["full_calibration"] and saved["calibration_sha256"]
                 and [p["ranks"] for p in detail["candidates"]] == [[0], [1], [0, 1]], "Incomplete calibration")
    elif action == "cpu":
        _require(source == "manual" and devices == ["cpu"], "Pinned CPU changed")
    elif action == "zero":
        _require(source == "budget" and devices == ["mps"], "Wrong cold fallback")
    else:
        _require(source in ("profiles", "budget") and
                 (source != "budget" or devices == ["mps"]), "Reuse must not trigger paid measurement")


def _key(row):
    return row["metrics"]["startup"]["history_key"]


def _gap(rows):
    values = [r["metrics"]["validation"] for r in rows]
    return max(values) - min(values)


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["steps"] == STEPS
             and data["short_steps"] == SHORT and set(data["calibration"]) == set(MODES)
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Unexpected launch protocol or incomplete import preparation")
    histories = {}
    for mode, prior in data["calibration"].items():
        for seed, row in zip(PRIOR, prior, strict=True):
            _verify(row, seed, mode + "_collect")
        histories[mode] = _key(prior[0])
        _require(histories[mode] == _key(prior[1]) and
                 len({r["stored"]["calibration_sha256"] for r in prior}) == 2, "Mismatched prior trials")
    _require(len(set(histories.values())) == 2, "Execution modes unexpectedly shared a history key")
    for index in range(2):
        _require(_gap([data["calibration"][m][index] for m in MODES]) <= TOLERANCE, "Prior quality changed")
    best = []
    for index, (case, seed) in enumerate(zip(data["rounds"], HOLDOUT, strict=True)):
        runs = case["runs"]
        order = ARMS if index == 0 else ARMS[::-1]
        _require(case["seed"] == seed and tuple(case["order"]) == order and set(runs) == set(ARMS),
                 "Missing or out-of-order controls")
        for arm, row in runs.items():
            _verify(row, seed, arm)
            mode, _, action = arm.partition("_")
            if action in ("zero", "reuse"):
                _require(_key(row) == histories[mode], "Unmatched workload or execution mode")
        _require(_gap(runs.values()) == case["validation_gap"] <= TOLERANCE, "Holdout quality changed")
        best.append(min(runs[arm]["wall_s"] for arm in ("cpu", "mps")))
    summary = {}
    for arm in ARMS:
        rows = [case["runs"][arm] for case in data["rounds"]]
        costs = [r["wall_s"] for r in rows]
        gaps = [100 * (v / baseline - 1) for v, baseline in zip(costs, best, strict=True)]
        mode, _, action = arm.partition("_")
        charge = sum(r["wall_s"] for r in data["calibration"][mode]) if action == "reuse" else 0.
        phases = {name: median(r["phases_s"][name] for r in rows) for name in rows[0]["phases_s"]}
        summary[arm] = dict(total_s=sum(costs), collection_s=charge, median_gap_pct=median(gaps),
                            worst_gap_pct=max(gaps), median_phases_s=phases)
    return summary


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, preparation = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    histories = {mode: work / ("prior-" + mode) for mode in MODES}
    prior = {mode: [] for mode in MODES}
    for i, seed in enumerate(PRIOR):
        for mode in MODES if i == 0 else MODES[::-1]:
            prior[mode].append(_run(env, histories[mode], seed, mode + "_collect", i+1))
    rounds = []
    for index, seed in enumerate(HOLDOUT):
        order = list(ARMS if index == 0 else ARMS[::-1])
        runs = {}
        for arm in order:
            mode, _, action = arm.partition("_")
            directory = work / f"{index}-{arm}"
            if action == "reuse":
                shutil.copytree(histories[mode], directory)
            runs[arm] = _run(env, directory, seed, arm, 3 if action == "reuse" else 1)
        rounds.append(dict(seed=seed, order=order, runs=runs, validation_gap=_gap(runs.values())))
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), preparation=preparation,
                steps=STEPS, short_steps=SHORT, calibration=prior, rounds=rounds)
    return dict(data, passed=True, summary=_summary(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New report for one MPS device and one CPU.")
    mode.add_argument("--check", type=Path, help="Recompute the report without starting any workers.")
    args = parser.parse_args()
    if args.check:
        data = _load(args.check)
        _require(data["passed"] is True and data["summary"] == _summary(data), "Unexpected summary")
        print(json.dumps(data, allow_nan=False))
    else:
        _require(not args.output.exists(), "Please choose a new report path")
        with TemporaryDirectory(prefix="forest-single-") as folder:
            data = measure(Path(folder))
        write_json_atomic(args.output, data, overwrite=False, indent=2, trailing_newline=True)
        print("Verified two model seeds and four independent prior calibrations")


if __name__ == "__main__":
    main()
