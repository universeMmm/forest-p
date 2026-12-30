"""Single-host end-to-end comparison on the same small Transformer input.

Each CLI invocation gets a fresh process. Prior calibration databases are
copied while closed, before starting the timer. Reversing the execution order
does not turn identical training data into independent statistical samples.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ARMS = ("cpu", "mps", "zero", "robust", "observed", "reuse")
SHORT = 96
STEPS = 512


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _run(history, arm):
    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B", str(script), "--steps", str(SHORT if arm == "collect" else STEPS)]
    if arm in ("mps", "cpu"):
        command += ["--device", arm]
    else:
        command += ["--cluster", "--history-dir", str(history), "--explain-selection"]
        if arm == "collect":
            command += ["--calibrate"]
        elif arm in ("zero", "reuse"):
            command += ["--probe-budget-seconds", "0"]
            if arm == "reuse":
                command += ["--reuse-calibrations"]
        else:
            command += ["--probe-payback", arm, "--probe-budget-seconds", "60"]
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    start = perf_counter()
    out = subprocess.run(command, env=env, stdout=subprocess.PIPE, check=True)
    duration = perf_counter() - start
    record = json.loads(out.stdout)
    print(arm, round(duration, 3), record["devices"], record["validation"], file=sys.stderr, flush=True)
    return dict(arm=arm, wall_s=duration, metrics=record)


def measure():
    with TemporaryDirectory(prefix="forest-observed-") as folder:
        root = Path(folder)
        prior = root / "prior"
        short = [_run(prior, "collect") for _ in range(2)]
        rounds = []
        for index, order in enumerate((ARMS, ARMS[::-1])):
            runs = []
            for arm in order:
                work = root / f"{index}-{arm}"
                if arm in ("observed", "robust", "reuse"):
                    shutil.copytree(prior, work)
                runs.append(_run(work, arm))
            rounds.append(runs)
    return dict(protocol="transformer-copy-payback-v1", prior=short, rounds=rounds)


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 < value < 1e6


def _validate(run, arm):
    m = run["metrics"]
    _require(run["arm"] == arm and _seconds(run["wall_s"]) and _seconds(m["validation"])
             and m["steps"] == (SHORT if arm == "collect" else STEPS), "Unexpected work or duration")
    if arm in ("cpu", "mps"):
        _require(m["devices"] == [arm], "Wrong fixed device")
        return
    detail = m["selection_explanation"]
    groups = (["mps"], ["cpu"], ["mps", "cpu"])
    actual = detail["actual"]
    _require(m["devices"] in groups and m["selection"] == detail["source"]
             and m["devices"] == [("mps", "cpu")[i] for i in detail["selected_ranks"]]
             and detail["fallback_ranks"] == [0] and actual["steps"] == m["steps"]
             and _seconds(actual["training_seconds"]) and _seconds(detail["selection_seconds"])
             and actual["training_seconds"] <= actual["elapsed_seconds"]
             and actual["elapsed_seconds"] + detail["selection_seconds"] <= run["wall_s"],
             "Incompatible training or selection")
    if arm == "collect":
        _require(m["selection"] == "measured" and m["history_write"]["full_calibration"]
                 and len(detail["candidates"]) == 3, "Incomplete calibration")
    elif arm in ("robust", "observed"):
        _require(m["probe_payback"] == arm and m["selection"] in ("budget", "measured"),
                 "Unexpected probe path")
    else:
        _require(m["selection"] in (("profiles", "budget") if arm == "reuse" else ("budget",)),
                 "Zero budget used for a new trial")


def check(data):
    _require(data["protocol"] == "transformer-copy-payback-v1"
             and len(data["prior"]) == len(data["rounds"]) == 2, "Missing comparison")
    for run in data["prior"]:
        _validate(run, "collect")
    prior_cost = sum(run["wall_s"] for run in data["prior"])
    losses = [run["metrics"]["validation"] for run in data["prior"]]
    prior_gap = max(losses) - min(losses)
    times = {arm: [] for arm in ARMS}
    gaps = {arm: [] for arm in ARMS}
    losses = []
    for runs, order in zip(data["rounds"], (ARMS, ARMS[::-1]), strict=True):
        for run, arm in zip(runs, order, strict=True):
            _validate(run, arm)
            times[arm].append(run["wall_s"])
            losses.append(run["metrics"]["validation"])
        best = min(times["cpu"][-1], times["mps"][-1])
        for arm in ARMS:
            gaps[arm].append(100 * (times[arm][-1] / best - 1))
    gap = max(losses) - min(losses)
    _require(max(gap, prior_gap) <= 2e-4, "Validation mismatch")
    summary = {}
    for arm in ARMS:
        total = sum(times[arm])
        saving = sum(times["zero"]) - total
        fee = prior_cost if arm in ("robust", "observed", "reuse") else 0.
        summary[arm] = dict(wall_s=times[arm], total_s=total, saved_vs_zero_s=saving,
                            including_collection_saved_s=saving - fee, median_gap_pct=median(gaps[arm]),
                            worst_gap_pct=max(gaps[arm]))
    return dict(protocol=data["protocol"], prior=data["prior"], rounds=data["rounds"], passed=True,
                prior_cost_s=prior_cost, prior_gap=prior_gap, validation_gap=gap, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Run 14 jobs with one MPS device and a CPU.")
    action.add_argument("--check", type=Path, help="Recompute totals without training.")
    args = parser.parse_args()
    if args.check:
        data = json.loads(args.check.read_bytes())
        result = check(data)
        _require(result == data, "Inconsistent comparison summary")
    else:
        _require(not args.output.exists(), "Output already exists")
        result = check(measure())
        with args.output.open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
