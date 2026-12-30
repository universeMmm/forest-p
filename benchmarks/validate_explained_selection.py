"""Check in-launch device explanations on the installed Transformer example.

Run from the matching source distribution with forest-p[torch], one accelerator
and a CPU. Four launches use the same batches and window boundaries. No separate
preview, SQLite history, performance threshold or particular winner is required.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.validate_preview import ROOT, _require, _state


WINDOW = 8
TOLERANCE = .0002
GROUPS = [[0], [0, 1]]


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _equal(value, expected):
    _require(_number(value) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-9),
             "Inconsistent explanation timing")


def _forecast(profiles, steps):
    """Reconstruct both candidate costs directly from the raw timing cache."""
    _require([row["ranks"] for row in profiles] == GROUPS, "Expected one accelerator and one CPU")
    estimates = []
    for row in profiles:
        raw, setup = row["step_seconds"], row["setup_seconds"]
        _require(len(raw) == 4 and all(_number(x) and x > 0 for x in [setup, *raw]), "Incomplete trial")
        typical = median(raw[1:])
        duration = raw[0] + (steps - 1) * typical
        noise = (steps - 1) * median(abs(x - typical) for x in raw[1:])
        estimates.append(dict(ranks=row["ranks"], training_seconds=duration, setup_seconds=setup,
                              root_cost_seconds=0., projected_seconds=setup + duration, uncertainty_seconds=noise))
    single, joint = estimates
    saving = single["projected_seconds"] - joint["projected_seconds"]
    margin = max(.05 * single["projected_seconds"], single["uncertainty_seconds"] + joint["uncertainty_seconds"])
    return estimates, joint if saving > margin else single


def _windows(job, steps):
    windows = job["timing_windows"]
    starts = range(0, steps, WINDOW)
    _require(len(windows) == len(starts), "Missing timing windows")
    for start, row in zip(starts, windows):
        end = min(start + WINDOW, steps)
        samples = row["samples_by_rank"]
        _require(row["first_step"] == start + 1 and row["last_step"] == end
                 and row["optimizer_steps"] == end - start and len(samples) == len(job["devices"])
                 and all(type(n) is int and n >= 0 for n in samples) and sum(samples) == 7 * (end - start)
                 and _number(row["training_seconds"]) and row["training_seconds"] > 0,
                 "Invalid Transformer window or allocation")
    return math.fsum(row["training_seconds"] for row in windows)


def _check_detail(job, ranks, steps, training, forecasts, winner):
    detail = job["selection_explanation"]
    actual = detail["actual"]
    elapsed, other = actual["elapsed_seconds"], actual["other_seconds"]
    cost = detail["selection_seconds"]
    _require(detail["source"] == job["selection"] and detail["selected_ranks"] == ranks
             and detail["fallback_ranks"] == [0] and detail["projected_steps"] == actual["steps"] == steps
             and detail["prior_count"] == 0 and not detail["prior_candidates"]
             and _number(cost) and cost >= 0 and _number(other) and other >= 0 and _number(elapsed)
             and cost + elapsed <= job["wall_s"], "Wrong selection or launch duration")
    _equal(actual["training_seconds"], training)
    _equal(elapsed, training + other)
    if job["selection"] == "budget":
        _require(detail["comparison_status"] == "no_forecast" and detail["error"] is None
                 and detail["vs_fallback"] is None and not detail["candidates"], "Fabricated budget forecast")
        return
    _require(detail["comparison_status"] == "components"
             and [c["ranks"] for c in detail["candidates"]] == GROUPS, "Missing component forecast")
    for observed, expected in zip(detail["candidates"], forecasts):
        for key in expected.keys() - {"ranks"}:
            _equal(observed[key], expected[key])
    gain = forecasts[0]["projected_seconds"] - winner["projected_seconds"]
    _equal(detail["vs_fallback"]["projected_saving_seconds"], gain)
    _equal(detail["vs_fallback"]["after_selection_seconds"], gain - cost)
    error = detail["error"]
    _equal(error["training_seconds"], training - winner["training_seconds"])
    _equal(error["other_seconds"], other - winner["setup_seconds"])
    _equal(error["aggregation_seconds"], 0.)
    _equal(error["elapsed_seconds"], elapsed - winner["projected_seconds"])
    _equal(error["elapsed_seconds"], error["training_seconds"] + error["other_seconds"] + error["aggregation_seconds"])


def _verify(jobs, profiles, accelerator, steps):
    forecasts, winner = _forecast(profiles, steps)
    devices = [accelerator, "cpu"]
    _require([j["selection"] for j in jobs] == ["measured", "cache", "cache", "budget"],
             "Expected a full calibration, two cache hits and a direct baseline")
    for index, job in enumerate(jobs):
        ranks = [0] if index == 3 else winner["ranks"]
        _require(job["devices"] == [devices[r] for r in ranks] and job["steps"] == steps
                 and job["completed_candidates"] == (2 if index == 0 else 0) and "history_write" not in job
                 and _number(job["loss"]) and _number(job["validation"]) and _number(job["wall_s"]),
                 "Invalid training result or unexpected selection")
        training = _windows(job, steps)
        _require(training <= job["wall_s"], "Invalid training duration")
        if index == 2:
            _require("selection_explanation" not in job, "Explanation enabled by default")
        else:
            _check_detail(job, ranks, steps, training, forecasts, winner)
    values = [j["validation"] for j in jobs]
    gap = max(values) - min(values)
    _require(gap <= TOLERANCE, "Validation losses disagree")
    return gap


def _exercise(work, accelerator, steps):
    command = [sys.executable, "-B", "examples/train_transformer.py", "--cluster", "--accelerator-primary",
               "--steps", str(steps), "--timing-window-steps", str(WINDOW), "--probe-repeats", "3"]
    cache = ["--cache-dir", str(work)]
    direct = ["--probe-budget-seconds", "0"]
    jobs = []

    def train(*flags):
        start = time.perf_counter()
        job = json.loads(subprocess.check_output([*command, *flags], cwd=ROOT))
        job["wall_s"] = time.perf_counter() - start
        jobs.append(job)

    _require(not any(work.iterdir()), "A new cache directory is required")
    train(*cache, "--calibrate", "--explain-selection")
    files = list(work.glob("*.json"))
    _require(len(files) == 1, "Missing or ambiguous calibration file")
    profiles = json.loads(files[0].read_bytes())["profiles"]
    before = _state(work)
    train(*cache, *direct, "--explain-selection")
    train(*cache, *direct)
    train(*direct, "--explain-selection")
    _require(_state(work) == before, "Training rewrote the timing cache")
    gap = _verify(jobs, profiles, accelerator, steps)
    return dict(protocol="transformer-selection-explanation-v1", passed=True, accelerator=accelerator, steps=steps,
                timing_window_steps=WINDOW, validation_difference=gap, tolerance=TOLERANCE, jobs=jobs,
                profiles=profiles, cache_hits=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", required=True, choices=("mps", "cuda:0"))
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 4 or args.output.exists() or args.output.is_symlink():
        parser.error("Choose at least four steps and a new report path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="forest-explain-") as folder:
        result = _exercise(Path(folder), args.accelerator, args.steps)
    write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(result["jobs"][0]["devices"], result["cache_hits"], result["validation_difference"])


if __name__ == "__main__":
    main()
