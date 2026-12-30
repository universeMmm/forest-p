"""Exercise history-only device reuse and expiry with four Transformer CLI jobs.

Run from the matching source distribution with forest-p[torch,load] installed.
No raw timing cache is configured. Three read-only previews check the live
decision, CPU-load isolation and a short lifetime without changing timestamps.
"""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.validate_preview import ROOT, _require, _state


TTL = .001
TOLERANCE = .0002
GROUPS = [[0], [0, 1]]


def _empty(preview):
    evidence = preview["plan"]["profile_reuse"]
    _require(preview["source"] == "budget" and preview["selected_ranks"] == [0]
             and preview["history"]["reason"] == "no_history" and not preview["history"]["observations"]
             and evidence["reason"] == "insufficient_profiles" and evidence["runs"] == 0
             and preview["estimate"]["profile_count"] == 0 and not preview["estimate"]["candidates"],
             "Unexpected evidence from expired or isolated history")


def _guarded(preview, key):
    from forest_p import _cpu_load
    from forest_p._device_selection import _digest

    status = preview["cpu_load"]["status"]
    host, = preview["cpu_load"]["hosts"]
    _require(_cpu_load.validate(host) and host["status"] == status, "Invalid CPU observation")
    if status == "clear":
        _require(preview["history_key"] == _digest((key, "cpu-clear-v1")), "CPU load history not isolated")
        _empty(preview)
    else:
        _require(preview["source"] == "load" and preview["reason"] == "cpu_" + status
                 and preview["selected_ranks"] == [0] and "history_key" not in preview
                 and "history" not in preview and "profile_reuse" not in preview["plan"]
                 and preview["estimate"]["profile_count"] == 0, "CPU guard used unverified timings")


def _verify_vote(preview, records, steps):
    """Check the vote and the read-only projections against both committed rows."""
    evidence, estimate = preview["plan"]["profile_reuse"], preview["estimate"]
    ranks = [r["ranks"] for r in records]
    ratios = [r["elapsed_s"] / r["predicted_s"] for r in records]
    drift = ranks[0] == ranks[1] and (min(ratios) >= 1.5 or max(ratios) <= .5)
    reason = evidence["reason"]
    if drift:
        _require(reason == "prediction_drift" and preview["history"]["invalidate"]
                 and estimate["profile_count"] == 0 and not estimate["candidates"], "Missed prediction drift")
    else:
        _require(not preview["history"]["invalidate"] and evidence["runs"] == estimate["profile_count"] == 2
                 and evidence["source_steps"] == [steps, steps] and evidence["trial_winners"] == ranks
                 and [r["ranks"] for r in estimate["candidates"]] == GROUPS, "Mismatched calibration evidence")
        for i, candidate in enumerate(estimate["candidates"]):
            times = []
            for record in records:
                raw = record["calibration"]["candidates"][i]
                first, *warm = raw["step_seconds"]
                _require(raw["ranks"] == GROUPS[i] and len(warm) == 3, "Invalid trial")
                times.append(raw["setup_seconds"] + first + (steps - 1) * median(warm))
            _require(candidate["projected_seconds"] == median(times), "Wrong historical time projection")
        if ranks[0] != ranks[1]:
            _require(reason == "profile_disagreement", "Missed conflicting calibration votes")
        else:
            _require(reason in ("accepted", "projection_drift", "uncertain_profile_gain"), "Invalid vote")
    expected = ("profiles", ranks[0]) if reason == "accepted" else ("budget", [0])
    _require((preview["source"], preview["selected_ranks"]) == expected, "Unexpected reuse decision")
    return reason


def _quality(jobs):
    values = [job["validation"] for job in jobs]
    _require(len(values) == 4 and all(math.isfinite(v) for v in values), "Invalid validation losses")
    gap = max(values) - min(values)
    _require(gap <= TOLERANCE, "Reused and expired decisions changed validation quality")
    return gap


def _exercise(work, accelerator, steps):
    from forest_p import _selection_history as history

    devices = [accelerator, "cpu"]
    command = [sys.executable, "-B", "examples/train_transformer.py", "--cluster", "--accelerator-primary",
               "--steps", str(steps), "--probe-repeats", "3", "--history-dir", str(work)]
    reuse = ["--reuse-calibrations", "--probe-budget-seconds", "0"]
    expired = [*reuse, "--max-age-seconds", str(TTL)]

    def invoke(flags):
        start = time.perf_counter()
        result = json.loads(subprocess.check_output([*command, *flags], cwd=ROOT))
        result["wall_s"] = time.perf_counter() - start
        return result

    def preview(flags):
        before = _state(work)
        result = invoke([*flags, "--preview-devices"])
        _require(before == _state(work) and result["preview"] and not result["cache_written"]
                 and result["plan"]["completed_candidates"] == 0 and result["estimate"]["steps"] == steps
                 and [r["device"] for r in result["roster"]] == devices and result["groups"] == GROUPS,
                 "Preview changed history or used an unexpected topology")
        return result

    jobs, records = [], []

    def train(flags, plan=None):
        job = invoke(flags)
        with closing(history._connect(sqlite3, work, write=False)) as db:
            rows = db.execute("SELECT digest, steps, ranks, source, elapsed, predicted, calibration, failure "
                              "FROM launches ORDER BY rowid").fetchall()
        _require(len(rows) == len(jobs) + 1, "Missing or duplicate history commit")
        key, count, group, source, elapsed, predicted, encoded, failure = rows[-1]
        ranks = [int(i) for i in group.split(",")]
        _require(failure is None and job["selection"] == source and steps == count == job["steps"]
                 and ranks in GROUPS and job["devices"] == [devices[i] for i in ranks]
                 and 0 < elapsed <= job["wall_s"] and (not records or key == records[0]["key"])
                 and job["history_write"] == dict(status="recorded", reason="committed", full_calibration=plan is None),
                 "Training and stored feedback differ")
        if plan is None:
            _require(source == "measured" and job["completed_candidates"] == 2 and encoded and predicted > 0,
                     "Incomplete calibration")
        else:
            _require(source == plan["source"] and key == plan["history_key"] and ranks == plan["selected_ranks"]
                     and job["profile_reuse"] == plan["plan"]["profile_reuse"]
                     and job["completed_candidates"] == 0 and encoded is None,
                     "Launch diverged from the preview or recalibrated")
        jobs.append(job)
        records.append(dict(key=key, ranks=ranks, source=source, elapsed_s=elapsed, predicted_s=predicted,
                            calibration=json.loads(encoded) if encoded else None))

    for _ in range(2):
        train(["--calibrate"])
    fresh = preview(reuse)
    _require(fresh["history_key"] == records[0]["key"], "Unexpected calibration key")
    reason = _verify_vote(fresh, records, steps)
    guarded = preview([*reuse, "--check-cpu-load"])
    _guarded(guarded, fresh["history_key"])
    train(reuse, fresh)
    stale = preview(expired)
    _require(stale["history_key"] == fresh["history_key"], "Changed key instead of expiring timings")
    _empty(stale)
    train(expired, stale)
    return dict(protocol="transformer-direct-reuse-v1", passed=True, accelerator=accelerator, steps=steps,
                reuse_reason=reason, direct_reuse_observed=reason == "accepted", max_age_seconds=TTL,
                validation_difference=_quality(jobs), tolerance=TOLERANCE, jobs=jobs, records=records,
                fresh=fresh, guarded=guarded, expired=stale)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", required=True, choices=("mps", "cuda:0"))
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 4 or args.output.exists():
        parser.error("Choose at least 4 steps and a new report path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="forest-reuse-") as directory:
        result = _exercise(Path(directory), args.accelerator, args.steps)
    write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(result["reuse_reason"], result["guarded"]["cpu_load"]["status"], result["validation_difference"])


if __name__ == "__main__":
    main()
