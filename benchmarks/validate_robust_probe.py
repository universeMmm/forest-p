"""Check robust preview accounting against two real Transformer launches.

Use an installed forest-p wheel and its matching source distribution.
Only the two explicit calibrations train. Repetitions in the dry runs are
an assumption to get past the update-count gate for short training jobs.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_errors(preview, records):
    estimate = preview["estimate"]
    _require(estimate["source"] == "history" and estimate["profile_count"] == 2
             and estimate["robust_savings"] == preview["plan"]["cost_prior"]["robust_savings"],
             "Expected the same pair of real calibrations in the cost gate and preview")
    row, = estimate["robust_savings"]
    _require(row["ranks"] == [0, 1] and preview["fallback_ranks"] == [0], "Unexpected comparison")
    remaining = row["median_saving_seconds"] - row["saving_mad_seconds"]
    for name, ranks, sign in (("candidate_error", [0, 1], 1), ("fallback_error", [0], -1)):
        values = [r["elapsed_s"] - r["predicted_s"] for r in records
                  if r["ranks"] == ranks and r["steps"] == estimate["steps"]]
        error = median(values) if values else None
        penalty = max(0., sign * error) if values else 0.
        _require(row[name] == dict(runs=len(values), median_error_seconds=error, penalty_seconds=penalty),
                 f"Wrong error accounting for {name}")
        remaining -= penalty
    reason = "no_majority" if row["wins"] <= 1 else "uncertain_saving" if remaining <= 0 else "supported"
    _require(row["reason"] == reason and row["saving_seconds"] == estimate["saving_per_run_seconds"]
             == (remaining if reason == "supported" else 0.), "Unexpected robust savings")


def _exercise(work, accelerator, steps):
    import torch
    from benchmarks.run_calibration_agreement import _stored
    from benchmarks.validate_preview import _state
    from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate, worker
    from forest_p.cluster import AutoDevices, launch, preview_devices
    from forest_p.training import TrainingJob

    history = work / "history"
    store = torch.distributed.FileStore(str(work / "store"), -1)
    # Two groups x four updates must cost strictly less than 5% of projected work.
    runs = 160 // steps + 1

    def setup(length, cache, *, force=False):
        job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate, seed=120,
                          steps=length, batch_size=BATCH_SIZE, microbatch_size=2, dynamic=True)
        policy = AutoDevices(job.probe, length, "copy-robust-v1", root_node=0, accelerator_primary=True,
                             inline_single=True, history_dir=history, cache_dir=work / cache, repeats=3,
                             max_probe_fraction=None if force else .25, probe_budget_seconds=60.,
                             probe_payback="robust", expected_runs=runs)
        return job, policy

    def preview(length, cache):
        _, policy = setup(length, cache)
        result = preview_devices(policy, store_kind="file", host="local")
        _require(result["preview"] and not result["cache_written"] and result["plan"]["completed_candidates"] == 0
                 and result["estimate"]["steps"] == length, "Unexpected preview execution or duration")
        return result

    initial = preview(steps, "empty")
    _require([r["device"] for r in initial["roster"]] == [accelerator, "cpu"]
             and initial["groups"] == [[0], [0, 1]] and initial["source"] == "pending",
             "Expected one requested accelerator and CPU with a cold probe pending")
    key = initial["history_key"]
    records = []
    for index, label in enumerate(("first", "second"), 1):
        job, policy = setup(steps, label, force=True)
        path = work / (label + ".json")
        start = perf_counter()
        result = launch(worker, args=(job, path), device_selection=policy, store=store, host="local", prefix=label)
        elapsed = perf_counter() - start
        decision = result.selection
        metrics = json.loads(path.read_bytes())
        _require(decision["source"] == "measured" and decision["cache_written"]
                 and decision["history_key"] == key and decision["history_write"]["full_calibration"]
                 and decision["plan"]["completed_candidates"] == 2, "Incomplete calibration")
        record = _stored(history, index, key)
        ranks = decision["selected_ranks"]
        chosen = next(c for c in decision["candidates"] if c["ranks"] == ranks)
        _require(record["steps"] == metrics["steps"] == steps and record["source"] == "measured"
                 and record["ranks"] == ranks and record["calibration_sha256"]
                 and record["predicted_s"] == chosen["projected_seconds"] and 0 < record["elapsed_s"] <= elapsed,
                 "Training, selected prediction and history disagree")
        records.append(dict(record, metrics=metrics, launch_s=elapsed, calibration_s=decision["calibration_seconds"],
                            error_s=record["elapsed_s"] - record["predicted_s"]))

    before = _state(work)
    same = preview(steps, "empty")
    different = preview(steps + 1, "empty")
    cached = preview(steps, "second")
    _require(_state(work) == before, "Preview changed local evidence")
    previews = (same, different, cached)
    _require(all(p["history_key"] == key for p in previews), "Preview workload changed")
    gap = abs(records[0]["metrics"]["validation"] - records[1]["metrics"]["validation"])
    _require(gap <= 2e-4, "Validation mismatch between identical jobs")
    ratios = [r["elapsed_s"] / r["predicted_s"] for r in records]
    drift = records[0]["ranks"] == records[1]["ranks"] and (min(ratios) >= 1.5 or max(ratios) <= .5)
    if drift:
        _require(all(p["history"]["reason"] == "prediction_drift" and p["history"]["invalidate"]
                     and "robust_savings" not in p["estimate"] for p in previews)
                 and cached["source"] != "cache", "Repeated errors failed to invalidate evidence")
    else:
        _verify_errors(same, records)
        _verify_errors(different, records)
        _require(cached["source"] == "cache" and cached["selected_ranks"] == records[-1]["ranks"]
                 and cached["estimate"]["profile_source"] == "cache"
                 and "robust_savings" not in cached["estimate"], "Expected a direct cache hit")
    return dict(protocol="transformer-robust-preview-v1", accelerator=accelerator, steps=steps,
                expected_runs=runs, records=records, validation_difference=gap,
                same=same, different=different, cached=cached, passed=not drift,
                status="prediction_drift" if drift else "verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 4 or args.output.exists():
        parser.error("Choose at least 4 steps and a new output file")
    from benchmarks.report import write_json_atomic

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        report = _exercise(Path(temporary), args.accelerator, args.steps)
    write_json_atomic(args.output, report, overwrite=False, indent=2, trailing_newline=True)
    print(report["status"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
