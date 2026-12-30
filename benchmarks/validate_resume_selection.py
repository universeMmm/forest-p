"""Check real cached choices, local checkpoint routing and failure isolation.

Requires a host with an accelerator and CPU, and an installed torch extra.
All files, including the deliberately conflicting snapshots, are temporary.
Each duration covers cluster.launch, including preflight and worker startup.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate, worker
from forest_p.cluster import AutoDevices, launch
from forest_p.training import Checkpoints, TrainingJob


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _snapshot(folder):
    return {p.relative_to(folder): sha256(p.read_bytes()).digest() for p in folder.rglob("*") if p.is_file()}


def _conflict(ctx, job, path):
    # The same workload has a completed checkpoint. Starting over in its
    # directory must be rejected. Check the route before provoking the error.
    if ctx.membership.selection["source"] != "cache":
        raise ValueError("Expected a raw cache hit before the failure")
    worker(ctx, job, path)


def _exercise(work):
    cache, other, history = work / "timings", work / "new", work / "history"
    store = torch.distributed.FileStore(str(work / "store"), -1)
    outcomes = {}

    def run(name, steps, *, previous=None, resume=False, fixed=None, measure=False, folder=cache,
            entry=worker, record=True):
        path = work / (name + ".json")
        spec = Checkpoints(work / (previous or name), "copy-check-v1", interval=2, resume=resume)
        job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate, seed=120,
                          steps=steps, batch_size=BATCH_SIZE, microbatch_size=2, dynamic=False, checkpoints=spec)
        policy = AutoDevices(job.probe, job.steps, "copy-check-v1", fixed_ranks=fixed, cache_dir=folder,
                             history_dir=history if record else None, inline_single=True,
                             max_probe_fraction=None if measure else .25, probe_budget_seconds=60. if measure else 0.)
        start = perf_counter()
        result = launch(entry, args=(job, path), device_selection=policy, store=store, host="local", prefix=name)
        elapsed = perf_counter() - start
        selection = result.selection
        metrics = json.loads(path.read_bytes())
        diagnostics = selection.get("history", {})
        outcomes[name] = dict(metrics, launch_seconds=elapsed, source=selection["source"],
                              completed_candidates=selection["plan"]["completed_candidates"],
                              completed_steps=selection.get("completed_steps"),
                              history_write=selection.get("history_write"), history_reason=diagnostics.get("reason"),
                              discard_cache=diagnostics.get("discard_cache", False))
        return selection

    initial = run("original", 12, measure=True)
    _require(initial["source"] == "measured" and initial["cache_written"],
             "A measured comparison between CPU and accelerator is required")
    _require(initial["history_write"]["full_calibration"], "Unable to store the initial calibration")
    picked = initial["selected_ranks"]
    # Pick a real, different device. Its compact rank in the snapshot is zero.
    alternate = next(r for r in initial["roster"] if [r["rank"]] != picked)
    fixed = (alternate["rank"],)
    run("baseline", 12, fixed=fixed, record=False)
    run("prefix", 8, fixed=fixed, record=False)
    original = _snapshot(cache)
    records = _snapshot(history)
    for label, added in (("resume", 4), ("finished", 0)):
        route = run(label, 12, previous="prefix", resume=True, measure=True)
        row = outcomes[label]
        _require(route["source"] == "checkpoint" and route["selected_ranks"] == list(fixed)
                 and row["completed_candidates"] == 0 and row["devices"] == [alternate["device"]]
                 and row["completed_steps"] == added and row["resumed_from_step"] == 12 - added
                 and row["history_write"] == dict(status="skipped", reason="partial_training",
                                                  completed_steps=added, full_calibration=False),
                 "A resumed job was probed, moved or counted as complete")
        _require(_snapshot(cache) == original and _snapshot(history) == records, "Restart changed timing evidence")
    gap = max(abs(outcomes[t][m] - outcomes["baseline"][m])
              for m in ("loss", "validation") for t in ("resume", "finished"))
    _require(gap <= 2e-4, "Resume disagreed with uninterrupted training")
    _require(_snapshot(cache) == original and bool(records), "Missing or modified original measurements")

    # A real error on a different budget must fence off the old raw file.
    try:
        run("collision", 8, previous="original", entry=_conflict)
    except (RuntimeError, FileExistsError) as exc:
        if "Checkpoints already exist" not in str(exc):
            raise
    else:
        raise ValueError("An occupied checkpoint directory accepted a new job")
    failed = run("failed_budget", 12)
    _require(failed["source"] == "budget" and failed["history"]["reason"] == "recent_failure"
             and failed["history"]["discard_cache"], "A pre-failure cache survived the budget change")
    updated = run("remeasure", 16, folder=other, measure=True)
    _require(updated["source"] == "measured" and updated["cache_written"] and updated["history_write"]["full_calibration"],
             "Recovery requires a fresh, complete measurement")
    stale = run("old_file", 18)
    fresh = run("new_file", 18, folder=other)
    _require(stale["source"] == "budget" and stale["history"]["discard_cache"]
             and fresh["source"] == "cache" and _snapshot(cache) == original, "Stale and new files were confused")
    delta = max(abs(outcomes["old_file"][k] - outcomes["new_file"][k]) for k in ("loss", "validation"))
    _require(delta <= 2e-4, "Device selection changed training quality")
    return dict(passed=True, workload="transformer-copy", expected_failure="existing_checkpoint",
                resume_max_difference=gap, selection_max_difference=delta, original_cache_unchanged=True,
                runs=outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Existing directory supporting checkpoint hard links")
    args = parser.parse_args(argv)
    with TemporaryDirectory(dir=args.work_dir) as tmp:
        report = _exercise(Path(tmp))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
