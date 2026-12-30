"""Check actual TrainingJob windows, including a nonaligned checkpoint restart.

Use --cluster to run on all registered devices of the current host. A local
FileStore and all checkpoints are kept under a private temporary directory.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate
from forest_p.cluster import launch
from forest_p.training import Checkpoints, TrainingJob

TOLERANCE = 2.e-4


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _metrics(result):
    report = result.report
    rows = report["history"]
    metrics = dict(devices=report["devices"], allocations=[r["allocations"] for r in rows],
                   losses=[r["loss"] for r in rows], validation=result.validation,
                   optimizer_steps=report["optimizer_steps"], resumed_from_step=report.get("resumed_from_step"))
    if "timing_windows" in report:
        metrics["timing_windows"] = report["timing_windows"]
    return metrics


def _worker(ctx, job, path):
    result = job.run(ctx)
    if ctx.rank:
        _check("timing_windows" not in result.report, "Unexpected peer timings")
    else:
        path.write_text(json.dumps(_metrics(result), allow_nan=False), encoding="utf-8")


def _verify(row, steps, cursor, width):
    devices, sizes = row["devices"], row["allocations"]
    _check(devices and row["optimizer_steps"] == steps == len(sizes) == len(row["losses"])
           and row["resumed_from_step"] == cursor, "Incorrect history or resume cursor")
    for counts in sizes:
        _check(len(counts) == len(devices) and sum(counts) == BATCH_SIZE and all(n >= 0 for n in counts),
               "Changed global batch")
    if width is None:
        _check("timing_windows" not in row, "Unexpected timings on the default path")
        return
    for first, w in zip(range(cursor or 0, steps, width), row["timing_windows"], strict=True):
        end = min(first + width, steps)
        samples = list(map(sum, zip(*sizes[first:end], strict=True)))
        _check(w["first_step"] == first + 1 and w["last_step"] == end and w["optimizer_steps"] == end - first
               and samples == w["samples_by_rank"] and 0 < w["training_seconds"] < math.inf,
               "Incorrect window or actual allocation totals")


def compare(work, device=None):
    store = torch.distributed.FileStore(str(work / "store"), -1) if device is None else None
    runs = {}

    def run(label, steps, width, *, save=False, cursor=None, dynamic=False):
        snapshot = (Checkpoints(work / "snapshots", "windows-v1", interval=2, resume=cursor is not None)
                    if save else None)
        job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate, seed=120, steps=steps,
                          batch_size=BATCH_SIZE, microbatch_size=2, dynamic=dynamic,
                          checkpoints=snapshot, timing_window_steps=width)
        if store is None:
            row = _metrics(job.run(device=device))
        else:
            path = work / (label + ".json")
            launch(_worker, args=(job, path), store=store, host="local", prefix=label)
            row = json.loads(path.read_bytes())
        _verify(row, steps, (cursor or 0) if save else None, width)
        runs[label] = row

    run("reference", 7, None)
    run("timed", 7, 3)
    run("dynamic", 7, 3, dynamic=True)
    run("initial", 2, 3, save=True)
    run("resume", 7, 3, save=True, cursor=2)
    run("done", 7, 3, save=True, cursor=7)
    ref = runs["reference"]
    gaps = []
    for name, row in runs.items():
        steps = row["optimizer_steps"]
        _check(row["devices"] == ref["devices"], "Device roster changed")
        if name != "dynamic":
            _check(row["allocations"] == ref["allocations"][:steps], "Fixed partitions changed")
        gaps.extend(abs(x - y) for x, y in zip(ref["losses"][:steps], row["losses"], strict=True))
        if steps == 7:
            gaps.append(abs(ref["validation"] - row["validation"]))
    _check(all(v <= TOLERANCE for v in gaps), "Training or validation gap exceeds tolerance")
    return dict(passed=True, runs=runs, max_difference=max(gaps), tolerance=TOLERANCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--device", default="cpu")
    mode.add_argument("--cluster", action="store_true", help="Use all registered local devices.")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.work_dir) as folder:
        data = compare(Path(folder), device=None if args.cluster else args.device)
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
