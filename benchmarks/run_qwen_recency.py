"""Compare recent and deliberately expired copies of the same Qwen timings.

Run in a new output directory with local weights and a prepared corpus.
Only the collection submissions can seed the two independent auto arms.
The short TTL is an experimental condition, never a production default.
"""
import argparse
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.check_cpu_load import _progress
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_history import TASKS, model_digest, quality, runs
from benchmarks.run_qwen_jobs import prepare
from benchmarks.run_qwen_queue import STEPS, TARGETS, eligible
from benchmarks.run_qwen_scheduling import _execute
from benchmarks.scheduling_retention import MAX_AGE_SECONDS
from forest_p import _experiment_store as store
from forest_p.experiments import ExperimentHistory


PROTOCOL = "qwen-recency-v1"
WORKERS = 6
TTL = {"recent": MAX_AGE_SECONDS, "expired": .05}


def _group(seed, reverse):
    collect = (("collect_cpu", (seed,)), ("collect_fresh", (seed+1, seed+2)),
               ("collect_parallel", (seed+3, seed+4)), ("collect_parallel", (seed+5, seed+6)))
    held = (seed+7, seed+8)
    auto = tuple((arm, held) for arm in ("recent", "expired"))
    fixed = tuple((arm, held) for arm in ("fresh", "parallel", "series"))
    # Reverse the order for the held-out jobs. Keep the planned requests
    # adjacent to collection in both blocks to reduce cold-start drift.
    return fixed[::-1] + collect + auto[::-1] if reverse else collect + auto + fixed


GROUPS = (_group(53401, False), _group(53410, True))


def _snapshot(directory, origin):
    import sqlite3

    try:
        connection = store._connect(sqlite3, directory, write=False)
    except FileNotFoundError:
        return []
    with closing(connection) as db:
        return [[stamp-origin, *values] for stamp, *values in db.execute(
            """SELECT timestamp, key, signature, seconds, quality_ok, retries
               FROM observations ORDER BY rowid""")]


def _backups(history, origin, lifetimes):
    """Make independent SQLite backups, preserving original commit times."""
    import sqlite3

    source = history.directory
    expected = _snapshot(source, origin)
    result = {}
    for arm, ttl in lifetimes.items():
        target = replace(history, directory=source.parent / arm, max_age_seconds=ttl)
        target.directory.mkdir(mode=0o700)
        if expected:
            with closing(store._connect(sqlite3, source, write=False)) as src, \
                    closing(store._connect(sqlite3, target.directory, write=True)) as dest:
                src.backup(dest)
        if target._key() != history._key() or _snapshot(target.directory, origin) != expected:
            raise ValueError("History copy differs from collection")
        result[arm] = target

    return result, expected


def _copies(history, origin):
    result, expected = _backups(history, origin, TTL)
    if expected:
        elapsed = time.time() - origin - max(r[0] for r in expected)
        if elapsed < 0:
            raise ValueError("Clock moved before the newest observation")
        # The cutoff is inclusive. Wait for the latest write to be strictly
        # older than the short TTL, without moving any persisted timestamp.
        if elapsed <= TTL["expired"]:
            time.sleep(TTL["expired"] - elapsed + .001)
        if time.time() - origin - max(r[0] for r in expected) <= TTL["expired"]:
            raise ValueError("Cannot confirm expiry of the short-TTL history")
    return result


class _TimedPlan:
    """Bracket the original call without doing a second planning query."""

    def __init__(self, history, row, origin):
        self.history, self.row, self.origin = history, row, origin

    def plan(self, *args, **kwargs):
        start = time.time() - self.origin
        result = self.history.plan(*args, **kwargs)
        self.row["plan_window_s"] = [start, time.time() - self.origin]
        return result

    def __getattr__(self, name):
        return getattr(self.history, name)


def _submit(args, settings, history, row, origin):
    previous = _snapshot(history.directory, origin)
    row.update(max_age_seconds=history.max_age_seconds, input_digest=_digest(previous),
               plan_window_s=None, commit_s=None)
    with cpu_competition(workers=WORKERS) as load:
        row["pressure"] = dict(start=load.snapshot())
        start = time.time() - origin
        _execute(args, _TimedPlan(history, row, origin), row, settings)
        row["window_s"] = [start, time.time() - origin]
        row["pressure"]["end"] = load.snapshot()
    current = _snapshot(history.directory, origin)
    row["output_digest"] = _digest(current)
    report = row["execution"]
    count = report["history"]["batches"]
    if count:
        if len(current) < count or len({r[0] for r in current[-count:]}) != 1:
            raise ValueError("Missing or split commit")
        row["commit_s"] = current[-1][0]
    elif current != previous:
        raise ValueError("Unreported change to the timing store")
    _progress(row["pressure"]["start"], row["pressure"]["end"], row["wall_s"], WORKERS)
    if not report["quality_ok"] or report["retries"] or not row["launched"]:
        raise ValueError(f"Failed submission {row['label']}")
    seeds = row["seeds"]
    for item, seed, task in zip(runs(row), seeds, TASKS[:len(seeds)], strict=True):
        device = "cpu" if item["device"] == "cpu" else args.accelerator
        if not eligible(item, seed, device, task):
            raise ValueError(f"Bad Qwen result {row['label']} seed {seed}")


def _run(args, history, row, origin, data, save):
    seeds, label, settings = row["seeds"], row["label"], data["settings"]
    _submit(args, settings, history, row, origin)
    checks = quality(r for r in data["records"] if r["seeds"] == row["seeds"])
    data["quality"][str(seeds[0])] = checks
    if not all(q["quality_ok"] for q in checks):
        raise ValueError(f"Quality mismatch at {label}")
    save()
    info = row["execution"]["history"]
    states = [info["cpu_load"][k]["status"] for k in ("before", "after")]
    planned = row["plan"]["history"]["status"] if row["plan"] else None
    print(label, round(row["wall_s"], 3), row["execution"]["selected"], info["status"],
          *states, planned, row["fallback"], flush=True)


def _setup(args):
    if WORKERS > (os.cpu_count() or 0) * 3 // 5:
        raise ValueError("Six competing workers require at least ten logical CPUs")
    folder, accel = args.output, args.accelerator
    settings = dict(model_sha256=model_digest(args.model_dir), fixture=prepare(args.corpus, folder),
                    task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=args.cpu_threads,
                    accelerator=accel, max_length=64, microbatch_size=1, batch_size=2, lr=.0001)
    base = ExperimentHistory(folder, _digest(["sessions-v1", settings]), f"local-{accel}",
                             max_age_seconds=MAX_AGE_SECONDS, cpu_resources=("cpu",), separate_cpu_load=True)
    return base, settings


def measure(args):
    folder = args.output
    base, settings = _setup(args)
    data = dict(protocol=PROTOCOL, settings=settings, workers=WORKERS, context=base._key(),
                records=[], errors=[], quality={}, complete=False)

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    origin = time.time()
    try:
        for index, group in enumerate(GROUPS):
            root = folder / f"block-{index}"
            root.mkdir(mode=0o700)
            collection = replace(base, directory=root / "collection")
            copies = None
            for arm, seeds in group:
                kind = "auto" if arm in TTL else arm
                label = f"{len(data['records']):02d}-{arm}"
                row = dict(index=index, label=label, arm=arm, kind=kind, limit=None, seeds=list(seeds),
                           launched=False, plan=None, plan_s=0., fallback=None, rejected_s=0.)
                data["records"].append(row)
                save()
                if kind == "auto":
                    if copies is None:
                        copies = _copies(collection, origin)
                    history = copies[arm]
                elif arm.startswith("collect_"):
                    history = collection
                else:
                    history = replace(base, directory=root / arm)
                _run(args, history, row, origin, data, save)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


def _arguments(argv, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(cpu_threads=4)
    return p.parse_args(argv)


def main(argv=None):
    measure(_arguments(argv, __doc__))


if __name__ == "__main__":
    main()
