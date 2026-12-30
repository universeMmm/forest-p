"""Repeat fresh Qwen jobs under alternating CPU conditions, with isolated controls.

The first seed pair supplies fixed observations only. Held-out controls never
enter the automatic history. Do not rerun a calibration to obtain a preferred
load reading, winner or confidence level. Use a new output directory.
"""
import argparse
from contextlib import nullcontext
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
from benchmarks.qwen_phases import phase_seconds
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_history import TASKS, TARGET, eligible, model_digest, options, quality, runs
from benchmarks.run_qwen_jobs import launch, prepare, read_report
from forest_p.experiments import ExperimentHistory


# Cross over the order for each holdout pair and repeat each calibration
# mapping under both conditions, using the same initialization and data.
GROUPS = (
    (52601, False, ("serial", "cpu", "pair", "pair", "serial")),
    (52601, True, ("pair", "cpu", "serial", "serial", "pair")),
    (52603, True, ("auto", "pair", "serial")),
    (52603, False, ("serial", "pair", "auto")),
    (52605, False, ("auto", "pair", "serial")),
    (52605, True, ("serial", "pair", "auto")),
)
LOAD_CHANGES = {f"CPU load changed to {s}. Plan again."
                for s in ("busy", "clear", "uncertain", "unavailable")}


def _automatic(history, jobs, run, serial, record):
    # Replan once if the load changed. Never convert a failed training
    # callback to a new submission. Account for both decisions and fallback.
    for _ in range(2):
        start = time.perf_counter()
        plan = history.plan(jobs)
        end = time.perf_counter()
        attempt = dict(plan=plan, seconds=end - start, rejected_s=0., error=None)
        record["decisions"].append(attempt)
        if not plan["selected"]:
            record["fallback"] = "missing_estimate"
            break
        try:
            return history.execute(plan, run)
        except ValueError as exc:
            if str(exc) not in LOAD_CHANGES:
                raise
            attempt.update(error=str(exc), rejected_s=time.perf_counter() - end)
    else:
        record["fallback"] = "changing_load"
    return history.run(serial, run)


def measure(args):
    if not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use at most six workers and at most 60% of logical CPUs")
    folder, accel = args.output, args.accelerator
    model = model_digest(args.model_dir)
    settings = dict(fixture=prepare(args.corpus, folder), model_sha256=model, epochs=args.epochs,
                    cpu_threads=args.cpu_threads, accelerator=accel, target=TARGET, max_length=64,
                    microbatch_size=1, batch_size=2, lr=.0001, task="qwen2-qv-r8-fp32-v1")
    jobs = options(accel)
    history = ExperimentHistory(folder / "history", _digest(settings), f"local-{accel}-cpu-{args.cpu_threads}",
                                cpu_resources=("cpu",), separate_cpu_load=True)
    controls = replace(history, directory=folder / "controls")
    fixed = dict(serial={task: (accel,) for task in TASKS}, cpu=dict(first=("cpu",)),
                 pair=dict(first=("cpu",), second=(accel,)))
    data = dict(revision=2, settings=settings, workers=args.workers, first_seed=52601, holdouts=2, records=[],
                quality={}, complete=False, errors=[])

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    def submit(index, seed, pressure, kind):
        label = f"{len(data['records']):02d}-{kind}"
        selected = index < 2 or kind == "auto"
        store = history if selected else controls
        record = dict(index=index, seeds=[seed, seed + 1], pressure=pressure, kind=kind,
                      launch_label=label, directory=store.directory.name, decisions=[], fallback=None,
                      execution=None, wall_s=0., competition_start=None, competition_end=None)
        data["records"].append(record)
        save()

        def run(task, resources, attempt):
            number = record["seeds"][TASKS.index(task)]
            role = "cpu" if resources == ("cpu",) else "accelerator"
            row = launch(args, folder, number, role, label, start)
            row["report"] = read_report(folder, row)
            return dict(run=row, quality_ok=eligible(row, number, resources[0]))

        with cpu_competition(workers=args.workers) if pressure else nullcontext(None) as competition:
            if competition:
                record["competition_start"] = competition.snapshot()
            start = time.perf_counter()
            try:
                result = (_automatic(store, jobs, run, fixed["serial"], record)
                          if kind == "auto" else store.run(fixed[kind], run))
                record["execution"] = result
            finally:
                record["wall_s"] = time.perf_counter() - start
                if competition:
                    record["competition_end"] = competition.snapshot()
        save()
        if competition:
            _progress(record["competition_start"], record["competition_end"], record["wall_s"], args.workers)
        if not result["quality_ok"] or result["failed_attempts"]:
            raise ValueError(f"Training or validation failed in {label}")
        for row in runs(record):
            phase_seconds(row["report"], row["end_s"] - row["start_s"])
        checks = quality(r for r in data["records"] if r["seeds"] == record["seeds"])
        data["quality"][str(seed)] = checks
        if not all(item["quality_ok"] for item in checks):
            raise ValueError(f"Quality mismatch at {label}")
        save()
        receipt = result["history"]
        load = receipt["cpu_load"]
        print(index, label, "pressure" if pressure else "normal", result["selected"],
              load["before"]["status"], load["after"]["status"], receipt["status"],
              record["fallback"], f"wall={record['wall_s']:.3f}", flush=True)

    try:
        for index, (seed, pressure, methods) in enumerate(GROUPS):
            for method in methods:
                submit(index, seed, pressure, method)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(f"{type(exc).__name__} {exc}")
        raise
    finally:
        save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.set_defaults(epochs=1, cpu_threads=4)
    measure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
