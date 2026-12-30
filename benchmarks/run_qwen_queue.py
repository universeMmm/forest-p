"""Verify if already planned experiments can supply the timings needed for later jobs.

The seven warm-up jobs have distinct seeds. Controls replay the very same work
on one accelerator, in a different history. Each of two subsequent seed pairs
is run three ways. Never submit a job merely to fill a missing observation.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_qwen_history import compare_runs
from benchmarks._background_cpu import cpu_competition
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_history import TASKS, model_digest, options, quality, runs
from benchmarks.run_qwen_jobs import launch, prepare, read_report
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_phases import phase_seconds
from forest_p.experiments import ExperimentHistory


STEPS = dict(first=16, second=32)
TARGETS = dict(first=4.75, second=4.65)
# The CPU-only turn has no second job. Seeds are never reused for collection.
GROUPS = (
    ((52701, 52702), ("primary", "control")),
    ((52703,), ("control", "helper")),
    ((52704, 52705), ("pair", "control")),
    ((52706, 52707), ("control", "pair")),
    ((52708, 52709), ("auto", "parallel", "control")),
    ((52710, 52711), ("control", "parallel", "auto")),
)
PLANNED = {"primary", "helper", "pair", "auto"}
CHANGED = {f"CPU load changed to {s}. Plan again." for s in ("clear", "busy", "uncertain", "unavailable")}


def assignments(accel, seeds):
    names = TASKS[:len(seeds)]
    serial = {t: (accel,) for t in names}
    pair = dict(first=("cpu",), second=(accel,))
    return dict(primary=serial, helper=dict(first=("cpu",)), pair=pair, control=serial, parallel=pair)


def eligible(row, seed, device, task):
    if not compare_runs(row, row)["quality_ok"]:
        return False
    report = row["report"]
    contract = report["contract"]
    return (row["seed"] == seed and contract["devices"] == [device] and contract["steps"] == STEPS[task]
            and report["validation_loss"] <= TARGETS[task] < report["validation_before"])


def dispatch(store, record, tasks, fixed, callback, clock):
    """Inspect the same planning snapshot once, with no implicit trial, retry or replacement."""
    kind = record["kind"]
    if kind in PLANNED:
        plan = store.plan(tasks, inspect_batches=[fixed["pair"]])
        record.update(plan=plan, plan_s=clock())
        if kind == "auto":
            if plan["selected"]:
                try:
                    return store.execute(plan, callback)
                except ValueError as exc:
                    if str(exc) not in CHANGED:
                        raise
                    record.update(fallback=str(exc), rejected_s=clock() - record["plan_s"])
            else:
                record.update(fallback="no_estimate")
            kind = "primary"
    return store.run(fixed[kind], callback, explain=True)


def measure(args, *, schedule=None, workers=None):
    """Submit each specified arm once, keeping its history and controls separate."""
    if schedule is None:
        schedule = [(seeds, [(k, "history" if k in PLANNED else "controls") for k in methods])
                    for seeds, methods in GROUPS]
    folder, accel = args.output, args.accelerator
    settings = dict(model_sha256=model_digest(args.model_dir), fixture=prepare(args.corpus, folder),
                    task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=args.cpu_threads,
                    accelerator=accel, max_length=64, microbatch_size=1, batch_size=2, lr=.0001)
    history = ExperimentHistory(folder / "history", _digest(settings), f"local-{accel}-cpu-{args.cpu_threads}",
                                cpu_resources=("cpu",), separate_cpu_load=True)
    stores = {arm: replace(history, directory=folder / arm, sample_between_batches=arm == "between")
              for _, submissions in schedule for _, arm in submissions}
    tasks = options(accel)
    data = dict(settings=settings, records=[], quality={}, complete=False, errors=[])
    if workers is not None:
        data.update(protocol="queue-boundaries-v1", workers=workers)

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    def submit(index, seeds, kind, arm):
        label = f"{len(data['records']):02d}-{kind}"
        store = stores[arm]
        record = dict(index=index, seeds=list(seeds), kind=kind, launch_label=label,
                      directory=store.directory.name, plan=None, plan_s=0., rejected_s=0., fallback=None,
                      execution=None, wall_s=0.)
        data["records"].append(record)
        fixed = assignments(accel, seeds)
        save()

        def run(task, resources, attempt):
            number = seeds[TASKS.index(task)]
            role = "cpu" if resources == ("cpu",) else "accelerator"
            row = launch(args, folder, number, role, label, start, steps=STEPS[task])
            if load is not None and task == TASKS[0]:
                # The first submission in each arm is strictly serial. Release
                # the competing threads before a possible idle-barrier check.
                record["pressure"].update(end=load.snapshot(), stop_s=clock())
                stack.close()
                record["pressure"]["joined_s"] = clock()
            row["report"] = read_report(folder, row)
            return dict(run=row, quality_ok=eligible(row, number, resources[0], task))

        def clock():
            return time.perf_counter() - start

        with ExitStack() as stack:
            load = None
            if workers is not None and index == 0:
                if kind not in ("primary", "control") or len(seeds) != 2:
                    raise ValueError("CPU competition requires an initial serial pair")
                load = stack.enter_context(cpu_competition(workers=workers))
                record["pressure"] = dict(start=load.snapshot())
            start = time.perf_counter()
            try:
                result = dispatch(store, record, tasks, fixed, run, clock)
                record["execution"] = result
            finally:
                record["wall_s"] = clock()
                save()
        if not result["quality_ok"] or result["failed_attempts"]:
            raise ValueError(f"Failed training or quality target at {label}")
        for row in runs(record):
            phase_seconds(row["report"], row["end_s"] - row["start_s"])
        checks = quality(r for r in data["records"] if r["index"] == index)
        data["quality"][str(seeds[0])] = checks
        if not all(c["quality_ok"] for c in checks):
            raise ValueError(f"Quality mismatch at {label}")
        save()
        h = result["history"]
        print(label, arm, result["selected"], h["status"], h["cpu_load"]["before"]["status"],
              *(r["reading"]["status"] for r in h["cpu_load"].get("between", [])),
              h["cpu_load"]["after"]["status"], record["fallback"], f"wall={record['wall_s']:.3f}", flush=True)

    try:
        for index, (seeds, submissions) in enumerate(schedule):
            for kind, arm in submissions:
                submit(index, seeds, kind, arm)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.set_defaults(cpu_threads=4)
    measure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
