"""Compare opt-in fallback assignments, serial fallback and two fixed controls.

Each arm starts with empty, private history. Submit each pair just once per arm.
Only the middle two groups have added CPU competition. Use a new output folder.
"""
import argparse
from contextlib import nullcontext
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
from benchmarks.run_qwen_history import TASKS, model_digest, options, quality, runs
from benchmarks.run_qwen_jobs import launch, prepare, read_report
from benchmarks.run_qwen_queue import CHANGED, STEPS, TARGETS, assignments, dispatch, eligible
from forest_p.experiments import ExperimentHistory


# Each arm occupies each position once. Every ordered pair of adjacent arms
# occurs once. Reverse the order of the two submissions at each pressure level.
GROUPS = (
    ((52901, 52902), False, ("adaptive", "conservative", "control", "parallel")),
    ((52903, 52904), True, ("conservative", "parallel", "adaptive", "control")),
    ((52905, 52906), True, ("control", "adaptive", "parallel", "conservative")),
    ((52907, 52908), False, ("parallel", "control", "conservative", "adaptive")),
)


def adaptive(store, record, jobs, fixed, callback, clock):
    """Prefer a measured plan, then an approved fallback, then fixed serial."""
    allowed = {name: fixed[name] for name in ("primary", "pair")}
    plan = store.plan(jobs, inspect_batches=[fixed["pair"]], fallbacks=allowed)
    record.update(plan=plan, plan_s=clock())
    suggested = plan["history"]["fallback"]["suggested"]
    started = False

    def run(task, resources, attempt):
        nonlocal started
        started = True
        return callback(task, resources, attempt)

    try:
        if plan["selected"]:
            return store.execute(plan, run)
        if suggested is not None:
            if suggested not in allowed:
                raise ValueError("Unexpected fallback assignment")
            record["fallback"] = "suggested_" + suggested
            return store.execute_fallback(plan, run)
        record["fallback"] = "no_estimate"
    except ValueError as exc:
        if started or str(exc) not in CHANGED:
            raise
        record.update(fallback=str(exc), rejected_s=clock() - record["plan_s"])
    return store.run(fixed["primary"], callback, explain=True)


def measure(args):
    if type(args.workers) is not int or not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use at most six workers and at most 60% of logical CPUs")
    folder, accel = args.output, args.accelerator
    settings = dict(model_sha256=model_digest(args.model_dir), fixture=prepare(args.corpus, folder),
                    task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=args.cpu_threads,
                    accelerator=accel, max_length=64, microbatch_size=1, batch_size=2, lr=.0001)
    stores = {arm: ExperimentHistory(folder / arm, _digest(settings), f"local-{accel}-cpu-{args.cpu_threads}",
                                     cpu_resources=("cpu",), separate_cpu_load=True)
              for arm in GROUPS[0][2]}
    jobs = options(accel)
    data = dict(protocol="queue-fallbacks-v1", workers=args.workers, settings=settings,
                records=[], quality={}, complete=False, errors=[])

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    def submit(index, seeds, pressure, arm):
        kind = "auto" if arm in ("adaptive", "conservative") else arm
        label = f"{len(data['records']):02d}-{kind}"
        store = stores[arm]
        record = dict(index=index, seeds=list(seeds), kind=kind, launch_label=label,
                      directory=store.directory.name, plan=None, plan_s=0., rejected_s=0., fallback=None,
                      execution=None, wall_s=0.)
        data["records"].append(record)
        fixed = assignments(accel, seeds)
        select = adaptive if arm == "adaptive" else dispatch
        save()

        def run(task, resources, attempt):
            number = seeds[TASKS.index(task)]
            role = "cpu" if resources == ("cpu",) else "accelerator"
            row = launch(args, folder, number, role, label, start, steps=STEPS[task])
            row["report"] = read_report(folder, row)
            return dict(run=row, quality_ok=eligible(row, number, resources[0], task))

        def clock():
            return time.perf_counter() - start

        with cpu_competition(workers=args.workers) if pressure else nullcontext() as load:
            if pressure:
                record["pressure"] = dict(start=load.snapshot())
            start = time.perf_counter()
            try:
                result = select(store, record, jobs, fixed, run, clock)
                record["execution"] = result
            finally:
                record["wall_s"] = clock()
                if pressure:
                    record["pressure"]["end"] = load.snapshot()
        save()
        if pressure:
            samples = record["pressure"]
            _progress(samples["start"], samples["end"], record["wall_s"], args.workers)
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
        print(label, arm, "pressure" if pressure else "normal", result["selected"], h["status"],
              h["cpu_load"]["before"]["status"], h["cpu_load"]["after"]["status"],
              record["fallback"], f"wall={record['wall_s']:.3f}", flush=True)

    try:
        for index, (seeds, pressure, order) in enumerate(GROUPS):
            for arm in order:
                submit(index, seeds, pressure, arm)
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
    parser.add_argument("--workers", type=int, default=6, help="Extra CPU threads during the middle two groups.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.set_defaults(cpu_threads=4)
    measure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
