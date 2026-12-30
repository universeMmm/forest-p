"""Compare series-aware history scheduling with three isolated Qwen placements.

Every group is fixed in advance. The first submissions populate only the
specified history. Controls can neither train the planner nor seed later plans.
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
from benchmarks.qwen_session import session
from benchmarks.report import write_json_atomic
from benchmarks.scheduling_retention import MAX_AGE_SECONDS
from benchmarks.run_qwen_history import TASKS, model_digest, options, quality, runs
from benchmarks.run_qwen_jobs import prepare
from benchmarks.run_qwen_queue import CHANGED, STEPS, TARGETS, eligible
from forest_p.experiments import ExperimentHistory, SeriesSpec


# (seeds, competing CPU, maximum simultaneous tasks, modes in temporal order)
# In the last group parallel is a counterfactual control outside the limit.
GROUPS = (
    ((53101, 53102), False, None, ("collect_series",)),
    ((53103, 53104), False, None, ("collect_series",)),
    ((53105, 53106), False, None, ("auto", "fresh", "parallel", "series")),
    ((53107, 53108), False, None, ("collect_fresh",)),
    ((53109,),       False, None, ("collect_cpu",)),
    ((53110, 53111), False, None, ("collect_parallel",)),
    ((53112, 53113), False, None, ("collect_parallel",)),
    ((53114, 53115), False, None, ("fresh", "series", "auto", "parallel")),
    ((53116, 53117), True,  None, ("parallel", "auto", "series", "fresh")),
    ((53118, 53119), False, 1,    ("series", "parallel", "fresh", "auto")),
)


# Separate follow-up. Hold the worker limit and background competition
# fixed, start with a new history, and keep the same four reference arms.
LIMIT_GROUPS = (
    ((53201, 53202), True, 1, ("collect_series",)),
    ((53203, 53204), True, 1, ("collect_series",)),
    ((53205, 53206), True, 1, ("collect_series",)),
    ((53207, 53208), True, 1, ("fresh", "auto", "series", "parallel")),
)


# Match the background competition across submissions and collect both
# single-job and whole-pair costs before the first unrestricted request.
MATCHED_GROUPS = (
    ((53301, 53302), True, None, ("collect_series",)),
    ((53303, 53304), True, None, ("collect_fresh",)),
    ((53305, 53306), True, None, ("collect_series",)),
    ((53307,),       True, None, ("collect_cpu",)),
    ((53308, 53309), True, None, ("collect_parallel",)),
    ((53310, 53311), True, None, ("collect_parallel",)),
    ((53312, 53313), True, None, ("auto", "fresh", "parallel", "series")),
    ((53314, 53315), True, None, ("series", "parallel", "fresh", "auto")),
)
PROTOCOLS = {
    "qwen-scheduling-v1": GROUPS,
    "qwen-scheduling-limit-v1": LIMIT_GROUPS,
    "qwen-scheduling-matched-v1": MATCHED_GROUPS,
}


def _protocol(args):
    limited = getattr(args, "limit_study", False)
    if getattr(args, "matched_study", False):
        if limited or args.workers != 6:
            raise ValueError("The matched study requires six workers and no concurrency limit")
        return "qwen-scheduling-matched-v1"
    return "qwen-scheduling-limit-v1" if limited else "qwen-scheduling-v1"


def specification(settings):
    return SeriesSpec(TASKS, settings["accelerator"], _digest(["reload", settings["model_sha256"]]))


def groups(accel):
    return dict(fresh={t: (accel,) for t in TASKS}, cpu={"first": ("cpu",)},
                parallel={"first": ("cpu",), "second": (accel,)})


def submit(store, row, settings, single, shared, clock):
    accel = settings["accelerator"]
    spec, fixed = specification(settings), groups(accel)
    kind = row["kind"].removeprefix("collect_")
    if kind == "auto":
        extra = {"reuse_batches": [fixed["parallel"]]} if row.get("arm") == "reuse" else {}
        plan = store.plan(options(accel), series=spec, max_concurrent=row["limit"],
                          inspect_batches=[fixed["parallel"]], **extra)
        row.update(plan=plan, plan_s=clock())
        if plan["selected"]:
            try:
                return store.execute(plan, single, open_series=shared)
            except ValueError as exc:
                # Only a pre-dispatch profile change may switch to the
                # predeclared serial placement. Never rerun a callback.
                if str(exc) not in CHANGED or row["launched"]:
                    raise
                row.update(fallback=str(exc), rejected_s=clock() - row["plan_s"])
        else:
            row.update(fallback="no_estimate")
        kind = "series"
    if kind == "series":
        return store.run_series(spec, shared)
    return store.run(fixed[kind], single, explain=True)


def _execute(args, store, row, settings):
    labels = dict(zip(TASKS, row["seeds"]))
    label = row["label"]

    def single(task, resources, attempt):
        row["launched"] = True
        with session(args, {task: labels[task]}, resources[0], label) as run:
            return run(task, resources, attempt)

    def shared(spec):
        row["launched"] = True
        if spec != specification(settings):
            raise ValueError("Unexpected series configuration")
        return session(args, {t: labels[t] for t in spec.tasks}, spec.resource, label)

    start = time.perf_counter()
    try:
        row["execution"] = submit(store, row, settings, single, shared, lambda: time.perf_counter() - start)
    finally:
        row["wall_s"] = time.perf_counter() - start


def measure(args):
    protocol = _protocol(args)
    if type(args.workers) is not int or not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use at most six workers and at most 60% of logical CPUs")
    folder, accel = args.output, args.accelerator
    settings = dict(model_sha256=model_digest(args.model_dir), fixture=prepare(args.corpus, folder),
                    task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=args.cpu_threads,
                    accelerator=accel, max_length=64, microbatch_size=1, batch_size=2, lr=.0001)
    history = ExperimentHistory(folder / "history", _digest(["sessions-v1", settings]), f"local-{accel}",
                                max_age_seconds=MAX_AGE_SECONDS, cpu_resources=("cpu",), separate_cpu_load=True)
    controls = replace(history, directory=folder / "controls")
    data = dict(protocol=protocol, settings=settings, workers=args.workers, context=history._key(),
                records=[], errors=[], quality={}, complete=False)

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    try:
        for index, (seeds, pressure, limit, order) in enumerate(PROTOCOLS[protocol]):
            for kind in order:
                label = f"{len(data['records']):02d}-{kind}"
                row = dict(index=index, label=label, kind=kind, limit=limit, seeds=list(seeds), launched=False,
                           plan=None, plan_s=0., fallback=None, rejected_s=0.)
                data["records"].append(row)
                save()
                store = history if kind == "auto" or kind.startswith("collect_") else controls
                with cpu_competition(workers=args.workers) if pressure else nullcontext() as load:
                    if pressure:
                        row["pressure"] = dict(start=load.snapshot())
                    _execute(args, store, row, settings)
                    if pressure:
                        row["pressure"]["end"] = load.snapshot()
                save()
                if pressure:
                    _progress(row["pressure"]["start"], row["pressure"]["end"], row["wall_s"], args.workers)
                report = row["execution"]
                if not report["quality_ok"] or report["retries"] or not row["launched"]:
                    raise ValueError(f"Failed submission {label}")
                for item, seed, task in zip(runs(row), seeds, TASKS[:len(seeds)], strict=True):
                    if not eligible(item, seed, "cpu" if item["device"] == "cpu" else accel, task):
                        raise ValueError(f"Bad Qwen result {label} seed {seed}")
                checks = quality(r for r in data["records"] if r["index"] == index)
                data["quality"][str(seeds[0])] = checks
                if not all(q["quality_ok"] for q in checks):
                    raise ValueError(f"Quality mismatch at {label}")
                save()
                info = report["history"]
                states = [info["cpu_load"][k]["status"] for k in ("before", "after")]
                print(label, round(row["wall_s"], 3), report["selected"], info["status"],
                      *states, row["fallback"], flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--workers", type=int, default=6)
    studies = p.add_mutually_exclusive_group()
    studies.add_argument("--limit-study", action="store_true", help="Separate one-task limit study under CPU pressure")
    studies.add_argument("--matched-study", action="store_true",
                         help="Collect all placements and compare unrestricted requests with six competing workers")
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(cpu_threads=4)
    measure(p.parse_args(argv))


if __name__ == "__main__":
    main()
