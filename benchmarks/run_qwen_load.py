"""Measure two independent offline Qwen LoRA jobs before, during and after CPU contention.

python benchmarks/run_qwen_load.py --model-dir .training/p1/qwen --accelerator mps --workers 6 --output .training/p12c/qwen

Each worker trains for one 32-step epoch. Each busy arm starts its own bounded
background threads. Wall time includes planning, load checks in the scheduler,
replanning, training, validation and history updates. Fixture preparation,
background startup and shutdown, and offline comparisons are outside the timer.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
from shutil import copyfile, copytree
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.check_qwen_history import _execution
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_history import TASKS, TARGET, eligible, model_digest, options, quality
from benchmarks.run_qwen_jobs import launch, prepare, read_report
from forest_p import _cpu_load
from forest_p.experiments import ExperimentHistory


FIRST_SEED = 52521
ORDER = ("serial", "pair", "auto")
REJECTIONS = {f"CPU load changed to {state}. Plan again." for state in ("busy", "uncertain", "unavailable")}


def _coverage(record):
    start, end = record["competition_start"], record["competition_end"]
    if start is not None and (end["expired"] or end["cpu_s"] <= start["cpu_s"]
                              or any(b <= a for a, b in zip(start["completed"], end["completed"], strict=True))):
        raise RuntimeError("Background workers did not cover the full measurement")


def _stale_check(history, plan, workers, result):
    """A rejected plan must not enter the callback. Never submit real work in this check."""
    result.update(skipped=False, rejected=False, callbacks=[], error=None, reason=None, wall_s=0.,
                  competition_start=None, competition_end=None, before=None, after=None)
    schedule = plan["plans"][plan["selected"]]["schedule"]
    if not any("cpu" in row["resources"] for row in schedule):
        result.update(skipped=True, reason="no_cpu_assignment")
        return
    isolated = replace(history, directory=copytree(history.directory, history.directory.parent / "sentinel"))

    def forbidden(task, resources, attempt):
        result["callbacks"].append(dict(task=task, resources=list(resources), attempt=attempt))
        return dict(quality_ok=False)

    with cpu_competition(workers=workers) as load:
        result["before"] = _cpu_load.observe()
        result["competition_start"] = load.snapshot()
        start = time.perf_counter()
        try:
            result["execution"] = isolated.execute(plan, forbidden)
            result["reason"] = "sentinel_invoked"
        except ValueError as exc:
            result["error"] = str(exc)
            if str(exc) not in REJECTIONS or result["callbacks"]:
                raise
            result.update(rejected=True, reason="load_changed")
        finally:
            result["wall_s"] = time.perf_counter() - start
            result["competition_end"] = load.snapshot()
            result["after"] = _cpu_load.observe()
    _coverage(result)
    if not result["rejected"] or result["callbacks"]:
        raise RuntimeError("The load change did not block the old CPU plan. Inspect the saved observations.")


def _execute(record, store, jobs, assigned, run):
    if assigned is not None:
        return store.run(assigned, run)
    for attempt in range(2):
        began = time.perf_counter()
        plan = record["plan"] = store.plan(jobs)
        planned = time.perf_counter()
        record["plan_s"] += planned - began
        try:
            return store.execute(plan, run)
        except ValueError as exc:
            if str(exc) not in REJECTIONS:
                raise
            record["rejections"].append(dict(plan=plan, plan_s=planned - began,
                                              execute_s=time.perf_counter() - planned, error=str(exc)))
            if attempt:
                raise


def _verify(record, assigned, settings, scenarios):
    execution, plan = record["execution"], record["plan"]
    if not execution["quality_ok"] or execution["failed_attempts"]:
        raise ValueError("Failed launch or validation target. Inspect task receipts and logs.")
    if plan is None:
        selected, parallel = "assigned", record["kind"] == "pair"
        expected = {task: list(resources) for task, resources in assigned.items()}
    else:
        selected = plan["selected"]
        schedule = plan["plans"][selected]["schedule"]
        expected = {row["task"]: row["resources"] for row in schedule}
        parallel = max(row["start_seconds"] for row in schedule) < min(row["end_seconds"] for row in schedule)
    actual = {row["task"]: row["resources"] for row in execution["tasks"]}
    if execution["selected"] != selected or actual != expected:
        raise ValueError("Executed a different plan or task assignment")
    record["assignments"] = actual
    devices = [expected[task][0] for task in TASKS[:len(expected)]]
    readings = execution["history"]["cpu_load"]
    states = [readings[stage]["status"] for stage in ("before", "after")]
    status = next(("cpu_load_" + s for s in states if s != "clear"), "recorded")
    batches = (1 if parallel else len(devices)) if status == "recorded" else 0
    _execution(record, settings, devices, selected, parallel, scenarios,
               expected_history=dict(status=status, batches=batches, cpu_load=readings),
               launch_label=record["launch_label"])
    if len(scenarios) != 1:
        raise ValueError("Training settings, host or step tokens changed")


def measure(args):
    if not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use at most six workers and at most 60% of logical CPUs")
    model = model_digest(args.model_dir)
    folder = args.output
    fixture = prepare(args.corpus, folder)
    controls = folder / "controls"
    controls.mkdir(mode=0o700)
    for name in ("train.txt", "validation.txt"):
        copyfile(folder / name, controls / name)
    settings = dict(fixture=fixture, model_sha256=model, epochs=args.epochs, cpu_threads=args.cpu_threads,
                    accelerator=args.accelerator, target=TARGET, max_length=64, microbatch_size=1,
                    batch_size=2, lr=.0001, task="qwen2-qv-r8-fp32-v1")
    jobs = options(args.accelerator)
    history = ExperimentHistory(folder / "history", workload=_digest(settings), cpu_resources=("cpu",),
                                environment=f"local-{args.accelerator}-cpu-{args.cpu_threads}")
    manual = replace(history, directory=controls / "history")
    fixed = dict(serial={name: (args.accelerator,) for name in TASKS}, cpu={"first": ("cpu",)},
                 pair=dict(first=("cpu",), second=(args.accelerator,)))
    data = dict(settings=settings, workers=args.workers, first_seed=FIRST_SEED, holdouts=3,
                records=[], quality={}, stale_check={}, collection_wall_s=0., complete=False, errors=[])
    target = folder / "measurements.json"
    scenarios = set()

    def save():
        write_json_atomic(target, data, trailing_newline=True)

    def submit(index, kind, attempt=1):
        pressure = index in (1, 2)
        seeds = [FIRST_SEED + index * 2 + i for i in range(2)]
        label = kind if attempt == 1 else f"{kind}-{attempt}"
        store, work = (manual, controls) if index and kind != "auto" else (history, folder)
        assigned = fixed.get(kind)
        record = dict(index=index, kind=kind, attempt=attempt, seeds=seeds, pressure=pressure,
                      launch_label=label, launch_dir=str(work.relative_to(folder)), plan=None, plan_s=0.,
                      wall_s=0., execution=None, competition_start=None, competition_end=None, rejections=[])
        data["records"].append(record)
        save()

        def run(task, resources, number):
            seed = seeds[TASKS.index(task)]
            device = "cpu" if resources == ("cpu",) else "accelerator"
            row = launch(args, work, seed, device, label, start)
            row["report"] = read_report(work, row)
            return dict(run=row, quality_ok=eligible(row, seed, resources[0]))

        with cpu_competition(workers=args.workers) if pressure else nullcontext(None) as load:
            record["competition_start"] = load.snapshot() if load else None
            start = time.perf_counter()
            try:
                record["execution"] = _execute(record, store, jobs, assigned, run)
            finally:
                record["wall_s"] = time.perf_counter() - start
                record["competition_end"] = load.snapshot() if load else None
                if not index:
                    data["collection_wall_s"] += record["wall_s"]
        save()
        _coverage(record)
        _verify(record, assigned, settings, scenarios)
        checks = quality([r for r in data["records"] if r["index"] == index])
        data["quality"][str(index)] = checks
        if not all(c["quality_ok"] for c in checks):
            raise ValueError(f"Quality mismatch in group {index}")
        save()
        receipt = record["execution"]["history"]
        print(index, label, record["assignments"], receipt["status"], f"wall={record['wall_s']:.3f}", flush=True)
        return receipt["status"]

    try:
        initial = history.plan(jobs)["history"]
        data.update(initial=initial["status"], initial_cpu_load=initial["cpu_load"])
        if initial["cpu_load"]["status"] == "unavailable":
            raise RuntimeError("CPU counters unavailable. Check forest-p[load] and host permissions.")
        for kind in ("serial", "cpu", "pair"):
            if kind == "pair":
                data["before_overlap"] = history.plan(jobs)
            for attempt in range(1, 4):
                if submit(0, kind, attempt) == "recorded":
                    break
            else:
                raise RuntimeError(f"No clear {kind} measurement after three attempts")
        data["baseline"] = history.plan(jobs)
        save()
        _stale_check(history, data["baseline"], args.workers, data["stale_check"])
        save()
        for index in (1, 2, 3):
            for kind in ORDER[::-1] if index == 2 else ORDER:
                submit(index, kind)
        data["final_plan"] = history.plan(jobs)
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
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.set_defaults(epochs=1, cpu_threads=4)
    measure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
