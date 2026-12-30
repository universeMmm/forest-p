"""Exercise a CPU assignment at submission time using a private copy of Qwen history.

This diagnostic forces a CPU option, then starts bounded CPU work before
submission. No training callbacks should run. Keep it out of timing results.
"""

import argparse
import json
from pathlib import Path
from shutil import copy2
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.check_cpu_load import _progress
from benchmarks.qwen_cluster import _digest
from benchmarks.run_qwen_history import options
from benchmarks.run_qwen_load import REJECTIONS
from benchmarks.summarize_qwen_trials import _load
from forest_p._experiment_store import _FILE
from forest_p.experiments import ExperimentHistory


def _idle(history, jobs):
    samples = []
    for i in range(10):
        if i:
            time.sleep(.5)
        plan = history.plan(jobs)
        sample = plan["history"]["cpu_load"]
        samples.append(sample)
        if plan["history"]["status"] != "hit":
            raise ValueError("No matching history. Use the original environment before measurements expire.")
        if sample["status"] == "clear":
            return plan, samples
        if sample["status"] == "unavailable":
            break
    raise ValueError(f"No clear reading ({samples[-1]['status']}). Check forest-p[load] and CPU activity.")


def _assignments(plan):
    if plan["selected"] is None:
        raise ValueError("No eligible schedule")
    return {row["task"]: row["resources"] for row in plan["plans"][plan["selected"]]["schedule"]}


def verify(history, accelerator, workers):
    jobs = options(accelerator)
    # No timing result is attributed to this deliberately restricted plan.
    constrained = dict(jobs, first=[r for r in jobs["first"] if r.resources == ("cpu",)])
    original, before = _idle(history, constrained)
    expected = dict(first=["cpu"], second=[accelerator])
    if _assignments(original) != expected:
        raise ValueError("Missing CPU assignment")
    callbacks = []

    def forbidden(task, resources, attempt):
        callbacks.append(task)
        return dict(quality_ok=False)

    with cpu_competition(workers=workers, limit_seconds=10) as load:
        start = load.snapshot()
        began = time.perf_counter()
        try:
            history.execute(original, forbidden)
        except ValueError as exc:
            rejection = str(exc)
            if rejection not in REJECTIONS or callbacks:
                raise
        else:
            raise ValueError(f"CPU assignment was not blocked. Callbacks reached {callbacks}")
        replanned = history.plan(jobs)
        elapsed = time.perf_counter() - began
        progress = _progress(start, load.snapshot(), elapsed, workers)
    current = replanned["history"]["cpu_load"]
    if current["status"] not in ("busy", "uncertain") or _assignments(replanned) != dict(
            first=[accelerator], second=[accelerator]):
        raise ValueError("Contention did not produce an accelerator-only schedule")
    recovered, after = _idle(history, constrained)
    if (_assignments(recovered) != expected or len({p["history"]["snapshot"]
                                                  for p in (original, replanned, recovered)}) != 1):
        raise ValueError("History or CPU eligibility changed after the load cleared")
    return dict(forced_cpu_option=True, initial=expected, before=before, callbacks=callbacks,
                rejection=rejection, current=current, progress=progress, replanned=_assignments(replanned),
                after=after, recovered=_assignments(recovered), history_unchanged=True)


def run(folder, workers):
    data = _load(folder / "measurements.json")
    if not data["complete"] or data["errors"]:
        raise ValueError("Use a completed run_qwen_load study")
    settings = data["settings"]
    accelerator = settings["accelerator"]
    environment = f"local-{accelerator}-cpu-{settings['cpu_threads']}"
    with TemporaryDirectory() as directory:
        copy2(folder / "history" / _FILE, directory)
        history = ExperimentHistory(directory, _digest(settings), environment, cpu_resources=("cpu",))
        return verify(history, accelerator, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Local run_qwen_load output with live history")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.study, args.workers), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
