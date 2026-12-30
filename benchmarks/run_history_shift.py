"""Measure the same early-stopping job before, during and after CPU competition.

Use three independent calibrations with an unchanged workload and fresh timing
files. Repeat each block in reverse order. External sampling and creating the
load are outside the timed commands. Only summary.json is for sharing.
"""
import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.report import write_json_atomic
from benchmarks.run_probe_payback import BUDGET, FIXED, ProbeDesign, TOLERANCE, _case, _prepare_imports
from forest_p import _cpu_load


PROTOCOL = "tiny-history-shift-v1"
SEED = 54801
DESIGN = ProbeDesign(2.75, 16, dict(collect=0, confirm=1, third=2, cold=0, zero=0,
                                    three=3, three_median=3, cache=3), ("collect", "confirm", "third"))
ORDER = ("single", "three", "joint", "zero", "cold", "three_median", "torch", "cache", "cpu")
PHASES = ("before", "competition", "after")


def cases():
    yield "calibration", 16, DESIGN.collect
    for phase in PHASES:
        yield phase, 512, ORDER
        yield phase, 512, ORDER[::-1]


@contextmanager
def _observe(side, *, workers):
    with cpu_competition(workers) if workers else nullcontext() as load:
        side["before"] = _cpu_load.observe()
        if load:
            side["start"] = load.snapshot()
        yield
        if load:
            side["end"] = load.snapshot()
            if side["end"]["expired"] or any(b <= a for a, b in zip(
                    side["start"]["completed"], side["end"]["completed"], strict=True)):
                raise ValueError("CPU competition did not cover this run")
        side["after"] = _cpu_load.observe()


def measure(folder, accelerator, workers):
    if type(workers) is not int or not 1 <= workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use 1 to 6 workers up to 60% of logical CPUs")
    if _cpu_load.observe()["status"] == "unavailable":
        raise ValueError("CPU counters unavailable. Install forest-p[load] and check host CPU visibility")
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                workers=workers, tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation,
                cases=[], complete=False)
    prior = []

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for i, (phase, steps, order) in enumerate(cases()):
        work = folder / f"{i}-{phase}"
        work.mkdir()
        case = dict(group=phase, seed=SEED, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        observe = partial(_observe, workers=workers if phase == "competition" else 0)
        _case(work, case, accelerator, prior, save, env, spec=DESIGN, observe=observe)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--workers", type=int, required=True, help="Concurrent CPU tasks during the middle block.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.output, args.accelerator, args.workers)
