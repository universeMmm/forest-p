"""Paired TinyDecoder jobs with or without bounded CPU work inside training.

Two held-out seeds, opposite orders, private histories. The child process only
starts after validation barrier 192. Publish summary.json, never the work directory.
"""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._training_load import validate_interval
from benchmarks.report import write_json_atomic
from benchmarks.run_cpu_load import _digest
from benchmarks.run_probe_payback import BUDGET, TOLERANCE, ProbeDesign, _case, _prepare_imports


PROTOCOL = "tiny-training-shift-v1"
ORDER = ("single", "joint", "zero", "cold")
SPEC = ProbeDesign(2.04, 64, dict(zero=0, cold=0), ())
LIMIT, START, END = 768, 192, 384
# Reverse the order of the scenarios and of the arms in each scenario.
CASES = ((55011, "control", ORDER), (55011, "shift", ORDER[::-1]),
         (55012, "shift", ORDER), (55012, "control", ORDER[::-1]))


def _capture(row, raw, dest):
    history = raw["history"]
    if raw["schedule"] != "native":
        for old, new in zip(history, history[1:]):
            if old["next_allocations"] != new["allocations"]:
                raise ValueError("Dispatch differs from the previous step's plan")
    row.update(report_sha256=_digest(dest), competition=raw.get("cpu_competition"),
               compute_seconds=[step["times_s"] for step in history] if raw["schedule"] != "native" else [])


def measure(folder, accelerator, workers):
    validate_interval(workers, START, END, SPEC.every, LIMIT)
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, workers=workers, preparation=preparation,
                cases=[], complete=False)

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, scenario, order in CASES:
        work = folder / f"{seed}-{scenario}"
        work.mkdir()
        case = dict(group=scenario, seed=seed, steps=LIMIT, order=list(order), runs={})
        data["cases"].append(case)
        flags = ("--cpu-competition", workers, START, END) if scenario == "shift" else ()
        _case(work, case, accelerator, [], save, env, spec=SPEC, extra_flags=flags, capture=_capture)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--workers", type=int, required=True, help="CPU threads active between the two barriers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.output, args.accelerator, args.workers)
