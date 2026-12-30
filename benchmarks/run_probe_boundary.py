"""Time forecast tolerance and prepared Python imports against independent controls.

Use an installed wheel with torch. The original environment and training
interpreter stay unchanged. Only prepared arms point to the new, private
bytecode directory. No device profile or history is shared across launches.
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run
from benchmarks.run_probe_budget import TOLERANCE, _flags as _fixed_flags, _measure


PROTOCOL = "tiny-probe-boundary-v1"
BUDGET = 10.5
ALLOWANCE = 1.
FULL_BUDGET = 60.
PREPARED = ("prepared", "prepared_guard", "prepared_zero")
AUTO = ("full", "guard", "tolerant", "zero", *PREPARED)
ARMS = ("single", "cpu", "joint", "full", "prepared", "guard", "tolerant", "prepared_guard", "zero", "prepared_zero")
CASES = ((54401, 128, ARMS), (54402, 128, ARMS[::-1]))


def _flags(work, accelerator, method):
    if method not in AUTO:
        return _fixed_flags(work, accelerator, method)
    private = work / method
    private.mkdir()
    for key in ("history", "cache"):
        (private / key).mkdir()
    budget = FULL_BUDGET if method in ("full", "prepared") else 0. if method.endswith("zero") else BUDGET
    flags = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", private / "history",
             "--selection-cache", private / "cache", "--guard-probe-budget", "--probe-budget-seconds", budget]
    if budget:
        flags.append("--calibrate")
    if method == "tolerant":
        flags.extend(["--probe-forecast-tolerance-seconds", ALLOWANCE])
    return flags


def measure(folder, accelerator):
    from forest_p.prepare_imports import prepare

    if sys.pycache_prefix is not None or "PYTHONPYCACHEPREFIX" in os.environ:
        raise ValueError("Start without a custom Python bytecode prefix")
    # The first call belongs to fixture generation, outside the measured work.
    prefix = (folder / "bytecode").absolute()
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, forecast_tolerance_seconds=ALLOWANCE,
                full_budget_seconds=FULL_BUDGET, complete=False, cases=[])

    def launch(command):
        if "preparation" not in data:
            data["preparation"] = prepare(prefix)
        if "--output" in command and command[command.index("--output") + 1].stem in PREPARED:
            return run(command, env=dict(os.environ, PYTHONPYCACHEPREFIX=str(prefix)))
        return run(command)

    return _measure(folder, data, CASES, AUTO, _flags, launch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
