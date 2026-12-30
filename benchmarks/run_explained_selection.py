"""Record forecasts and actual intervals from the same launch, without a separate preview."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_direct_reuse import MANUAL, ORDER, SPEC, _Routes
from benchmarks.run_probe_payback import _case, _prepare_imports
from benchmarks.run_preview import BUDGET, TOLERANCE


PROTOCOL = "explained-selection-v1"
STEPS = 256
ROTATED = ORDER[2:] + ORDER[:2]
CASES = ((55601, 64, ("collect",)), (55602, 64, ("confirm",)),
         (55611, STEPS, ORDER), (55612, STEPS, ORDER[::-1]),
         (55613, STEPS, ROTATED), (55614, STEPS, ROTATED[::-1]))


def _check_capture(row, raw, dest):
    detail = raw["device_selection"]["explanation"]
    actual = detail["actual"]
    if (actual["steps"] != raw["steps"] or actual["training_seconds"] != raw["training_seconds"]
            or detail["source"] != row["source"] or actual["elapsed_seconds"] != row["stored"]["elapsed_s"]
            or detail["selection_seconds"] != row["selection_s"]):
        raise ValueError(f"Inconsistent launch explanation for {dest.name}")


def measure(folder, accelerator):
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, trainer_version=version("forest-p"),
                cases=[], complete=False)
    prior = []

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in CASES:
        case = dict(group="fixed", seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        routes = None if order[0] in SPEC.collect else _Routes(prior, accelerator)
        _case(folder, case, accelerator, prior, save, env, spec=SPEC, quality_inputs={}, sequence=routes,
              extra_flags=("--explain-selection",), capture=_check_capture)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    measure(options.output, options.accelerator)
