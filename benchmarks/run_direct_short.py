"""Independent 128-step companion to the five-way dynamic cluster comparison."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_direct_reuse import BUDGET, ORDER, SPEC, TOLERANCE, _Routes, _preview
from benchmarks.run_probe_payback import _case, _prepare_imports


PROTOCOL = "direct-short-v1"
STEPS = 128
CASES = ((55521, 64, ("collect",)), (55522, 64, ("confirm",)),
         (55531, STEPS, ORDER), (55532, STEPS, ORDER[::-1]))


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
        _case(folder, case, accelerator, prior, save, env, spec=SPEC, quality_inputs={}, sequence=routes, before=_preview)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    measure(options.output, options.accelerator)
