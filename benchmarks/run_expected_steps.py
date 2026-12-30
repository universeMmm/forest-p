"""Measure trial admission using frozen quality reports from independent seeds.

Do not reuse calibration histories, timings or caches between arms. Include
parsing and validating the reports in the cost of the forecast arm.
"""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_probe_payback import BUDGET, TOLERANCE, ProbeDesign, _case, _prepare_imports

PROTOCOL = "tiny-expected-steps-v1"
ORDER = ("single", "joint", "zero", "cold", "forecast")
FIXED = ("single", "joint")
# Both training limits and all held-out seeds are fixed before any run.
DESIGNS = (
    ("short", 2.75, 16, 512, (54901, 54902), (54911, 54912)),
    ("long", 1.68, 128, 1792, (54921,), (54931, 54932)),
)


def design(target, every):
    return ProbeDesign(target, every, dict(cold=0, zero=0, forecast=0), ())


def measure(folder, accelerator):
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, cases=[], complete=False)

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for group, target, every, limit, prior_seeds, held_out in DESIGNS:
        spec = design(target, every)
        reports = []
        for i, seed in enumerate(prior_seeds + held_out):
            previous = seed in prior_seeds
            order = ("single",) if previous else ORDER if seed == held_out[0] else ORDER[::-1]
            case = dict(group=group, seed=seed, steps=limit, order=list(order), runs={})
            data["cases"].append(case)
            _case(folder, case, accelerator, [], save, env, spec=spec,
                  quality_inputs={"forecast": tuple(reports)})
            if previous:
                reports.append(folder / f"{seed}-{limit}" / "single.json")
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    measure(options.output, options.accelerator)
