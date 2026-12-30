"""Compare single-job and repeated device choices on two model widths with independent histories."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_preview import BUDGET, SPEC, TOLERANCE, _case, _prepare_imports
from benchmarks.run_repeat_training import Sequence


PROTOCOL = "robust-probe-v1"
AUTO = ("zero", "optimistic", "robust")
ORDER = ("single", "joint", *AUTO)
# Each workload gets its own pair of short calibrations. The tiny jobs
# start independently. Only the wide series updates a shared timing file.
DESIGNS = (("tiny", 55401, 64, 640, 1, ORDER), ("wide", 55421, 32, 128, 2, ORDER[::-1]))


def measure(folder, accelerator):
    env, prep = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=prep, trainer_version=version("forest-p"),
                cases=[], complete=False)

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    def run(seed, steps, order, sequence=None):
        case = dict(group="fixed", seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        _case(folder, case, accelerator, prior, save, env, spec=SPEC,
              sequence=sequence, quality_inputs={}, workload=workload)

    save()
    for workload, seed, calibration, steps, jobs, order in DESIGNS:
        prior = []
        for n, name in enumerate(SPEC.collect):
            run(seed + n, calibration, [name])
        for offset in (0, 1):
            if offset % jobs == 0:
                key = prior[-1][1]["device_selection"]["history_key"]
                chain = Sequence(folder / f"history-{workload}-{offset}", prior[-1], key, arms=AUTO, jobs=jobs)
            chain.index = offset % jobs
            run(seed + 10 + offset, steps, order if not offset else order[::-1], chain)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", required=True, choices=("mps", "cuda:0"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    measure(args.output, args.accelerator)
