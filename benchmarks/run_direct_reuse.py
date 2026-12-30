"""Collect two short calibrations and compare five dynamic cluster launches per held-out seed."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_preview import BUDGET, TOLERANCE, ProbeDesign, _before, _case, _prepare_imports
from benchmarks.run_probe_payback import _prepare, _feedback


PROTOCOL = "direct-reuse-v1"
ORDER = ("pinned", "profiles", "fresh", "zero", "paired")
STEPS = 512
CASES = ((55501, 64, ("collect",)), (55502, 64, ("confirm",)),
         (55511, STEPS, ORDER), (55512, STEPS, ORDER[::-1]))
MANUAL = {"pinned": (0,), "paired": (0, 1)}
SPEC = ProbeDesign(2.15, 64, dict(collect=0, confirm=1, pinned=0, paired=0, profiles=2, fresh=2, zero=0),
                   ("collect", "confirm"))


class _Routes:
    """No raw cache or feedback from another held-out job is permitted."""
    def __init__(self, prior, accelerator):
        self.prior = prior
        self.accelerator = accelerator

    def prepare(self, work, name):
        flags, private, snapshot = _prepare(work, name, self.accelerator, self.prior, SPEC)
        if name in MANUAL:
            # Fixed ranks cannot be combined with the accelerator-only shortlist.
            flags.remove("--accelerator-primary")
            flags += ["--fixed-ranks", *MANUAL[name]]
        if name != "fresh":
            flags[flags.index("--probe-budget-seconds") + 1] = 0.
        if name == "profiles":
            flags.append("--reuse-calibrations")
        if name == "fresh":
            flags.append("--calibrate")
        return flags, private, snapshot

    def record(self, row, raw, name, private, snapshot):
        sources = {"profiles": ("profiles", "budget"), "fresh": ("measured",), "zero": ("budget",)}
        _feedback(row, raw, name, private, snapshot, [] if name in MANUAL else self.prior, SPEC,
                  sources=sources.get(name, ("manual",)))
        if name in MANUAL and row["device_selection"]["selected_ranks"] != list(MANUAL[name]):
            raise ValueError("Unexpected fixed devices")


def _preview(command, env, private, name):
    # This independent preview has its own end-to-end cost and may not decide training.
    return _before(command, env, private, name) if name == "profiles" else None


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
