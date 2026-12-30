"""Time four consecutive, matched jobs per policy using a private, evolving cache and history."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_preview import BUDGET, SPEC, TOLERANCE, _case, _file_hash, _prepare_imports
from benchmarks.run_calibration_agreement import _cache, _stored
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_load_agreement import _count
from benchmarks.run_probe_windows import _trial_traces
from benchmarks.summarize_qwen_trials import _load
from forest_p import _selection_history as history


PROTOCOL = "tiny-repeat-payback-v1"
STEPS = 384
AUTO = ("zero", "optimistic", "eligible")
# Two reversed pairs. Each arm has the same average position.
ORDER = ("single", "eligible", "zero", "joint", "optimistic")
SWAP = ("joint", "optimistic", "single", "eligible", "zero")
CASES = ((55211, ORDER), (55212, ORDER[::-1]), (55213, SWAP), (55214, SWAP[::-1]))


class Sequence:
    def __init__(self, folder, prior, key, *, arms=AUTO, jobs=len(CASES)):
        self.jobs = jobs
        self.key = key
        self.dirs, self.previous, self.counts = {}, {}, {}
        for name in arms:
            root = folder / name
            root.mkdir(parents=True)
            self.dirs[name] = root
            (root / "cache").mkdir()
            if name != "zero":
                src, row = prior
                copytree(src / "history", root / "history")
                self.previous[name] = dict(row, cache=None)
                self.counts[name] = 2
            else:
                (root / "history").mkdir()
                self.previous[name] = None
                self.counts[name] = 0

    def snapshot(self, name):
        root, previous, count = self.dirs[name], self.previous[name], self.counts[name]
        folder = root / "history"
        if _count(folder) != count:
            raise ValueError("Unexpected history length")
        digest = _file_hash(folder / history._FILE) if count else None
        if previous and (digest != previous["history_sha256"] or _stored(folder, count, self.key) != previous["stored"]):
            raise ValueError("The preceding history was modified or expired")
        cache = previous["cache"] if previous else None
        if cache:
            file, = (root / "cache").glob("*.json")
            if file.stem != cache["cache_key"] or _file_hash(file) != cache["cache_sha256"]:
                raise ValueError("Changed cached comparison")
        elif list((root / "cache").glob("*.json")):
            raise ValueError("Unexpected cache")
        return dict(rows=count, history_sha256=digest, cache_sha256=cache["cache_sha256"] if cache else None)

    def prepare(self, work, name):
        root = self.dirs[name]
        private = work / name
        private.mkdir(parents=True)
        remaining = self.jobs - self.index
        flags = ["--mode", "cluster", "--device-policy", "auto", "--accelerator-primary",
                 "--probe-repeats", 5, "--history-dir", root / "history", "--selection-cache", root / "cache",
                 "--trace-probe-steps", private / "trace", "--guard-probe-budget", "--expected-runs", remaining,
                 "--probe-budget-seconds", 0. if name == "zero" else BUDGET]
        if name in ("eligible", "robust"):
            flags += ["--probe-payback", name]
        return flags, private, self.snapshot(name)

    def record(self, row, raw, name, private, snapshot):
        decision = row["device_selection"]
        if decision["history_key"] != self.key or row["source"] not in ("measured", "cache", "budget"):
            raise ValueError("Incompatible history or launch")
        root, count = self.dirs[name], self.counts[name] + 1
        measured = row["source"] == "measured"
        folder = root / "history"
        stored = _stored(folder, count, self.key)
        receipt = dict(status="recorded", reason="committed", full_calibration=measured)
        if raw["history_write"] != receipt or decision["cache_written"] != measured:
            raise ValueError("Missing launch feedback")
        cache = self.previous[name]["cache"] if self.previous[name] else None
        if measured or row["source"] == "cache":
            found = _cache(root / "cache", self.key, _profiles(decision))
            if not measured and found != cache:
                raise ValueError("Reused timings changed")
            cache = found
        row.update(snapshot=snapshot, history_write=raw["history_write"], history_count=count,
                   history_sha256=_file_hash(folder / history._FILE), stored=stored,
                   cache_count=len(list((root / "cache").glob("*.json"))), cache=cache,
                   trial_traces=_trial_traces(private, decision))
        self.previous[name], self.counts[name] = row, count
        self.snapshot(name)

    def preflight(self, folder, env):
        # One compatibility check, outside the five timed arms. Do not feed
        # its answer into any policy. A different package or import cache
        # must collect its own calibrations.
        self.index = 0
        flags, _, before = self.prepare(folder, "eligible")
        args = ["--workload", "tiny", "--batch", 64, "--steps", STEPS, "--seed", CASES[0][0],
                "--cpu-threads", 4, *flags, "--preview-devices"]
        start = time.perf_counter()
        report = json.loads(subprocess.check_output([sys.executable, "-B",
                            str(Path(__file__).with_name("hybrid_decoder_scaling.py")), *map(str, args)], env=env))
        wall = time.perf_counter() - start
        if (report["history_key"] != self.key or report["estimate"]["profile_count"] != 2
                or self.snapshot("eligible") != before):
            raise ValueError("Cannot reuse this pair. Run without --prior to gather a compatible pair.")
        return dict(report=report, wall_s=wall)


def measure(folder, accelerator, previous=None):
    if previous is None:
        env, preparation = _prepare_imports(folder)
        pair = []
        prior = []
        for seed, name in zip((55201, 55202), SPEC.collect, strict=True):
            case = dict(group="fixed", seed=seed, steps=64, order=[name], runs={})
            _case(folder, case, accelerator, prior, lambda: None, env, spec=SPEC, quality_inputs={})
            pair.append(case)
        last = prior[-1]
        origin = "new"
    else:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        old = _load(previous / "summary.json")
        if not old["complete"] or old["accelerator"] != accelerator or old["protocol"] != "tiny-preview-v1":
            raise ValueError("Expected a complete preview run on this accelerator")
        pair = old["cases"][:2]
        for case, name in zip(pair, SPEC.collect, strict=True):
            path = previous / f"{case['seed']}-64" / (name + ".json")
            if _file_hash(path) != case["runs"][name]["report_sha256"]:
                raise ValueError("Original calibration file changed")
        last = (previous / f"{pair[-1]['seed']}-64" / "confirm", pair[-1]["runs"]["confirm"])
        env = dict(os.environ, PYTHONPYCACHEPREFIX=str((previous / "imports").absolute()))
        preparation = None
        origin = "previous"
    sequence = Sequence(folder / "chains", last, last[1]["device_selection"]["history_key"])
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, trainer_version=version("forest-p"),
                prior=pair, origin=origin, preflight=sequence.preflight(folder / "preflight", env),
                cases=[], complete=False)

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    print("preflight", data["trainer_version"], data["preflight"]["report"]["estimate"]["minimum_runs"], flush=True)
    for index, (seed, order) in enumerate(CASES):
        sequence.index = index
        case = dict(group="fixed", seed=seed, steps=STEPS, order=list(order), runs={})
        data["cases"].append(case)
        _case(folder, case, accelerator, [], save, env, spec=SPEC, sequence=sequence, quality_inputs={})
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="Optional complete run_preview directory on the same installation")
    options = parser.parse_args()
    measure(options.output, options.accelerator, options.prior)
