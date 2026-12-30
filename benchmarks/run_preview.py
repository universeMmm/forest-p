"""Compare read-only forecasts with independent training processes on two unseen seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_probe_payback import BUDGET, TOLERANCE, ProbeDesign, _case, _file_hash, _prepare_imports


PROTOCOL = "tiny-preview-v1"
ORDER = ("single", "joint", "zero", "cold", "two", "two_median", "two_eligible")
SPEC = ProbeDesign(2.15, 64, dict(collect=0, confirm=1, zero=0, cold=0, two=2, two_median=2, two_eligible=2),
                   ("collect", "confirm"))
CASES = ((55101, 64, ("collect",)), (55102, 64, ("confirm",)),
         (55111, 384, ORDER), (55112, 384, ORDER[::-1]))


def _state(folder):
    # Ignore access times. Include directories to catch creation and removal
    # of temporary siblings next to a history, cache, trace or output file.
    files = [(str(path.relative_to(folder)), path.stat().st_mtime_ns,
              _file_hash(path) if path.is_file() else None)
             for path in (folder, *sorted(folder.rglob("*")))]
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def _before(command, env, private, name):
    previews = []
    for runs in ((1, 3, 8) if name == "two_eligible" else (1,)):
        args = [sys.executable, "-B", str(Path(__file__).with_name("hybrid_decoder_scaling.py")),
                *map(str, command), "--preview-devices"]
        if runs != 1:
            args.extend(["--expected-runs", str(runs)])
        before = _state(private.parent)
        start = time.perf_counter()
        raw = subprocess.check_output(args, env=env)
        wall = time.perf_counter() - start
        after = _state(private.parent)
        report = json.loads(raw)
        if before != after or report["preview"] is not True or report["cache_written"] is not False:
            raise ValueError("Preview changed run files or returned a training decision")
        previews.append(dict(runs=runs, wall_s=wall, before=before, after=after, report=report))
    return previews


def measure(folder, accelerator):
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, cases=[], complete=False)
    prior = []

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in CASES:
        case = dict(group="fixed", seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        _case(folder, case, accelerator, prior, save, env, spec=SPEC, before=_before, quality_inputs={})
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    measure(options.output, options.accelerator)
