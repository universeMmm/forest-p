"""Repeat fixed and zero-budget controls in the same prepared interpreter environment.

Run after run_probe_boundary.py, on the same host and installed interpreter.
Only use a private directory you just created yourself. Its bytecode is executable.
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run
from benchmarks.report import write_json_atomic
from benchmarks.run_probe_boundary import CASES, PROTOCOL, TOLERANCE, _flags
from benchmarks.run_probe_budget import _measure
from benchmarks.summarize_qwen_trials import _load


ORDER = ("single", "cpu", "joint", "prepared_zero")
CONTROLS = tuple((seed, steps, ORDER if i == 0 else ORDER[::-1]) for i, (seed, steps, _) in enumerate(CASES))


def measure(folder):
    from benchmarks.check_probe_boundary import replay

    source = _load(folder / "summary.json")
    replay(source)
    prefix = (folder / "bytecode").absolute()
    files = list(prefix.rglob("*.pyc"))
    if (prefix.is_symlink() or (os.name == "posix" and prefix.stat().st_mode & 0o077)
            or len(files) != source["preparation"]["files"]
            or sum(f.stat().st_size for f in files) != source["preparation"]["bytes"]):
        raise ValueError("Missing or changed private bytecode directory")
    prepared = dict(os.environ, PYTHONPYCACHEPREFIX=str(prefix))
    data = dict(protocol=PROTOCOL + "-controls", accelerator=source["accelerator"], batch=64, precision="float32",
                cpu_threads=4, tolerance=TOLERANCE, complete=False, cases=[])

    def launch(command):
        return run(command, env=prepared)

    controls = _measure(folder / "controls", data, CONTROLS, ("prepared_zero",), _flags, launch)
    result = dict(source, controls=controls)
    replay(result)
    write_json_atomic(folder / "combined.json", result, trailing_newline=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Your own trusted run_probe_boundary output")
    args = parser.parse_args(argv)
    measure(args.study)


if __name__ == "__main__":
    main()
