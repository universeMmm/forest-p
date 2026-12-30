"""Measure the outer command cost of both preparation entry points.

Use the original study interpreter and environment with a fresh private
output directory. No Python bytecode directory from another run is used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_boundary import replay
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


def measure(study, output):
    if sys.pycache_prefix is not None or "PYTHONPYCACHEPREFIX" in os.environ:
        raise ValueError("Run without a custom Python bytecode prefix")
    data = _load(study)
    if "controls" not in data or "commands" in data:
        raise ValueError("Use combined.json from the prepared comparison")
    replay(data)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    commands = []
    source = Path(__file__).resolve().parents[1] / "python/forest_p/prepare_imports.py"
    for i, name in enumerate(("module", "script", "script", "module")):
        target = output / f"imports-{i}"
        entry = ["-m", "forest_p.prepare_imports"] if name == "module" else [str(source)]
        args = [sys.executable, "-B", *entry, "--output", str(target)]
        started = time.perf_counter()
        raw = subprocess.check_output(args)
        wall = time.perf_counter() - started
        receipt = json.loads(raw)
        files = list(target.rglob("*.pyc"))
        if len(files) != receipt["files"] or sum(f.stat().st_size for f in files) != receipt["bytes"]:
            raise ValueError("Bytecode accounting mismatch")
        commands.append(dict(method=name, wall_s=wall, receipt=receipt))
        print(name, wall, receipt, flush=True)
    archive = dict(data, commands=commands)
    replay(archive)
    write_json_atomic(output / "archive.json", archive, overwrite=False, trailing_newline=True)
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    measure(args.input, args.output)


if __name__ == "__main__":
    main()
