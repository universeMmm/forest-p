"""Prepare a private Python bytecode directory for repeated training launches.

Run this once with the training interpreter. Set PYTHONPYCACHEPREFIX to the
same absolute directory on subsequent launches. Never share this directory
between users. Python will load executable bytecode from it.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


# Populate only imports involved in creating a CPU optimizer. No data,
# model, device discovery, training workers or user callbacks are required.
_IMPORTS = """\
import os, sys
if sys.dont_write_bytecode or sys.pycache_prefix != os.environ["PYTHONPYCACHEPREFIX"]:
    raise RuntimeError("Private bytecode directory is unavailable")
import torch
from forest_p.cluster import AutoDevices
from forest_p.training import TrainingJob
torch.optim.AdamW([torch.zeros(1, device="cpu", requires_grad=True)])
"""


def prepare(directory):
    """Create a new directory and return observed preparation cost and size."""
    started = time.perf_counter()
    path = Path(directory).absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise OSError("Bytecode directory must be private")
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(path))
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    # Avoid inheriting -B, which would silently leave the directory empty.
    subprocess.run([sys.executable, "-c", _IMPORTS], env=env, check=True)
    files = list(path.rglob("*.pyc"))
    size = sum(f.stat().st_size for f in files)
    if not size or not any(f.parent.name == "torch" and f.name.startswith("__init__.") for f in files):
        raise RuntimeError("PyTorch bytecode was not generated")
    return dict(seconds=time.perf_counter() - started, files=len(files), bytes=size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New private directory for Python bytecode")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args.output), allow_nan=False))
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
