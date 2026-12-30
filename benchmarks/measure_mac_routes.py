"""Interleave two controller environments on the same two synthetic workloads.

The base controller needs forest-p only. Both arms call the same local and
remote training interpreters. Run manually after configuring the two hosts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import time


HERE = Path(__file__).resolve().parent
FIXED = ("local-cpu", "remote-mps", "pair", "local-mps", "remote-cpu")
ORDERS = (FIXED, ("history", *FIXED, "zero", "probe", "reuse"),
          ("probe", "reuse", "zero", *reversed(FIXED), "history"))


def schedule(first):
    for i, modes in enumerate(ORDERS):
        for j, mode in enumerate(modes):
            variants = ["full", "base"]
            if i and mode in FIXED and mode != "pair":
                variants.append("direct")
            if (j + i) % 2:
                variants.reverse()
            for variant in variants:
                yield first + i, mode, variant


def command(args, variant, seed, mode):
    if variant == "direct":
        place, device = mode.split("-")
        flags = ["--steps", "12", "--seed", str(seed), "--mode", device, "--job", secrets.token_hex(10)]
        if place == "local":
            return [args.worker_python, "-IB", HERE / "mac_forecast.py", "--config", args.config, *flags]
        remote = [args.remote_python, "-IB", "mac_forecast.py", "--config", "cluster.json", *flags]
        return ["ssh", "-F", args.ssh_config, "-S", args.socket, "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-n", args.host,
                "set -eu; umask 077; cd " + shlex.quote(args.remote_dir) +
                "; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; exec " + shlex.join(remote)]
    folder = args.output / variant / str(seed)
    if mode == "history":
        # Never use observations from the other arm, or from either held-out seed.
        folder = args.output / variant / (str(seed) + "-prior")
        shutil.copytree(args.output / variant / str(args.first_seed), folder)
    python = args.worker_python if variant == "full" else args.base_python
    return [python, "-IB", HERE / "run_mac_forecast.py", "--worker-python", args.worker_python,
            "--host", args.host, "--ssh-config", args.ssh_config, "--socket", args.socket,
            "--config", args.config, "--remote-dir", args.remote_dir, "--remote-python", args.remote_python,
            "--history-dir", folder, "--environment", "two-mac-v1", "--steps", "12",
            "--seed", str(seed), "--mode", mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("worker-python", "base-python", "socket", "ssh-config", "config", "output"):
        parser.add_argument("--"+option, type=Path, required=True)
    for option in ("host", "remote-dir", "remote-python"):
        parser.add_argument("--"+option, required=True)
    parser.add_argument("--first-seed", type=int, default=84521)
    args = parser.parse_args()
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", args.host)
            or args.remote_dir.startswith("-") or not args.socket.is_socket()):
        parser.error("use an existing SSH connection and a host alias")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for python, expected in ((args.worker_python, "True"), (args.base_python, "False")):
        actual = subprocess.check_output([python, "-IB", "-c",
            "import sys,forest_p; print('torch' in sys.modules)"], env=env, text=True).strip()
        if actual != expected:
            raise RuntimeError("use separate full and base-only controller environments")
    script = HERE / "run_mac_forecast.py"
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    for seed, mode, variant in schedule(args.first_seed):
        tag = f"{seed}-{mode}-{variant}"
        cmd = command(args, variant, seed, mode)
        with (args.output / (tag+".log")).open("xb") as log:
            start = time.perf_counter()
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=log, timeout=260)
            elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            raise RuntimeError("check " + tag + ".log")
        if hashlib.sha256(script.read_bytes()).hexdigest() != digest:
            raise RuntimeError("controller script changed")
        receipt = json.loads(proc.stdout)
        row = dict(variant=variant, action=mode, seed=seed, wall_s=elapsed, receipt=receipt)
        with (args.output / (tag+".json")).open("x") as out:
            json.dump(row, out, allow_nan=False, indent=2)
        if not receipt["result"]["quality"]["quality_ok"]:
            raise RuntimeError("quality check failed for "+tag)
        print(tag, round(elapsed, 4), receipt["mode"], (receipt.get("selection") or {}).get("selected"), flush=True)


if __name__ == "__main__":
    main()

