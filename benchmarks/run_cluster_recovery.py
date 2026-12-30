"""Reproduce the six-stage dev50 forecast exercise from an Apple Silicon Mac.

Uses two existing SSH control connections and preinstalled copies of the recipes.
Only the synthetic Ubuntu worker exits early. Checkpoints stay on this Mac.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import shlex
import shutil
import sys
from time import perf_counter

from forest_p.cluster import load_cluster_config

HERE = Path(__file__).resolve().parent
WORKER = HERE / "cluster_recovery.py"
RECIPE = HERE.parent / "examples/forecast.py"
transport = runpy.run_path(str(HERE / "run_mac_forecast.py"))
require = transport["require"]


def snapshots(directory):
    result = {}
    for path in sorted(directory.glob("forest-p-v1-*/*.pt")):
        cursor, _, expected = path.stem.split("-")
        key = str(int(cursor))
        actual = sha256(path.read_bytes()).hexdigest()
        require(actual == expected and key not in result, "invalid or duplicate snapshot")
        result[key] = actual
    return result


def remote_command(node, options):
    checker = "shasum -a 256" if node == 1 else "sha256sum"
    manifest = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (WORKER, RECIPE))
    return ('set -eu; cd "$HOME/.forest-p/dev50/recovery"; '
            f"printf %s {shlex.quote(manifest)} | {checker} -c - >&2; "
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; "
            "exec ../venv/bin/python -IB cluster_recovery.py " + shlex.join(options))


def stage(cfg, peers, phase, state):
    size = 3 if phase in ("reference", "fault", "same") else 2
    prefix = "forecast" + secrets.token_hex(10)
    port = cfg.master_port
    commands = []
    with ExitStack() as tunnels:
        for rank in range(size):
            options = [phase, str(rank), prefix, str(port), "--recipe", RECIPE.name if rank else str(RECIPE),
                       "--state", "unused" if rank else str(state)]
            if rank == 0:
                command = [sys.executable, "-IB", str(WORKER), *options]
            else:
                alias, config, mux = peers[rank - 1]
                ssh = ["ssh", "-F", config, "-S", mux, "-o", "BatchMode=yes"]
                tunnels.enter_context(transport["_forward"](ssh, alias, port))
                command = [*ssh, "-n", alias, remote_command(rank, options)]
            commands.append((rank, command))
        start = perf_counter()
        results = transport["_run"](commands, port)
        elapsed = perf_counter() - start
    rows = []
    for node, receipt in results:
        require(receipt["host"] == cfg.nodes[node] and receipt["prefix"] == prefix
                and receipt["phase"] == phase and receipt["node"] == node, "unexpected launch receipt")
        rows.append(receipt["row"])
    return dict(phase=phase, workers=rows, snapshots=snapshots(state), wall_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    for name in ("mac", "ubuntu"):
        parser.add_argument("--" + name, nargs=3, metavar=("ALIAS", "SSH_CONFIG", "SOCKET"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New, private directory on rank zero")
    parser.add_argument("--simulate-helper-exit", action="store_true", required=True,
                        help="Exit our own Ubuntu training child before update 3")
    args = parser.parse_args()
    cfg = load_cluster_config(args.config)
    require(len(cfg.nodes) == 3 and cfg.launch_kwargs()["node_rank"] == 0
            and cfg.master_addr == "127.0.0.1" and cfg.timeout_seconds == 65, "invalid lab topology")
    peers = (args.mac, args.ubuntu)
    for alias, config, mux in peers:
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", alias) and Path(config).is_file()
                and Path(mux).is_socket(), "use a configured host and its private SSH control socket")
    require(not os.path.samefile(args.mac[2], args.ubuntu[2]), "two different SSH connections required")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    phases = []
    for phase in ("reference", "fault", "same", "strict", "shrink", "repeat"):
        state = args.out / ("shrink" if phase in ("strict", "repeat") else phase)
        if phase in ("same", "strict"):
            shutil.copytree(args.out / "fault", state)
        row = stage(cfg, peers, phase, state)
        phases.append(row)
        print(phase, "snapshots", list(row["snapshots"]), flush=True)
    report = dict(schema=1, runs=[dict(phases=phases)])
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    runpy.run_path(str(HERE / "check_cluster_recovery.py"))["verify"](report)
    print("Verified", path)


if __name__ == "__main__":
    main()
