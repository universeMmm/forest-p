"""Compare complete forecast requests from a persistent dev50 controller on macOS.

A request contains one or three independently seeded jobs. Each assignment
reserves exactly the devices it uses. A parallel assignment is one indivisible
request: its measured time is never reused for an individual member.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
import subprocess
import sys
from time import perf_counter

from forest_p.cluster import load_cluster_config
from forest_p.experiments import ExperimentHistory, RunEstimate

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "fleet_forecast.py"
RECIPE = HERE.parent / "examples/forecast.py"
REVISION = sha256(SCRIPT.read_bytes() + RECIPE.read_bytes()).hexdigest()
transport = runpy.run_path(str(HERE / "run_mac_forecast.py"))
require = transport["require"]
ROSTER = {"m5mps": (0, "mps"), "m5cpu": (0, "cpu"), "m4mps": (1, "mps"),
          "m4cpu": (1, "cpu"), "linux": (2, "cpu")}
GROUPS = {name: (name,) for name in ROSTER}
GROUPS.update(pair=("m5mps", "m4mps"), mixed=("m5mps", "linux"),
              trio=("m5mps", "m4mps", "linux"), parallel=("m5cpu", "m4cpu", "linux"))
AUTO = ("zero", "probe", "reuse")


def actions(block, count):
    fixed = ["m5cpu", "m4mps", "trio", "linux", "mixed", "m4cpu", "pair", "m5mps"]
    if count == 3:
        fixed.insert(4, "parallel")
    if block % 2:
        fixed.reverse()
    if block < 2:
        return fixed
    extras = list(AUTO) if count == 1 else []
    return ["history", *fixed, *extras] if block == 2 else [*extras, *fixed, "history"]


def command(args, node, mode, prefix, seeds, steps, cache):
    opts = [mode, str(node), str(args.cfg.master_port), prefix, str(steps), *map(str, seeds)]
    if not node:
        if cache is not None:
            opts += ["--cache", str(cache)]
        return [str(args.worker_python), "-IB", str(SCRIPT), *opts]
    ssh, host = args.peers[node]
    script = ('set -eu; umask 077; cd "$HOME/.forest-p/dev50/fleet"; '
              'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; '
              'exec ../venv/bin/python -IB fleet_forecast.py ' + shlex.join(opts))
    return [*ssh, "-n", host, script]


def launch(args, mode, seeds, steps, cache):
    prefix = secrets.token_hex(12)
    if mode in ROSTER:
        node, op = ROSTER[mode]
        nodes = [node]
    else:
        nodes = [0, 1, 2] if mode in AUTO else [ROSTER[d][0] for d in GROUPS[mode]]
        op = mode
    with ExitStack() as stack:
        commands = []
        for node in nodes:
            if node and len(nodes) > 1:
                stack.enter_context(transport["_forward"](*args.peers[node], args.cfg.master_port))
            commands.append((node, command(args, node, op, prefix, seeds, steps, cache)))
        if len(nodes) == 1:
            out = subprocess.check_output(commands[0][1], stdin=subprocess.DEVNULL, timeout=150)
            receipts = [(nodes[0], json.loads(out))]
        else:
            receipts = transport["_run"](commands, args.cfg.master_port)
    selection = receipts[0][1]["selection"]
    roots = []
    for node, r in receipts:
        require(r["host"] == args.cfg.nodes[node] and r["node"] == node and r["mode"] == op
                and r["prefix"] == prefix and r["revision"] == REVISION and r["selection"] == selection
                and r["package"] == "0.5.0.dev50" and r["torch"] == args.versions[node], "wrong participant")
        if r["jobs"]:
            roots.append((node, r["jobs"]))
    participants = ([list(ROSTER.values())[i] for i in selection["ranks"]] if mode in AUTO
                    else [ROSTER[k] for k in GROUPS[mode]])
    require(len(roots) == 1 and roots[0][0] == participants[0][0], "wrong root")
    jobs = roots[0][1]
    require([j["seed"] for j in jobs] == seeds, "seed order changed")
    for j in jobs:
        require([(w["node"], w["device"]) for w in j["workers"]] == participants
                and j["quality"]["quality_ok"] and j["quality"]["optimizer_steps"] == steps
                and sum(j["samples"]) == steps * 7, "training mismatch")
    if mode in AUTO:
        source = dict(zero="budget", probe="measured", reuse="cache")[mode]
        require(selection["source"] == source, f"expected {source}, got {selection['source']}")
    return jobs, selection


def submit(args, mode, seeds, steps, cache):
    if mode != "parallel":
        jobs, selection = launch(args, mode, seeds, steps, cache)
        return dict(chosen=mode, jobs=jobs, selection=selection)
    started = perf_counter()

    def run(device, seed):
        begin = perf_counter() - started
        jobs, _ = launch(args, device, [seed], steps, None)
        return jobs[0], [begin, perf_counter() - started]

    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(run, GROUPS["parallel"], seeds))
    spans = [r[1] for r in records]
    require(max(s for s, _ in spans) < min(e for _, e in spans), "jobs did not overlap")
    return dict(chosen=mode, jobs=[r[0] for r in records], selection=None, spans=spans)


def trial(args, block, action, seeds, steps):
    modes = actions(0, len(seeds))
    groups = {tuple(sorted(GROUPS[m])): m for m in modes}
    cache = args.out / f"calibration-{block}" if action in ("probe", "reuse") else None
    history_dir = args.out / "prior"
    if block >= 2 and action == "history":
        # Neither control times nor the other held-out block can affect a decision.
        history_dir = args.out / f"copy-{block}"
        shutil.copytree(args.out / "prior", history_dir)
    start = perf_counter()
    summary = None
    if action in AUTO or (block >= 2 and action != "history"):
        data = submit(args, action, seeds, steps, cache)
        elapsed = perf_counter() - start
    else:
        history = ExperimentHistory(history_dir, f"{REVISION}-{len(seeds)}-{steps}", environment=args.env)
        data = {}

        def callback(task, resources, attempt):
            try:
                data.update(submit(args, groups[resources], seeds, steps, None))
            except Exception as exc:
                data["error"] = exc
                raise
            return {"quality_ok": True}

        if action == "history":
            plan = history.plan({"request": [RunEstimate(g) for g in groups]})
            prices = {groups[tuple(r["assignments"]["request"])]: r["seconds"]
                      for r in plan["history"]["observations"] if not r["rejection"]}
            require(set(prices) == set(modes) and plan["selected"], "incomplete prior")
            summary = dict(source=plan["selected"], reason=plan["reason"], seconds=prices,
                           predicted_s=plan["plans"][plan["selected"]]["makespan_seconds"])
            report = history.execute(plan, callback)
        else:
            report = history.run({"request": GROUPS[action]}, callback)
        if "error" in data:
            raise data["error"]
        require(report["quality_ok"] and report["history"]["status"] == "recorded", "unrecorded job")
        elapsed = report["makespan_seconds"]
    return dict(block=block, seeds=seeds, steps=steps, action=action, elapsed_s=elapsed,
                wall_s=perf_counter() - start, plan=summary, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "worker-python", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("mac", "ubuntu"):
        parser.add_argument("--" + name, nargs=3, metavar=("ALIAS", "SSH_CONFIG", "SOCKET"), required=True)
    parser.add_argument("--count", type=int, choices=(1, 3), required=True)
    parser.add_argument("--first-seed", type=int, default=94631)
    parser.add_argument("--versions", nargs=3, default=["2.15.0", "2.15.0", "2.10.0+cpu"])
    args = parser.parse_args()
    args.cfg = load_cluster_config(args.config)
    require(len(args.cfg.nodes) == 3 and args.cfg.master_addr == "127.0.0.1"
            and args.cfg.launch_kwargs()["node_rank"] == 0, "run from first loopback host")
    require(not os.path.samefile(args.mac[2], args.ubuntu[2]), "need two different SSH sessions")
    args.peers = {}
    for i, (alias, config, mux) in enumerate((args.mac, args.ubuntu), 1):
        require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9.-]*", alias) and Path(mux).is_socket(),
                "configure an SSH alias and open a private control socket")
        args.peers[i] = (["ssh", "-F", config, "-S", mux, "-o", "BatchMode=yes", "-o",
                          "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no"], alias)
    args.env = sha256(args.config.read_bytes() + json.dumps([args.versions, args.peers]).encode()).hexdigest()
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.out.mkdir(exist_ok=False, parents=True)
    steps = 12 if args.count == 1 else 48
    for block in range(4):
        first = args.first_seed + block * 10
        seeds = list(range(first, first + args.count))
        for action in actions(block, args.count):
            row = trial(args, block, action, seeds, steps)
            with (args.out / f"{block}-{action}.json").open("x") as out:
                json.dump(row, out, allow_nan=False)
            print(block, action, row["chosen"], round(row["wall_s"], 4),
                  (row["selection"] or {}).get("ranks"), flush=True)


if __name__ == "__main__":
    main()
