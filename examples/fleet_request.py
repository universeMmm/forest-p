"""Submit synthetic forecast requests without first launching a worker on every host.

Use an installed dev50 controller with the sibling benchmarks directory.
See benchmarks/FLEET.md for connection setup and scope of the measurements.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
from time import perf_counter

from forest_p.cluster import load_cluster_config
from forest_p.experiments import ExperimentHistory, Payback, RunEstimate

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/measure_fleet.py"))
GROUPS = runner["GROUPS"]
ROSTER = runner["ROSTER"]


def connections(args):
    args.cfg = load_cluster_config(args.config)
    if (len(args.cfg.nodes) != 3 or args.cfg.master_addr != "127.0.0.1"
            or args.cfg.launch_kwargs()["node_rank"] != 0):
        raise ValueError("Use the local Mac as the root of the three-host loopback configuration")
    args.peers = {}
    for i, endpoint in enumerate((args.mac, args.ubuntu), 1):
        if endpoint is None:
            continue
        alias, config, mux = endpoint
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9.-]*", alias):
            raise ValueError("Use a configured SSH alias")
        args.peers[i] = (["ssh", "-F", config, "-S", mux, "-o", "BatchMode=yes", "-o",
                          "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no"], alias)
    if (args.mac and args.ubuntu and Path(args.mac[2]).is_socket()
            and Path(args.ubuntu[2]).is_socket() and os.path.samefile(args.mac[2], args.ubuntu[2])):
        raise ValueError("Use separate SSH sessions for the two helpers")
    # Match the measurement controller. A deployment revision separates link or hardware changes.
    key = args.config.read_bytes() + json.dumps([args.versions, args.peers]).encode()
    if args.revision:
        key += json.dumps(args.revision).encode()
    args.env = sha256(key).hexdigest()


def connected(peer):
    """Check an existing mux without opening a fresh SSH session."""
    ssh, alias = peer
    if not Path(ssh[ssh.index("-S") + 1]).is_socket():
        return False
    try:
        return subprocess.run([*ssh, "-O", "check", alias], timeout=3, stdin=subprocess.DEVNULL,
                              capture_output=True).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def prefer_single(plan):
    """Require a repeated, strict observed gain over the best available single."""
    if plan["selected"] != "joint" or not plan["plans"]["single"]:
        return False
    cost = plan["history"]["payback"]
    return (cost["status"] != "measured" or cost["selected_forecast"]["high_seconds"]
            >= (1 - plan["min_gain"]) * cost["baseline_forecast"]["low_seconds"])


def request(args, first_seed):
    started = perf_counter()
    seeds = list(range(first_seed, first_seed + args.count))
    groups = {tuple(sorted(g)): mode for mode, g in GROUPS.items()
              if mode != "parallel" or args.count == 3}
    if args.mode != "auto" and args.mode not in groups.values():
        raise ValueError("parallel needs exactly three jobs")
    nodes = {0} | {i for i, peer in args.peers.items() if connected(peer)}
    usable = {g: name for g, name in groups.items() if all(ROSTER[k][0] in nodes for k in g)}
    history = ExperimentHistory(args.history, f"{runner['REVISION']}-{args.count}-{args.steps}",
                                environment=args.env)
    decision = None
    known = {}
    chosen = args.mode
    reason = "manual"
    if chosen == "auto":
        options = {"request": [RunEstimate(g) for g in usable]}
        plan = history.plan(options, payback=Payback(1, 0.))
        known = {groups[tuple(r["assignments"]["request"])]: r["seconds"]
                 for r in plan["history"]["observations"] if not r["rejection"]}
        if plan["selected"]:
            conservative = args.conservative and prefer_single(plan)
            decision = history.plan(options, strategy="single") if conservative else plan
            if not decision["selected"]:
                raise RuntimeError("The single-device evidence expired during planning")
            selected = decision["plans"][decision["selected"]]
            chosen = groups[tuple(selected["schedule"][0]["resources"])]
            reason = "uncertain_gain" if conservative else plan["reason"]
        else:
            chosen = "m5cpu"
            reason = "no_eligible_history"
    if chosen not in usable.values():
        raise ValueError("The requested helper has no active SSH connection")
    row = dict(seeds=seeds, steps=args.steps, requested=args.mode, chosen=chosen, reason=reason,
               unavailable=sorted(set(groups.values()) - set(usable.values())), prices_s=known,
               conservative=args.conservative, plan_only=args.plan_only)
    if args.plan_only:
        return row

    results = []

    def run(task, resources, attempt):
        if groups[resources] != chosen:
            raise RuntimeError("History and requested placement disagree")
        outcome = runner["submit"](args, chosen, seeds, args.steps, None)
        results.extend(outcome["jobs"])
        return {"quality_ok": True}

    # Never silently restart on another host after a callback has begun.
    report = (history.execute(decision, run) if decision is not None
              else history.run({"request": GROUPS[chosen]}, run))
    if not report["quality_ok"] or len(results) != len(seeds):
        raise RuntimeError("Training failed on " + chosen + ". Check the worker logs before retrying.")
    row.update(wall_s=perf_counter() - started, recorded=report["history"]["status"],
               results=[dict(seed=j["seed"], samples=j["samples"], validation=j["validation"],
                             quality=j["quality"]) for j in results])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "history", "worker-python"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("mac", "ubuntu"):
        p.add_argument("--" + name, nargs=3, metavar=("ALIAS", "SSH_CONFIG", "SOCKET"))
    p.add_argument("--versions", nargs=3, default=["2.15.0", "2.15.0", "2.10.0+cpu"])
    p.add_argument("--revision", default="", help="Change this when hosts or links change")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--count", type=int, choices=(1, 3), default=1)
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="First seed of each request")
    p.add_argument("--mode", default="auto", choices=("auto", *GROUPS))
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--conservative", action="store_true",
                   help="When auto can use a single device, require repeated gains even at observed extremes")
    args = p.parse_args()
    if args.steps <= 0:
        p.error("Use a positive number of steps")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    connections(args)
    for first in args.seeds:
        print(json.dumps(request(args, first), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
