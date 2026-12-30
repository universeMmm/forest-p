"""Time the two-Mac synthetic benchmark over an existing SSH control connection.

Requires trusted matching recipes, an existing loopback cluster configuration,
and explicit paths to the local SSH config and the owner's private control socket.
The benchmark does not copy files, configure logins or start background services.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from forest_p.cluster import load_cluster_config
from forest_p.experiments import ExperimentHistory, RunEstimate


SCRIPT = Path(__file__).with_name("mac_forecast.py").resolve()
RECIPE = SCRIPT.parent.parent / "examples/forecast.py"
GROUPS = {"local-cpu": ("local-cpu",), "local-mps": ("local-mps",),
          "remote-cpu": ("remote-cpu",), "remote-mps": ("remote-mps",),
          "pair": ("local-mps", "remote-mps")}
ROSTER = [(0, "mps"), (0, "cpu"), (1, "mps"), (1, "cpu")]
MODES = (*GROUPS, "zero", "probe", "reuse", "history")
SOURCES = {"pair": "manual", "zero": "budget", "probe": "measured", "reuse": "cache"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def _forward(ssh, host, port):
    rule = f"127.0.0.1:{port}:127.0.0.1:{port}"
    command = [*ssh, "-O"]
    subprocess.run([*command, "forward", "-R", rule, host], check=True, timeout=10)
    try:
        yield
    finally:
        subprocess.run([*command, "cancel", "-R", rule, host], check=True, timeout=10)


def _wait_for_listener(proc, port):
    deadline = perf_counter() + 25
    while perf_counter() < deadline:
        require(proc.poll() is None, "root exited before opening its store")
        result = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", str(proc.pid),
                                 f"-iTCP:{port}", "-sTCP:LISTEN"], timeout=3, capture_output=True)
        if result.returncode == 0 and f"127.0.0.1:{port} (LISTEN)".encode() in result.stdout:
            return
        sleep(.1)
    raise TimeoutError("local TCPStore never started")


def _run(commands, port):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory() as td:
        tasks = []
        try:
            for node, command in commands:
                if tasks:
                    _wait_for_listener(tasks[0][1], port)
                path = Path(td) / str(node)
                with path.open("xb") as out:
                    proc = subprocess.Popen(command, env=env, stdout=out, stdin=subprocess.DEVNULL)
                tasks.append((node, proc, path))
            deadline = perf_counter() + 220
            while perf_counter() < deadline:
                state = [p.poll() for _, p, _ in tasks]
                require(all(code in (0, None) for code in state), f"worker exits {state}")
                if None not in state:
                    return [(node, json.loads(path.read_bytes())) for node, _, path in tasks]
                sleep(.025)
            raise TimeoutError("job timed out")
        finally:
            for _, p, _ in tasks:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()


def check_selection(mode, decision):
    """Verify the requested route was exercised, including the cache-hit case."""
    require(decision["source"] == SOURCES[mode], f"unexpected route for {mode}: {decision['source']}")
    ranks = decision["selected"]
    require(ranks and len(set(ranks)) == len(ranks) and
            all(type(i) is int and 0 <= i < len(ROSTER) for i in ranks), "bad ranks")
    if mode in ("pair", "zero"):
        require(ranks == ([0, 2] if mode == "pair" else [0]) and not decision["forecasts"],
                "wrong fixed group or fallback")
    else:
        expected = {(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 2), (0, 1, 2, 3), (0, 3)}
        groups = [tuple(row["ranks"]) for row in decision["forecasts"]]
        require(len(groups) == len(expected) and set(groups) == expected and tuple(ranks) in expected,
                "incomplete two-Mac calibration")
    require(decision["completed"] == (9 if mode == "probe" else 0) and
            decision["cached"] is (mode == "probe"), "incorrect probe or cache write count")


def run_once(args, mode, config):
    job = secrets.token_hex(10)
    dual = mode not in GROUPS or mode == "pair"
    action = mode if dual else mode.split("-")[1]
    flags = ["--job", job, "--mode", action, "--seed", str(args.seed), "--steps", str(args.steps)]
    if mode in ("probe", "reuse"):
        flags.extend(["--cache-dir", str(args.history_dir / "calibration" / str(args.seed))])
    local = [args.worker_python, "-IB", str(SCRIPT), "--config", str(args.config), *flags]
    ssh = ["ssh", "-F", str(args.ssh_config), "-S", str(args.socket),
           "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no"]
    commands = []
    if dual or mode.startswith("local-"):
        commands.append((0, local))
    if dual or mode.startswith("remote-"):
        require(args.socket.is_socket(), "an active SSH control socket is required for the remote task")
        remote_flags = flags[:]
        if "--cache-dir" in remote_flags:
            # Only physical node zero maintains the cache.
            remote_flags[-1] = ".helper-" + job
        cmd = [args.remote_python, "-IB", "mac_forecast.py", "--config", "cluster.json", *remote_flags]
        command = ("set -eu; umask 077; cd " + shlex.quote(args.remote_dir)
                   + "; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; exec " + shlex.join(cmd))
        commands.append((1, [*ssh, "-n", args.host, command]))
    if dual:
        with _forward(ssh, args.host, config.master_port):
            records = _run(commands, config.master_port)
    else:
        records = _run(commands, None)
    revision = sha256(SCRIPT.read_bytes() + RECIPE.read_bytes()).hexdigest()
    for node, r in records:
        require((r["node"], r["mode"], r["job"], r["steps"], r["seed"], r["revision"]) ==
                (node, action, job, args.steps, args.seed, revision), "unexpected response")
        require(r["trainer"] == version("forest-p") and r["torch"] == records[0][1]["torch"],
                "different software")
    decision = records[0][1].get("selection")
    if dual:
        require(records[1][1]["selection"] == decision, "selection differs across hosts")
        check_selection(mode, decision)
        ranks = decision["selected"]
        roster = [ROSTER[i] for i in ranks]
    else:
        roster = [(records[0][0], action)]
    roots = [(i, r["result"]) for i, r in records if r["result"] is not None]
    require(len(roots) == 1 and roots[0][0] == roster[0][0], "wrong training root")
    value = roots[0][1]
    require(value["quality"]["quality_ok"] is True and value["quality"]["optimizer_steps"] == args.steps,
            "incorrect training result")
    require([(w["node"], w["device"]) for w in value["workers"]] == roster, "wrong devices")
    return dict(mode=mode, trainer=records[0][1]["trainer"], torch=records[0][1]["torch"],
                revision=revision, selection=decision, result=value)


def measure(args):
    config = load_cluster_config(args.config)
    require(config.master_addr == "127.0.0.1" and len(config.nodes) == 2, "expected two loopback endpoints")
    require(config.launch_kwargs()["node_rank"] == 0, "run from physical node zero")
    identity = [str(args.worker_python), args.host, args.remote_dir, args.remote_python,
                sha256(args.config.read_bytes()).hexdigest(), sha256(args.ssh_config.read_bytes()).hexdigest()]
    workload = sha256(SCRIPT.read_bytes() + RECIPE.read_bytes() + Path(__file__).read_bytes() +
                      json.dumps(identity).encode()).hexdigest()
    history = ExperimentHistory(args.history_dir / "history", f"{workload}-{args.steps}",
                                environment=args.environment)
    results = []
    plan_data = None
    def submit(task, resources, attempt):
        mode, = [name for name, group in GROUPS.items() if tuple(sorted(resources)) == group]
        results.append(run_once(args, mode, config))
        return {"quality_ok": True}

    if args.mode in GROUPS:
        report = history.run({"forecast": GROUPS[args.mode]}, submit)
    elif args.mode == "history":
        options = {"forecast": [RunEstimate(group) for group in GROUPS.values()]}
        plan = history.plan(options, diagnose=True)
        require(plan["selected"], "no eligible timing history")
        plan_data = dict(selected=plan["selected"], reason=plan["reason"],
                         predicted_s=plan["plans"][plan["selected"]]["makespan_seconds"],
                         observations=plan["history"]["observations"])
        report = history.execute(plan, submit)
    else:
        results.append(run_once(args, args.mode, config))
        report = None
    if report is not None:
        require(report["quality_ok"], "failed scheduled task: " + str(report["tasks"][0]["attempts"]))
    record, = results
    return dict(protocol="mac-route-v1", action=args.mode, seed=args.seed, steps=args.steps, plan=plan_data,
                **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--ssh-config", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--remote-dir", required=True)
    parser.add_argument("--remote-python", required=True)
    parser.add_argument("--worker-python", type=Path, default=Path(sys.executable),
                        help="Training interpreter. The controller can run in a base-only forest-p environment.")
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", args.host):
        parser.error("use a host alias from the private SSH configuration")
    if args.steps < 4 or args.remote_dir.startswith("-"):
        parser.error("use a directory and at least four steps")
    args.worker_python = args.worker_python.absolute()
    if args.mode == "reuse" and not (args.history_dir / "calibration" / str(args.seed)).is_dir():
        parser.error("missing calibration, run probe with this seed first")
    print(json.dumps(measure(args), allow_nan=False))


if __name__ == "__main__":
    main()

