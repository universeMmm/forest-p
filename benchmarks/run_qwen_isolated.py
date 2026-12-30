"""Interrupt only the two SSH masters opened by this test, branch locally, then reconnect."""
import argparse
from contextlib import ExitStack
from copy import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import _sources
from benchmarks.qwen_mac_worker import ROOT, connected, require, write
from benchmarks.qwen_ssh_session import JOURNAL, ObservationPending, _saved_state, execute, generations
from benchmarks.run_qwen_reconnect import SOURCES as PREVIOUS, cli, disconnect_both, refuse
from benchmarks.run_qwen_ssh import dedicated
from examples.qwen_recover import configure


SOURCES = (*PREVIOUS, "benchmarks/run_qwen_isolated.py", "examples/qwen_offline.py",
           "benchmarks/qwen_link_state.py", "benchmarks/report.py")


def order(seed):
    stages = ["fault", "isolated", "reconnect"]
    return ["reference", *stages] if seed % 2 else [*stages, "reference"]


def branch(args, checkpoint):
    out = args.output / "shrink" / "restart"
    out.parent.mkdir()
    rows = generations(checkpoint)
    journal = checkpoint / JOURNAL
    saved = journal.read_bytes()
    require(_saved_state(checkpoint)["status"] == "pending" and [g["step"] for g in rows] == [8, 16],
            "Wrong pending state")
    cmd = [sys.executable, "-IB", ROOT / "examples/qwen_offline.py",
           "--worker-python", args.worker_python, "--model-dir", args.model_dir, "--fixture", args.fixture,
           "--seed", str(args.seed), "--checkpoint-dir", checkpoint, "--output", out]
    # Detect any attempt to invoke the project's ssh command in this process
    # tree. No host, config, port, credentials or control path go to this CLI.
    with TemporaryDirectory() as tmp:
        trap = Path(tmp) / "ssh"
        trap.write_text('#!/bin/sh\n: > "$0.called"\nexit 1\n')
        trap.chmod(0o700)
        env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"])
        denied = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=30, env=env)
        require(denied.returncode == 2 and b"--accept-unknown-peer" in denied.stderr
                and not out.exists() and journal.read_bytes() == saved and generations(checkpoint) == rows,
                "Unexpected admission without consent")
        start = perf_counter()
        child = subprocess.run([*cmd, "--accept-unknown-peer"], capture_output=True,
                               stdin=subprocess.DEVNULL, timeout=240, env=env)
        elapsed = perf_counter() - start
        if child.returncode:
            (args.output / "offline-error.log").write_bytes(child.stderr)
            raise RuntimeError("Offline continuation failed. Inspect offline-error.log")
        require(not (Path(tmp) / "ssh.called").exists(), "Offline launch called SSH")
    done = json.loads(child.stdout)
    require(done["branch"]["peer_exit"] == "unknown" and done["resumed_from_step"] == 16
            and saved == journal.read_bytes() and _saved_state(checkpoint)["status"] == "pending"
            and generations(checkpoint) == rows, "Changed source or invalid independent continuation")
    for source in checkpoint.glob("forest-p-v1-*/*.pt"):
        target = out / "checkpoints" / source.relative_to(checkpoint)
        require(not target.samefile(source) and target.read_bytes() == source.read_bytes(), "Shared state file")
    write(args.output / "isolation.json", dict(offline_seconds=elapsed, before_reconnect=True,
          source_unchanged=True, pending_after=True, denied_without_consent=True, no_ssh=True))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    args.resume = args.single = args.takeover_on_disconnect = False
    args.socket = args.output / "unused"
    configure(args)
    write(args.output / "manifest.json", dict(seed=args.seed, sources=_sources(SOURCES), order=order(args.seed)))
    root = args.output / "same"
    checkpoint = root / "checkpoints"
    with ExitStack() as stack:
        print(args.seed, "opening private connection", flush=True)
        ready, watcher = stack.enter_context(dedicated(args))
        for phase in order(args.seed):
            print(args.seed, phase, flush=True)
            if phase == "reference":
                control = copy(ready)
                control.checkpoint_dir = args.output / "reference" / "checkpoints"
                control.output = args.output / "reference" / "job"
                require(execute(control)["phase"] == "pair", "Missing full control")
            elif phase == "fault":
                with dedicated(ready) as (attempt, master):
                    attempt.takeover_on_disconnect = True
                    attempt.checkpoint_dir, attempt.output = checkpoint, root / "fault"
                    try:
                        execute(attempt, interrupt=disconnect_both(master, watcher))
                    except ObservationPending:
                        require(not connected(attempt) and not connected(ready)
                                and not (attempt.output / "completed.json").exists()
                                and not (attempt.output / "single").exists(), "Unexpected takeover")
                    else:
                        raise ValueError("Expected an unconfirmed exit")
            elif phase == "isolated":
                branch(args, checkpoint)
                refuse(ready, root, checkpoint)
            else:
                ready, watcher = stack.enter_context(dedicated(args))
                result = cli(ready, root / "restart", checkpoint, single=False, observer=True)
                result.check_returncode()
                receipt = json.loads(result.stdout)
                require(not receipt["automatic"] and receipt["resumed_from_step"] == 16
                        and receipt["phase"] == "pair" and _saved_state(checkpoint)["status"] == "verified",
                        "Wrong recovery after reconnection")
                print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-dir", "fixture", "worker-python", "ssh-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--seed", type=int, default=95901)
    parser.add_argument("--port", type=int, default=29603)
    os.umask(0o077)
    run(parser.parse_args())
