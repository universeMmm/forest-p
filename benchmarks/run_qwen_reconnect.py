"""Compare two explicit restarts after loss of both dedicated SSH connections."""
import argparse
from contextlib import ExitStack
from copy import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import _sources
from benchmarks.qwen_mac_worker import ROOT, connected, require, write
from benchmarks.qwen_ssh_session import JOURNAL, ObservationPending, _saved_state, execute, generations
from benchmarks.run_qwen_ssh import SOURCES as PREVIOUS, dedicated
from examples.qwen_recover import configure


SOURCES = (*PREVIOUS, "benchmarks/run_qwen_reconnect.py")


def order(seed):
    names = ["reference", "same", "shrink"]
    return names[seed % 3:] + names[:seed % 3]


def disconnect_both(training, observer):
    def interrupt(checkpoint, start):
        if not any(checkpoint.glob("forest-p-v1-*/00000000000000000016-*.pt")):
            return
        require(training.poll() is observer.poll() is None, "An SSH connection exited before the test")
        seconds = perf_counter() - start
        # Only Popen handles created by dedicated() in the current test.
        training.terminate()
        observer.terminate()
        return dict(committed=16, seconds=seconds, master_exit=training.wait(timeout=12),
                    observer_exit=observer.wait(timeout=12))
    return interrupt


def cli(args, output, checkpoint, *, single, observer):
    command = [sys.executable, "-IB", ROOT / "examples/qwen_ssh.py",
               "--model-dir", args.model_dir, "--fixture", args.fixture, "--worker-python", args.worker_python,
               "--seed", str(args.seed), "--port", str(args.port), "--host", args.host,
               "--ssh-config", args.ssh_config, "--socket", args.socket, "--output", output,
               "--checkpoint-dir", checkpoint, "--resume"]
    if observer:
        command += ["--observer-socket", args.socket]
    if single:
        command.append("--single")
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=240)


def refuse(args, root, checkpoint):
    rows = generations(checkpoint)
    journal = checkpoint / JOURNAL
    raw = journal.read_bytes()
    require(_saved_state(checkpoint)["status"] == "pending"
            and [row["step"] for row in rows] == [8, 16] and all(g["intact"] for g in rows),
            "Missing valid pending record")
    codes = {}
    for name, single, observer in [("pair", False, False), ("single", True, False), ("missing", True, True)]:
        folder = root / ("denied-" + name)
        result = cli(args, folder, checkpoint, single=single, observer=observer)
        require(result.returncode == 3 and not folder.exists() and not result.stdout
                and json.loads(result.stderr)["status"] == "observation_pending"
                and generations(checkpoint) == rows and journal.read_bytes() == raw,
                f"Unconfirmed {name} restart was not rejected cleanly")
        codes[name] = result.returncode
    write(root / "refusal.json", dict(**codes, unchanged=True))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    args.resume = args.single = args.takeover_on_disconnect = False
    args.socket = args.output / "unused"
    configure(args)
    write(args.output / "manifest.json", dict(seed=args.seed, sources=_sources(SOURCES), order=order(args.seed)))
    with ExitStack() as stack:
        print(args.seed, "opening private connection", flush=True)
        ready, watcher = stack.enter_context(dedicated(args))
        for phase in order(args.seed):
            print(args.seed, phase, flush=True)
            root = args.output / phase
            checkpoint = root / "checkpoints"
            if phase == "reference":
                control = copy(ready)
                control.checkpoint_dir, control.output = checkpoint, root / "job"
                require(execute(control)["phase"] == "pair", "Missing full control")
                continue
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
                refuse(ready, root, checkpoint)
            print(args.seed, phase, "three retries refused, reconnecting", flush=True)
            ready, watcher = stack.enter_context(dedicated(args))
            result = cli(ready, root / "restart", checkpoint, single=phase == "shrink", observer=True)
            result.check_returncode()
            receipt = json.loads(result.stdout)
            require(not receipt["automatic"] and receipt["resumed_from_step"] == 16
                    and receipt["phase"] == ("single" if phase == "shrink" else "pair")
                    and _saved_state(checkpoint)["status"] == "verified", "Wrong recovery")
            print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "fixture", "worker-python", "ssh-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--seed", type=int, default=95802)
    parser.add_argument("--port", type=int, default=29602)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)
