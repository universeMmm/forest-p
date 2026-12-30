"""Real two-Mac comparison. Only interrupt the master created by this benchmark."""
import argparse
from contextlib import contextmanager
from copy import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import _sources
from benchmarks.qwen_mac_worker import connected, require, write
from benchmarks.qwen_ssh_session import execute
from examples.qwen_recover import configure, settings


SOURCES = ("benchmarks/qwen_ssh_session.py", "benchmarks/run_qwen_ssh.py", "examples/qwen_ssh.py",
           "examples/qwen_recover.py", "benchmarks/qwen_mac_worker.py", "benchmarks/qwen_delivery.py",
           "benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py")


@contextmanager
def dedicated(args):
    # macOS limits Unix-domain socket paths, including OpenSSH's temporary suffix.
    with TemporaryDirectory(prefix="forest-ssh-", dir="/tmp") as folder:
        trial = copy(args)
        trial.observer_socket = args.socket
        trial.socket = Path(folder) / "control"
        configure(trial)
        command = ["ssh", "-F", str(args.ssh_config), "-S", str(trial.socket),
                   "-M", "-N", "-o", "ControlPersist=no", "-o", "ForkAfterAuthentication=no",
                   "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", args.host]
        # The child stays in the foreground and may prompt on the user's tty.
        with subprocess.Popen(command) as master:
            try:
                deadline = perf_counter() + 120
                while not connected(trial):
                    require(master.poll() is None and perf_counter() < deadline,
                            "Could not establish a dedicated SSH connection")
                    sleep(.15)
                yield trial, master
            finally:
                if master.poll() is None:
                    master.terminate()
                    master.wait(timeout=12)


def interrupt_after_commit(master):
    def interrupt(checkpoint, start):
        if not any(checkpoint.glob("forest-p-v1-*/00000000000000000016-*.pt")):
            return
        require(master.poll() is None, "Test connection exited prematurely")
        seconds = perf_counter() - start
        master.terminate()
        code = master.wait(timeout=12)
        return dict(committed=16, seconds=seconds, master_exit=code)
    return interrupt


def run(args):
    require(connected(args), "Start the observer SSH master first")
    args.output.mkdir(parents=True, exist_ok=False)
    args.resume = args.single = False
    args.observer_socket = None
    plan = ["fault", "reference"] if args.seed % 2 else ["reference", "fault"]
    write(args.output / "manifest.json", dict(seed=args.seed, sources=_sources(SOURCES), order=plan))
    for name in plan:
        print(args.seed, name, flush=True)
        if name == "reference":
            job = copy(args)
            job.output = args.output / name
            job.checkpoint_dir = args.output / "reference-checkpoints"
            job.takeover_on_disconnect = False
            receipt = execute(job)
            require(receipt["phase"] == "pair" and not receipt["automatic"], "Missing control")
        else:
            with dedicated(args) as (job, master):
                job.output = args.output / name
                job.checkpoint_dir = args.output / "loss-checkpoints"
                job.takeover_on_disconnect = True
                receipt = execute(job, interrupt=interrupt_after_commit(master))
                require(receipt["automatic"] and receipt["resumed_from_step"] == 16,
                        "Interrupted task did not take over from step 16")
        require(connected(args), "Lost the independent observer")
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    args = parser.parse_args()
    configure(args)
    run(args)
