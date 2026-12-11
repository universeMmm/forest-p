"""Single-node PyTorch worker launcher using spawn and a fresh FileStore."""

import argparse
import os
from pathlib import Path
import signal
import sys
import tempfile
from threading import current_thread, main_thread
import time

import torch.multiprocessing as mp


def worker(rank, world_size, store, args):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size),
                      LOCAL_WORLD_SIZE=str(world_size))
    from benchmarks.distributed_train import main as train

    train([*args, "--rendezvous-file", store])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nproc", type=int, required=True)
    args, training_args = parser.parse_known_args()
    if args.nproc < 1:
        parser.error("--nproc must be positive")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    previous_sigterm = None
    terminating = False

    def request_termination(_signum, _frame):
        nonlocal terminating
        terminating = True

    if (os.name == "posix" and current_thread() is main_thread()
            and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
        # Defer termination until spawn has returned the worker handles.
        previous_sigterm = signal.signal(signal.SIGTERM, request_termination)
    try:
        with tempfile.TemporaryDirectory(prefix="forest-p-filestore-") as work:
            store = str(Path(work) / "rendezvous")
            context = mp.spawn(worker, args=(args.nproc, store, training_args), nprocs=args.nproc, join=False)
            joined = False
            try:
                poll = .25 if previous_sigterm is not None else None
                while not terminating and not joined:
                    joined = context.join(timeout=poll)
            finally:
                if not joined:
                    # Stop the workers before removing their shared Store.
                    for process in context.processes:
                        if process.is_alive():
                            process.terminate()
                    deadline = time.monotonic() + 3
                    for process in context.processes:
                        process.join(timeout=max(0., deadline - time.monotonic()))
                    for process in context.processes:
                        if process.is_alive():
                            process.kill()
                    for process in context.processes:
                        process.join()
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
            if terminating:
                os.kill(os.getpid(), signal.SIGTERM)


if __name__ == "__main__":
    main()
