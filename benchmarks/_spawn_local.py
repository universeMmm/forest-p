"""Single-node PyTorch worker launcher using spawn and a fresh FileStore."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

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
    with tempfile.TemporaryDirectory(prefix="forest-p-filestore-") as work:
        store = str(Path(work) / "rendezvous")
        mp.spawn(worker, args=(args.nproc, store, training_args), nprocs=args.nproc, join=True)


if __name__ == "__main__":
    main()
