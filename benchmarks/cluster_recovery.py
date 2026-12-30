"""One host of a fixed, synthetic forecast run. See CLUSTER_RECOVERY.md."""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import platform
import runpy
import socket
from tempfile import TemporaryDirectory

from forest_p.cluster import AutoDevices, launch
from forest_p.training import Checkpoints

PHASES = ("reference", "fault", "same", "strict", "shrink", "repeat")
DEVICES = ("mps", "mps", "cpu")
WORKLOAD = "forecast-encoder-4417-sgd-momentum-v1"
STEPS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weights(model):
    h = sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        # Own just the logical tensor, even when the source is a view. No NumPy required.
        h.update(bytes(value.detach().cpu().contiguous().clone().untyped_storage()))
    return h.hexdigest()


def train(ctx, args, receipt):
    import torch

    torch.set_num_threads(1)
    rank = ctx.rank
    device = str(ctx.device).split(":")[0]
    require(rank == ctx.node_rank == args.node and ctx.world_size == args.size
            and device == DEVICES[rank], "unexpected worker")
    recipe = runpy.run_path(str(args.recipe))
    job = replace(recipe["make_job"](), dynamic=False, steps=STEPS)
    spec = Checkpoints(args.state, WORKLOAD, interval=2, resume=args.phase not in ("reference", "fault"),
                       allow_shrink=args.phase == "shrink")
    seen = [[] for _ in range(STEPS)]

    def batch(step, start, stop, target):
        if args.phase == "fault" and rank == 2 and step == 2:
            require(multiprocessing.parent_process() is not None, "only a spawned helper can exit")
            receipt.write_text(json.dumps(dict(before_step=step + 1, indices=seen)))
            os._exit(79)
        seen[step].extend(range(start, stop))
        return job.batch(step, start, stop, target)

    try:
        result = replace(job, batch=batch, checkpoints=spec).run(ctx)
    except (ValueError, RuntimeError) as exc:
        if args.phase != "strict" or "Checkpoint topology" not in str(exc) or any(seen):
            raise
        receipt.write_text(json.dumps(dict(rejected=True, indices=seen)))
        return

    require(args.phase not in ("strict", "fault"), "unexpected completion")
    report = result.report
    check = recipe["compare"](result, job) if rank == 0 else None
    row = dict(indices=seen, allocations=[h["allocations"] for h in report["history"]],
               losses=[h["loss"] for h in report["history"]], samples=report["samples_by_rank"],
               retired=report.get("retired_samples_by_rank", []), cursor=report["resumed_from_step"],
               updates=report["optimizer_steps"], digest=weights(result.model),
               validation=result.validation, check=check, device=device, torch=str(torch.__version__),
               python=platform.python_version(), package=version("forest-p"))
    receipt.write_text(json.dumps(row, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("node", type=int)
    p.add_argument("prefix")
    p.add_argument("port", type=int)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    args = p.parse_args()
    args.size = 3 if args.phase in ("reference", "fault", "same") else 2
    require(0 <= args.node < args.size and args.prefix.isalnum(), "invalid launch arguments")
    policy = AutoDevices(None, STEPS, WORKLOAD, root_node=0, fixed_devices=DEVICES[:args.size])
    os.umask(0o077)
    with TemporaryDirectory() as td:
        receipt = Path(td) / "receipt.json"
        try:
            pool = launch(train, node_rank=args.node, num_nodes=args.size, prefix=args.prefix,
                          args=(args, receipt), device_selection=policy, timeout_seconds=65,
                          master_addr="127.0.0.1", master_port=args.port)
        except RuntimeError as exc:
            if args.phase != "fault" or "device worker on node 2 exited unexpectedly" not in str(exc):
                raise
            row = json.loads(receipt.read_bytes()) if args.node == 2 else {}
            row["failed_node"] = 2
        else:
            require(pool.world_size == args.size and pool.selection["source"] == "manual",
                    "wrong device group")
            row = json.loads(receipt.read_bytes())
        print(json.dumps(dict(node=args.node, phase=args.phase, prefix=args.prefix,
                              host=socket.gethostname(), row=row), allow_nan=False))


if __name__ == "__main__":
    main()
