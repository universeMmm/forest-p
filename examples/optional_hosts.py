"""One mandatory host and one optional helper, using a shared raw FileStore.

Use a fresh file and prefix per job. Start node 0 alone, or start node 1 within
the admission window using the same arguments on a host sharing the file.

python examples/optional_hosts.py --node 0 --store .training/join-01 --prefix trial-01
python examples/optional_hosts.py --node 1 --store .training/join-01 --prefix trial-01
"""

import argparse
import json
from pathlib import Path

import torch

from forest_p.elastic import launch


def train(ctx):
    torch.set_num_threads(1)
    model = torch.nn.Linear(1, 1, bias=False, device=ctx.device)
    with torch.no_grad():
        model.weight.fill_(1. if ctx.rank == 0 else 0.)
    optimizer = torch.optim.SGD(model.parameters(), lr=.25) if ctx.rank == 0 else None
    trainer = ctx.trainer(model, optimizer)
    try:
        record = trainer.step(ctx.world_size, lambda first, last: model.weight.square().mean())
        if abs(model.weight.item() - .5) > 1e-6:
            raise RuntimeError("Unexpected training update")
        if ctx.rank == 0:
            print(json.dumps(dict(allocations=record["allocations"], weight=model.weight.item())))
    finally:
        trainer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=int, choices=(0, 1), required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--optional-wait", type=float, default=5.)
    args = parser.parse_args()
    args.store.parent.mkdir(parents=True, exist_ok=True)
    store = torch.distributed.FileStore(str(args.store.resolve()), -1)
    admission, membership = launch(train, store=store, prefix=args.prefix, node_rank=args.node,
                                   required=(0,), optional=(1,), host=f"node-{args.node}",
                                   optional_wait_seconds=args.optional_wait)
    print(json.dumps(dict(physical_node=args.node, compact_node=admission.node_rank,
                          nodes=admission.nodes, participants=membership.world_size if membership else 0)))


if __name__ == "__main__":
    main()
