"""Measure Gloo gradient reductions and verify a DDP update across two CPU workers."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import platform
import statistics
import time

import torch
import torch.distributed as dist

from forest_p.distributed import distributed_session


def reduce_gradients(session, total_bytes, count, iterations, seed):
    """Compare the same gradient storage as individual tensors and as one bucket."""
    storage = torch.empty(total_bytes // 4)
    gradients = storage.chunk(count)
    if len(gradients) != count:
        raise ValueError("The bucket size must accommodate every gradient")
    pairs = []
    for index in range(8):
        # Alternate the order on both ranks. The warm-up is outside the timed window.
        order = ("separate", "bucket") if (index + seed) % 2 == 0 else ("bucket", "separate")
        sample = {}
        for name in order:
            def update():
                storage.fill_(session.rank + 1)
                if name == "bucket":
                    dist.all_reduce(storage)
                else:
                    for grad in gradients:
                        dist.all_reduce(grad)
            update()
            dist.barrier()
            start = time.perf_counter()
            for _ in range(iterations):
                update()
            elapsed = torch.tensor((time.perf_counter() - start) * 1000 / iterations, dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if not torch.all(storage == session.world_size * (session.world_size + 1) // 2):
                raise RuntimeError("Reduced gradients differ across workers")
            sample[name] = elapsed.item()
        pairs.append(sample)
    return dict(bytes=total_bytes, tensors=count, updates_per_sample=iterations, pairs_ms=pairs,
                median_ms={k: statistics.median(r[k] for r in pairs) for k in pairs[0]})


def check_training(session):
    """Compare real multi-host optimizer updates with the same global batch on one rank."""
    torch.manual_seed(716)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 8))
    reference = type(model)(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 8))
    ddp = session.wrap(model)
    reference.load_state_dict(model.state_dict())
    local_optimizer = torch.optim.SGD(ddp.parameters(), lr=0.02)
    global_optimizer = torch.optim.SGD(reference.parameters(), lr=0.02)
    rng = torch.Generator().manual_seed(931)
    max_difference = 0.
    for _ in range(8):
        x = torch.randn(16 * session.world_size, 32, generator=rng)
        y = torch.randint(8, (len(x),), generator=rng)
        dist.broadcast(x, src=0)
        dist.broadcast(y, src=0)
        for net, optimizer, inputs, targets in (
            (ddp, local_optimizer, x.chunk(session.world_size)[session.rank], y.chunk(session.world_size)[session.rank]),
            (reference, global_optimizer, x, y),
        ):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(net(inputs), targets).backward()
            optimizer.step()
        for local, target in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(local, target, atol=2e-6, rtol=2e-5)
            max_difference = max(max_difference, (local.detach() - target.detach()).abs().max().item())
    return dict(updates=8, local_batch=16, global_batch=16 * session.world_size, max_parameter_difference=max_difference)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="directory for per-rank JSON records")
    cli.add_argument("--iterations", type=int, default=3)
    cli.add_argument("--timeout", type=int, default=45)
    args = cli.parse_args()
    if args.iterations < 1 or args.timeout < 1 or int(os.environ["WORLD_SIZE"]) < 2:
        cli.error("use at least two workers and positive iteration/timeout counts")
    torch.set_num_threads(1)
    # The legacy TCPStore is available in Windows and Unix builds of PyTorch.
    # This selects the rendezvous transport. Tensor reductions still use Gloo.
    dist.init_process_group("gloo", init_method="env://?use_libuv=0", timeout=timedelta(seconds=args.timeout))
    try:
        with distributed_session("cpu") as session:
            training = check_training(session)
            results = [reduce_gradients(session, size, count, args.iterations, seed)
                       for seed, (size, count) in enumerate(((16_384, 16), (262_144, 32), (1_048_576, 32)))]
            out = dict(rank=session.rank, world_size=session.world_size, backend=session.backend,
                       platform=platform.system(), torch=str(torch.__version__), training=training, reductions=results)
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"rank-{session.rank}.json").write_text(
                json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
