"""Resume a static two-worker job on its original controller.

Use a fresh directory. Both logical nodes run locally with a shared FileStore.
The optional failure affects only the helper spawned by this example.

    python resume_root.py --checkpoint-dir state --device cpu --interrupt
    forest-p resume-root resume_root.py --checkpoint-dir state --workload demo-root-v1 \
        --device cpu --checkpoint-interval 2 --require-check --output result.json
    forest-p report result.json

Without --interrupt, stop cleanly after two batches. Repeat the second command
with a new receipt path to verify a completed run without applying more updates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from forest_p.cluster import AutoDevices, launch
from forest_p.training import Checkpoints, TrainingJob


VALID = (8, 5, 0, 7, 6)


def checkpoint_workload(job):
    return "demo-root-v1"


def model():
    net = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(net.weight, .25)
    return net


def optimizer(net):
    return torch.optim.SGD(net.parameters(), lr=.125, momentum=.5, foreach=False)


def schedule(opt):
    return torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=.5)


def batch(step, start, stop, device):
    rows = torch.arange(start, stop, dtype=torch.float32)
    x = (rows[:, None] + 1 + step % 3) / 8
    return x.to(device), (rows < VALID[step % len(VALID)]).to(device)


def loss(net, data):
    x, keep = data
    errors = (net(x) - 2 * x).square().flatten()
    return (errors * keep).sum(), keep.sum()


def validate(net):
    points = torch.tensor([[.25], [.75], [1.25]], device=net.weight.device)
    return (net(points) - 2 * points).square().mean().item()


def make_job():
    return TrainingJob(model, optimizer, batch, loss, steps=5, batch_size=8, seed=5317,
                       scheduler_factory=schedule, validate=validate, microbatch_size=2,
                       dynamic=False, normalization="tokens")


def compare(result, job):
    """Independently replay every full batch in PyTorch, including a masked step."""
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]):
        reference = model()
        opt = optimizer(reference)
        scheduler = schedule(opt)
        history = result.report["history"]
        if len(history) != job.steps:
            raise ValueError("Missing history")
        gaps = []
        for i, row in enumerate(history):
            total, count = loss(reference, batch(i, 0, job.batch_size, "cpu"))
            if row["valid_tokens"] != count.item():
                raise ValueError("Wrong number of targets")
            if not count.item():
                if row["loss"] is not None:
                    raise ValueError("Expected a masked step")
                continue
            opt.zero_grad(set_to_none=True)
            objective = total / count
            gaps.append(abs(row["loss"] - objective.item()))
            objective.backward()
            opt.step()
            scheduler.step()
        source, recovered = reference.weight, result.model.weight
        momentum = opt.state[source]["momentum_buffer"]
        restored = result.optimizer.state[recovered]["momentum_buffer"].detach().cpu()
        metrics = dict(parameter_gap=(source.detach() - recovered.detach().cpu()).abs().max().item(),
                       momentum_gap=(momentum - restored).abs().max().item(),
                       validation_gap=abs(validate(reference) - result.validation),
                       step_loss_gap=max(gaps))
        if (not all(0 <= v <= 2e-5 for v in metrics.values())
                or result.scheduler.state_dict() != scheduler.state_dict()
                or result.optimizer.param_groups[0]["lr"] != opt.param_groups[0]["lr"]
                or result.report["optimizer_steps"] != scheduler.last_epoch):
            raise ValueError("Reference comparison failed")
        return dict(quality_ok=True, scheduler_epoch=scheduler.last_epoch, **metrics)


def _worker(ctx, folder, interrupt):
    torch.set_num_threads(1)
    job = make_job()
    spec = Checkpoints(folder, checkpoint_workload(job), interval=2)

    def data(step, first, last, device):
        if interrupt and ctx.rank == 1 and step == 2:
            if multiprocessing.parent_process() is None:
                raise RuntimeError("Only the spawned helper may stop abruptly")
            (folder / "helper-exited").touch(exist_ok=False)
            os._exit(79)
        return job.batch(step, first, last, device)

    replace(job, batch=data, steps=job.steps if interrupt else 2, checkpoints=spec).run(ctx)


def start(folder, device, interrupt):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        store = torch.distributed.FileStore(str(Path(tmp) / "store"), -1)
        policy = AutoDevices(None, steps=5 if interrupt else 2, workload=checkpoint_workload(make_job()),
                             fixed_devices=(device, "cpu"), root_node=0)

        def node(rank):
            try:
                launch(_worker, store=store, prefix="demo", num_nodes=2, node_rank=rank,
                       host="demo-helper" if rank else None, device_selection=policy,
                       timeout_seconds=45, args=(folder, interrupt))
            except RuntimeError as error:
                if not interrupt or "device worker on node 1 exited unexpectedly" not in str(error):
                    raise
            else:
                if interrupt:
                    raise RuntimeError("Expected the helper to stop")

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(node, (0, 1)))
        del store
    snapshots = list(folder.glob("forest-p-v1-*/*.pt"))
    if (len(snapshots) != 1 or not snapshots[0].name.startswith(f"{2:020d}-")
            or (folder / "helper-exited").exists() != interrupt):
        raise RuntimeError("Expected one committed two-worker checkpoint at step 2")
    return dict(committed_step=2, initial_ranks=2, device=device, helper_interrupted=interrupt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda:N for the original controller")
    parser.add_argument("--interrupt", action="store_true", help="stop the helper after the second committed batch")
    args = parser.parse_args()
    print(json.dumps(start(args.checkpoint_dir.resolve(), args.device, args.interrupt)))
