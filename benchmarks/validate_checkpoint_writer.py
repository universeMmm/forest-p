"""Exercise competing TrainingJob writers, abrupt exit and exact local recovery.

Run from the extracted source tree with forest-p and PyTorch installed:
    python -IB benchmarks/validate_checkpoint_writer.py --device cpu --output cpu.json
"""
import argparse
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
import signal
import sys
from tempfile import TemporaryDirectory
from time import sleep

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic


def require(condition, message):
    if not condition:
        raise ValueError(message)


def train(folder, device, *, resume=False, ready=None):
    import torch
    from forest_p.training import Checkpoints, TrainingJob

    torch.set_num_threads(1)
    seen = []

    def batch(step, start, stop, target):
        if ready is not None and step == 4:
            # The first three updates are durable. Update four exists only in memory.
            ready.send(seen)
            sleep(120)
            raise TimeoutError("The parent did not stop the test worker")
        seen.append(step)
        data = torch.randn(4, 3, generator=torch.Generator().manual_seed(100 + step))
        return data[start:stop].to(target)

    def loss(model, inputs):
        # Exercise Python, CPU and the chosen device RNG, independently of the data.
        scale = 1 + random.random() + torch.rand(()).item()
        return (model(inputs) * scale - inputs[:, :1]).square().mean()

    job = TrainingJob(
        lambda: torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.25), torch.nn.Linear(8, 1)),
        lambda model: torch.optim.AdamW(model.parameters(), lr=.01, foreach=False, fused=False),
        batch, loss, steps=6, batch_size=4, seed=5213,
        scheduler_factory=lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=.5),
        validate=lambda model: model(torch.ones(4, 3, device=device)).square().mean().item(),
        checkpoints=Checkpoints(folder, "writer-adamw-dropout-v1", interval=3, resume=resume),
    )
    result = job.run(device=device)
    start = 3 if resume else 0
    require(seen == list(range(start, 6)) and result.report["resumed_from_step"] == start
            and result.report["optimizer_steps"] == result.scheduler.last_epoch == 6,
            "Unexpected batch cursor or update count")
    return result


def generations(folder):
    files = {}
    for path in sorted(folder.glob("forest-p-v1-*/*.pt")):
        digest = sha256(path.read_bytes()).hexdigest()
        require(path.stem.endswith("-" + digest), "Corrupt checkpoint")
        files[path] = digest
    return files


def contend(folder, device):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    owner = context.Process(target=train, args=(folder, device), kwargs={"ready": sender})
    owner.start()
    sender.close()
    try:
        require(receiver.poll(90) and receiver.recv() == [0, 1, 2, 3], "Writer failed to reach the barrier")
        before = generations(folder)
        require(len(before) == 1 and next(iter(before)).name.startswith(f"{3:020d}-"),
                "Expected only the step-three checkpoint")
        try:
            train(folder, device, resume=True)
        except RuntimeError as exc:
            if "Checkpoint writer already active" not in str(exc):
                raise
        else:
            raise ValueError("A second writer was admitted")
        require(owner.is_alive() and generations(folder) == before, "Contention changed the active job")
    finally:
        receiver.close()
        if owner.is_alive():
            owner.kill()
        owner.join(timeout=15)
    expected = signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL
    require(owner.exitcode == -expected and generations(folder) == before, "Unexpected writer exit")
    return before


def validate(root, device):
    import torch

    def identical(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
        return a == b

    interrupted = root / "interrupted"
    before = contend(interrupted, device)
    resumed = train(interrupted, device, resume=True)
    reference = train(root / "reference", device)
    after = generations(interrupted)
    require(before.items() <= after.items() and len(after) == 2, "Unexpected checkpoint replacement")
    def load(folder, step):
        path, = folder.glob(f"forest-p-v1-*/{step:020d}-*.pt")
        return torch.load(path, weights_only=True, map_location="cpu")

    exact = ["model", "optimizer", "scheduler", "rng"]
    streams = {"python", "cpu"} | ({"accelerator"} if device == "mps" else set())
    for step in (3, 6):
        a, b = load(interrupted, step), load(root / "reference", step)
        require(a["cursor"] == b["cursor"] == step == a["scheduler"]["last_epoch"]
                and a["optimizer"]["state"] and streams <= a["rng"][0].keys(), "Incomplete training state")
        for key in exact:
            require(identical(a[key], b[key]), f"Different {key} at step {step}")
    losses = [r["loss"] for r in resumed.report["history"]]
    require(len(losses) == 6 and losses == [r["loss"] for r in reference.report["history"]]
            and resumed.validation == reference.validation, "Recovery changed the losses")
    return dict(kind="checkpoint-writer-v1", device=device, torch=str(torch.__version__).partition("+")[0],
                writer_rejected=True, owner_killed=True, checkpoint_preserved=True, resumed_from_step=3,
                executed_steps=3, optimizer_steps=6, scheduler_steps=6, exact=exact, compared_steps=[3, 6],
                rng_streams=sorted(a["rng"][0]), losses=losses, validation_loss=resumed.validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output path")
    with TemporaryDirectory() as folder:
        report = validate(Path(folder), args.device)
    write_json_atomic(args.output, report, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
