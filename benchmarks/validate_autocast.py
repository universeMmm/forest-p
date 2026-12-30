"""Detect stale CPU BF16 weights across real SGD updates.

Run with --device cpu --output FILE. Use --check FILE for an offline
standard-library replay, including on machines without PyTorch.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


MODES = ("direct", "inline", "spawn")
STEPS = 3


def check(report):
    """Replay exact updates with scalar arithmetic. All values are representable in BF16."""
    _require(report["protocol"] == "autocast-updates-v1" and report["device"] == "cpu"
             and report["dtype"] == "torch.bfloat16" and report["trainer_version"]
             and report["steps_per_job"] == STEPS and report["jobs"] == len(MODES)
             and report["passed"] is True, "Invalid CPU autocast report")
    weight, losses = 0., []
    for _ in range(STEPS):
        losses.append((weight - 1.) ** 2)
        weight -= .25 * (2. * (weight - 1.))
    for case, mode in zip(report["cases"], MODES, strict=True):
        in_parent = mode != "spawn"
        _require(case["mode"] == mode and case["same_process"] is in_parent
                 and case["worker_autocast"] is in_parent and case["restored"] is True,
                 f"Invalid execution context for {mode}")
        _require(case["optimizer_steps"] == STEPS and case["weight"] == weight
                 and all(type(x) is float for x in case["losses"]) and case["losses"] == losses
                 and case["validation"] == (weight - 1.) ** 2, f"Wrong BF16 update or stale validation for {mode}")
    return report


def _flags(torch):
    return (torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"), torch.is_autocast_cache_enabled())


def _predict(model, x):
    import torch
    # A newly spawned worker does not inherit the launcher's autocast
    # context. Request the same forward precision explicitly in every path.
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        predicted = model(x)
    _require(predicted.dtype == torch.bfloat16, "Expected a BF16 forward")
    return predicted.float()


def _train(ctx, parent):
    import torch
    from forest_p.training import TrainingJob

    def model():
        layer = torch.nn.Linear(1, 1, bias=False, dtype=torch.float32)
        torch.nn.init.zeros_(layer.weight)
        return layer

    def batch(index, first, last, device):
        return torch.ones(last - first, 1, device=device, dtype=torch.float32)

    def loss(layer, x):
        return (_predict(layer, x) - 1.).square().mean()

    def validate(layer):
        _require(not layer.training and not torch.is_grad_enabled(), "Unexpected validation mode")
        return loss(layer, batch(-1, 0, 1, "cpu")).item()

    job = TrainingJob(model, lambda layer: torch.optim.SGD(layer.parameters(), lr=.25), batch, loss,
                      steps=STEPS, batch_size=4, microbatch_size=2, validate=validate, seed=55731)
    before = _flags(torch)
    result = job.run(device="cpu") if ctx is None else job.run(ctx)
    _require(result.report["devices"] == ["cpu"] and result.report["samples_by_rank"] == [STEPS * 4]
             and _flags(torch) == before, "Incorrect allocation or worker state")
    return dict(same_process=os.getpid() == parent, worker_autocast=before[2],
                losses=[row["loss"] for row in result.report["history"]],
                weight=result.model.weight.item(), validation=result.validation,
                optimizer_steps=result.report["optimizer_steps"])


def _worker(ctx, path, parent):
    write_json_atomic(path, _train(ctx, parent), overwrite=False)


def run():
    import torch
    from forest_p.cluster import AutoDevices, launch

    parent = os.getpid()
    cases = []
    with TemporaryDirectory() as tmp:
        store = torch.distributed.FileStore(str(Path(tmp) / "store"), -1)
        for mode in MODES:
            original = _flags(torch)
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                before = _flags(torch)
                if mode == "direct":
                    row = _train(None, parent)
                else:
                    policy = AutoDevices(None, STEPS, "cpu-bf16-v1", fixed_devices=("cpu",),
                                         inline_single=mode == "inline")
                    path = Path(tmp) / (mode + ".json")
                    member = launch(_worker, prefix=mode, store=store, host="local",
                                    args=(path, parent), device_selection=policy)
                    _require(member.selection["source"] == "manual", "Expected a fixed CPU")
                    row = _load(path)
                restored = _flags(torch) == before
            cases.append(dict(mode=mode, restored=restored and _flags(torch) == original, **row))
        del store
    return check(dict(protocol="autocast-updates-v1", trainer_version=version("forest-p"),
                      device="cpu", dtype="torch.bfloat16", steps_per_job=STEPS,
                      jobs=len(cases), cases=cases, passed=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu",))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.device is not None:
            parser.error("--check only reads a saved report")
        print(json.dumps(check(_load(args.check)), allow_nan=False))
    else:
        if args.device is None or args.output.exists():
            parser.error("Choose --device cpu and a new --output file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = run()
        write_json_atomic(args.output, report, overwrite=False, indent=2, trailing_newline=True)
        print("Verified CPU BF16 updates for", ", ".join(MODES))


if __name__ == "__main__":
    main()
