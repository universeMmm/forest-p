"""Check actual SGD updates under ordinary, no-grad and inference callers.

Each caller runs a disposable probe, direct training and a fixed-device
inline cluster job. An intentional factory failure checks cleanup before
the first update. Use --check FILE to verify a report without PyTorch.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


DEVICES = ("cpu", "mps", "cuda:0")
CALLERS = {"ordinary": (True, False), "no_grad": (False, False), "inference_mode": (False, True)}
STEPS = 2


def check(report):
    device = report["device"]
    _require(report["protocol"] == "training-context-v1" and device in DEVICES
             and report["trainer_version"] and report["passed"] is True
             and report["steps_per_job"] == STEPS and report["jobs"] == 2 * len(CALLERS),
             "Wrong training protocol or incomplete jobs")
    # With x = target = 1, d(loss)/dw = 2(w - 1). Check actual progress
    # independently of the optimizer's reported step count.
    weight, losses = 0., []
    for _ in range(STEPS):
        losses.append((weight - 1.) ** 2)
        weight -= .25 * 2 * (weight - 1.)
    expected = dict(device=device, weight=weight, losses=losses, optimizer_steps=STEPS,
                    validation=(weight - 1.) ** 2)
    for item, (name, flags) in zip(report["cases"], CALLERS.items(), strict=True):
        _require(item["caller"] == name and item["grad_enabled"] is flags[0]
                 and item["inference_enabled"] is flags[1] and item["restored"] is True
                 and item["failure_restored"] is True, "Wrong caller state or failed restoration")
        _require(item["probe_losses"] == losses and item["direct"] == expected
                 and item["inline"] == dict(expected, source="manual", same_process=True),
                 f"Incorrect training result under {name}")
    return report


def _flags(torch):
    return torch.is_grad_enabled(), torch.is_inference_mode_enabled()


def _state(torch, device):
    # Compare the caller's generators in memory. Do not export RNG contents.
    state = (_flags(torch), torch.get_num_threads(), torch.get_default_dtype(),
             random.getstate(), torch.get_rng_state().tolist())
    if device == "mps":
        return (*state, torch.mps.get_rng_state().tolist())
    if device == "cuda:0":
        return (*state, torch.cuda.current_device(), torch.cuda.get_rng_state(device).tolist())
    return state


def _result(out):
    report = out.report
    device, = report["devices"]
    _require(report["steps"] == STEPS and report["samples_by_rank"] == [STEPS * 4]
             and out.model.training and out.model.weight.device.type == device.split(":")[0],
             "Unexpected step count, sample allocation, model mode or device")
    return dict(device=device, weight=out.model.weight.item(), losses=[row["loss"] for row in report["history"]],
                optimizer_steps=report["optimizer_steps"], validation=out.validation)


def run(device):
    import torch
    from forest_p.cluster import AutoDevices, launch
    from forest_p.training import TrainingJob

    def build():
        _require(torch.is_grad_enabled() and not torch.is_inference_mode_enabled(), "Factory inherited caller mode")
        layer = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(layer.weight)
        return layer

    def batch(index, start, stop, target):
        return torch.ones(stop - start, 1, device=target)

    def loss(model, x):
        _require(model.training and torch.is_grad_enabled() and not torch.is_inference_mode_enabled(),
                 "Update inherited caller mode")
        return (model(x) - 1.).square().mean()

    def validate(model):
        _require(not model.training and not torch.is_grad_enabled(), "Validation must use eval and no_grad")
        return (model.weight - 1.).square().item()

    class ExpectedFailure(Exception):
        pass

    def fail():
        build()
        random.random()
        torch.rand(1, device=device)
        raise ExpectedFailure

    # The fixed one-worker launch runs in this process. A shared result list
    # makes it impossible for a spawned worker to pass as an inline launch.
    job = TrainingJob(build, lambda m: torch.optim.SGD(m.parameters(), lr=.25), batch, loss,
                      steps=STEPS, batch_size=4, microbatch_size=2, validate=validate, seed=55721)
    policy = AutoDevices(None, STEPS, "training-context-v1", fixed_devices=(device,), inline_single=True)
    contexts = (nullcontext, torch.no_grad, torch.inference_mode)
    pid = os.getpid()
    cases = []
    with TemporaryDirectory() as tmp:
        store = torch.distributed.FileStore(str(Path(tmp) / "store"), -1)
        for name, context in zip(CALLERS, contexts, strict=True):
            with context():
                before = _state(torch, device)
                with job.probe(device=device) as step:
                    probes = []
                    for i in range(STEPS):
                        _require(_flags(torch) == before[0], "Grad mode leaked between probe steps")
                        probes.append(step(i)["loss"])
                restored = before == _state(torch, device)
                direct = _result(job.run(device=device))
                restored &= before == _state(torch, device)
                results = []

                def worker(ctx):
                    results.append(dict(_result(job.run(ctx)), same_process=os.getpid() == pid))

                chosen = launch(worker, prefix=name, store=store, host="local", device_selection=policy).selection
                inline, = results
                inline["source"] = chosen["source"]
                restored &= before == _state(torch, device)
                try:
                    replace(job, model_factory=fail).run(device=device)
                except ExpectedFailure:
                    failure_restored = before == _state(torch, device)
                else:
                    raise ValueError("Missing factory exception")
                cases.append(dict(caller=name, grad_enabled=before[0][0], inference_enabled=before[0][1],
                                  probe_losses=probes, direct=direct, inline=inline,
                                  restored=restored, failure_restored=failure_restored))
        del store
    return check(dict(protocol="training-context-v1", device=device, trainer_version=version("forest-p"),
                      steps_per_job=STEPS, jobs=2 * len(cases), cases=cases, passed=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.output or args.device:
            parser.error("--check only reads an existing report")
        print(json.dumps(check(_load(args.check)), allow_nan=False))
    else:
        if not args.device or not args.output or args.output.exists():
            parser.error("Choose a --device and a new --output file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = run(args.device)
        write_json_atomic(args.output, result, overwrite=False, trailing_newline=True, indent=2)
        print("Verified", result["jobs"], args.device, "training jobs and caller restoration")
