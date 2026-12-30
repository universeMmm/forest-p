"""Isolated subprocess for compare_local_entry. Copy beside the standalone examples."""
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import forest_p
from forest_p.cluster import AutoDevices, launch, preview_devices
from forest_p.training import Checkpoints

from local_entry import run_part


def legacy_part(job, workload, *, device=None, checkpoint_dir=None, resume=False, **options):
    if checkpoint_dir is not None:
        job = replace(job, checkpoints=Checkpoints(checkpoint_dir, workload, resume=resume))
    fixed = None if device is None else (device,)
    policy = AutoDevices(job.probe, steps=job.steps, workload=workload, fixed_devices=fixed,
                         inline_single=True, local_single_trials=True, explain_selection=True, **options)
    preview = preview_devices(policy, store_kind="file", host="localhost")
    output = []

    def train(ctx):
        output.append(job.run(ctx))

    with TemporaryDirectory() as folder:
        store = torch.distributed.FileStore(str(Path(folder) / "store"), -1)
        membership = launch(train, prefix="local", host="localhost", store=store, device_selection=policy)
        del store
    result, = output
    result.report["device_selection"] = membership.selection
    return preview, result


def _state(value):
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().contiguous()
        return [str(t.dtype), list(t.shape), sha256(bytes(t.view(torch.uint8).flatten().tolist())).hexdigest()]
    if isinstance(value, dict):
        return {k: _state(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_state(x) for x in value]
    return value


def _digest(value):
    raw = json.dumps(_state(value), allow_nan=False, sort_keys=True).encode()
    return sha256(raw).hexdigest()


def _stage(preview, result):
    s = result.selection
    detail = s["explanation"]
    return dict(preview=preview["source"], preview_ranks=preview["selected_ranks"],
                source=s["source"], ranks=s["selected_ranks"], device=result.report["devices"][0],
                roster=[r["device"] for r in s["roster"]], probes=s["plan"]["completed_candidates"],
                calibration_seconds=s["calibration_seconds"], mode=detail["execution"]["mode"],
                updates=detail["actual"]["steps"], cursor=result.report.get("resumed_from_step", 0),
                steps=result.report["steps"], history=[r["loss"] for r in result.report["history"]])


def main(name, seed, arm, start):
    if name == "forecast":
        import forecast as recipe
    else:
        import masked_gpt as recipe
    torch.set_num_threads(1)
    job = replace(recipe.make_job(), seed=int(seed))
    workload = f"{name}-seed-{job.seed}-v1"
    stages = []
    ready = perf_counter()
    if arm == "direct":
        result = job.run(device="cpu")
    elif arm in ("legacy_resume", "local_resume"):
        run = legacy_part if arm == "legacy_resume" else run_part
        with TemporaryDirectory() as directory:
            first = run(replace(job, steps=2), workload, device="cpu", checkpoint_dir=directory)
            second = run(job, workload, checkpoint_dir=directory, resume=True)
            result = second[1]
            stages = [_stage(*first), _stage(*second)]
    else:
        options = {"device": arm} if arm in ("cpu", "mps") else {}
        if arm == "probe":
            options["max_probe_fraction"] = None
        preview, result = run_part(job, workload, **options)
        stages = [_stage(preview, result)]
    finished = perf_counter()
    check = recipe.compare(result, job)
    verified = perf_counter()
    report = result.report
    package = Path(forest_p.__file__).resolve()
    data = dict(recipe=name, arm=arm, seed=job.seed, package=version("forest-p"),
                installed=package.is_relative_to(Path(sys.prefix).resolve()),
                stages=stages, check=check, devices=report["devices"], validation=result.validation,
                losses=[r["loss"] for r in report["history"]],
                valid_tokens=[r.get("valid_tokens") for r in report["history"]],
                model_sha256=_digest(result.model.state_dict()), optimizer_sha256=_digest(result.optimizer.state_dict()),
                setup_seconds=ready-float(start), run_seconds=finished-ready, reference_seconds=verified-finished)
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
