"""A single-host control or one endpoint of the two-Mac forecast benchmark.

Use the same trusted forecast.py and a fresh job name on both hosts. Only
the chosen training root returns the comparison to a full-batch CPU run.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import runpy
import socket
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from forest_p.cluster import AutoDevices, launch, load_cluster_config


SCRIPT = Path(__file__).resolve()
RECIPE = SCRIPT.with_name("forecast.py")
if not RECIPE.exists():
    RECIPE = SCRIPT.parent.parent / "examples" / "forecast.py"
REVISION = sha256(SCRIPT.read_bytes() + RECIPE.read_bytes()).hexdigest()
MODES = ("cpu", "mps", "pair", "zero", "probe", "reuse")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _job(steps, seed):
    torch.set_num_threads(1)
    module = runpy.run_path(str(RECIPE))
    job = replace(module["make_job"](), steps=steps, seed=seed, dynamic=False)
    return job, module["compare"]


def _probe(ctx, steps, seed, *_):
    job, _ = _job(steps, seed)
    return job.probe(ctx)


def _stamp(model):
    digest = sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _run(ctx, steps, seed, names, receipt):
    job, compare = _job(steps, seed)
    rank = ctx.rank if ctx is not None else 0
    device = str(ctx.device).split(":")[0] if ctx is not None else names[0]
    node = ctx.node_rank if ctx is not None else names[1]
    indices = [[] for _ in range(steps)]

    def collect(step, start, stop, target):
        indices[step].extend(range(start, stop))
        return job.batch(step, start, stop, target)

    tracked = replace(job, batch=collect)
    start = perf_counter()
    result = tracked.run(ctx) if ctx is not None else tracked.run(device=device)
    run_s = perf_counter() - start
    _require(result.report["optimizer_steps"] == steps, "incomplete updates")
    worker = dict(rank=rank, node=node, device=device, indices=indices, state=_stamp(result.model))
    if ctx is not None:
        _require(socket.gethostname().casefold() == names[node].casefold(), "unexpected host")
        keys = [f"forecast-check/{r}" for r in range(ctx.world_size)]
        ctx.store.set(keys[rank], json.dumps(worker))
        workers = [json.loads(ctx.store.get(key)) for key in keys]
    else:
        workers = [worker]
    if rank:
        return

    started = perf_counter()
    quality = compare(result, job)
    _require(quality["quality_ok"] is True, "independent reference mismatch")
    _require(all(w["state"] == worker["state"] for w in workers), "replicas differ")
    for j, row in enumerate(result.report["history"]):
        parts = [w["indices"][j] for w in workers]
        _require(list(map(len, parts)) == row["allocations"] and
                 sum(parts, []) == list(range(job.batch_size)), "missing or repeated sample")
    payload = dict(validation=result.validation, quality=quality, workers=workers,
                   update_and_validation_s=run_s, reference_check_s=perf_counter()-started,
                   losses=[h["loss"] for h in result.report["history"]],
                   samples=result.report["samples_by_rank"])
    receipt.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def _selection(row):
    # Do not include machine names, identifiers, paths or cache keys.
    return dict(source=row["source"], selected=row["selected_ranks"], reason=row["reason"],
                completed=row["plan"]["completed_candidates"], selection_s=row["calibration_seconds"],
                cached=row.get("cache_written", False),
                forecasts=[{key: candidate[key] for key in
                            ("ranks", "setup_seconds", "step_seconds", "projected_seconds",
                             "uncertainty_seconds")} for candidate in row["candidates"]])


def measure(args):
    torch.set_num_threads(1)
    config = load_cluster_config(args.config)
    _require(len(config.nodes) == 2, "expected two hosts")
    kwargs = config.launch_kwargs()
    node = kwargs["node_rank"]
    summary = dict(protocol="mac-forecast-v1", node=node, revision=REVISION,
                   mode=args.mode, steps=args.steps, seed=args.seed, job=args.job,
                   trainer=version("forest-p"), torch=torch.__version__)
    with TemporaryDirectory() as tmp:
        destination = Path(tmp) / "result.json"
        if args.mode in ("cpu", "mps"):
            _run(None, args.steps, args.seed, (args.mode, node), destination)
        else:
            kwargs["prefix"] += "-" + args.job
            pair = args.mode == "pair"
            policy = AutoDevices(None if pair else _probe, args.steps, REVISION,
                                 fixed_devices=("mps", "mps") if pair else None,
                                 max_probe_fraction=None,
                                 cache_dir=args.cache_dir,
                                 probe_budget_seconds=None if args.mode=="probe" else 0.)
            pool = launch(_run, args=(args.steps, args.seed, config.nodes, destination),
                          device_selection=policy, **kwargs)
            summary["selection"] = _selection(pool.selection)
            _require(destination.exists() == (pool.ranks[0].node_rank == node), "missing training root")
        summary["result"] = json.loads(destination.read_bytes()) if destination.exists() else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.steps < 4 or not args.job.isalnum():
        parser.error("use at least four steps and an alphanumeric job name")
    if (args.mode in ("probe", "reuse")) != (args.cache_dir is not None):
        parser.error("only probe and reuse require --cache-dir")
    if args.mode == "probe" and args.cache_dir.exists() and any(args.cache_dir.iterdir()):
        parser.error("use an empty directory for a fresh probe")
    print(json.dumps(measure(args), allow_nan=False))


if __name__ == "__main__":
    main()

