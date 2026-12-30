"""Train the same synthetic forecast on one host or a fixed or selected cluster."""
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
from forest_p.cluster import AutoDevices, launch

HERE = Path(__file__).resolve()
RECIPE = HERE.with_name("forecast.py")
if not RECIPE.is_file():
    RECIPE = HERE.parents[1] / "examples/forecast.py"
REVISION = sha256(HERE.read_bytes() + RECIPE.read_bytes()).hexdigest()
FIXED = {"pair": ("mps", "mps"), "mixed": ("mps", "cpu"), "trio": ("mps", "mps", "cpu")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def job(recipe, args, seed):
    return replace(recipe["make_job"](), steps=args.steps, seed=seed, dynamic=False)


def probe(ctx, args, _):
    torch.set_num_threads(1)
    return job(runpy.run_path(str(RECIPE)), args, args.seeds[0]).probe(ctx)


def stamp(model):
    h = sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        data = tensor.detach().cpu().contiguous().view(torch.uint8)
        h.update(bytes(data.reshape(-1).tolist()))
    return h.hexdigest()


def train(ctx, args, output):
    torch.set_num_threads(1)
    recipe = runpy.run_path(str(RECIPE))
    rank = ctx.rank if ctx is not None else 0
    device = str(ctx.device).split(":")[0] if ctx is not None else args.mode
    results = []
    for seed in args.seeds:
        training = job(recipe, args, seed)
        seen = [[] for _ in range(args.steps)]

        def batch(step, start, stop, target):
            seen[step].extend(range(start, stop))
            return training.batch(step, start, stop, target)

        observed = replace(training, batch=batch)
        started = perf_counter()
        result = observed.run(ctx) if ctx is not None else observed.run(device=device)
        duration = perf_counter() - started
        row = dict(node=args.node, device=device, digest=stamp(result.model), indices=seen)
        workers = [row]
        if ctx is not None:
            keys = [f"fleet/{seed}/{i}" for i in range(ctx.world_size)]
            ctx.store.set(keys[rank], json.dumps(row))
            workers = [json.loads(ctx.store.get(k)) for k in keys]
        if rank:
            continue
        require(all(w["digest"] == row["digest"] for w in workers), "different replicas")
        for i, item in enumerate(result.report["history"]):
            parts = [w["indices"][i] for w in workers]
            require(sum(parts, []) == list(range(training.batch_size))
                    and list(map(len, parts)) == item["allocations"], "wrong sample partition")
        quality = recipe["compare"](result, training)
        require(quality["quality_ok"] and quality["optimizer_steps"] == args.steps, "invalid job")
        results.append(dict(seed=seed, validation=result.validation, quality=quality, train_s=duration,
                            workers=workers, samples=result.report["samples_by_rank"]))
    if not rank:
        output.write_text(json.dumps(results, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "mps", *FIXED, "probe", "reuse", "zero"))
    parser.add_argument("node", type=int, choices=(0, 1, 2))
    parser.add_argument("port", type=int)
    parser.add_argument("prefix")
    parser.add_argument("steps", type=int)
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    require(args.steps > 0 and args.prefix.isalnum() and len(set(args.seeds)) == len(args.seeds),
            "invalid trial")
    torch.set_num_threads(1)
    decision = None
    with TemporaryDirectory() as temp:
        path = Path(temp) / "series.json"
        if args.mode in ("cpu", "mps"):
            train(None, args, path)
        else:
            devices = FIXED.get(args.mode)
            if not devices:
                require(len(args.seeds) == 1, "only probe one workload")
            policy = AutoDevices(None if devices else probe, args.steps, REVISION,
                                 fixed_devices=devices, max_probe_fraction=None,
                                 probe_budget_seconds=None if args.mode == "probe" else 0.,
                                 cache_dir=args.cache)
            # The mixed control uses physical hosts 0 and 2, assigned dense node IDs.
            node = 1 if args.mode == "mixed" and args.node == 2 else args.node
            pool = launch(train, node_rank=node, num_nodes=len(devices) if devices else 3,
                          master_addr="127.0.0.1", master_port=args.port, prefix=args.prefix,
                          timeout_seconds=100, device_selection=policy, args=(args, path))
            require(path.is_file() == (pool.ranks[0].node_rank == node), "unexpected training root")
            sel = pool.selection
            decision = dict(source=sel["source"], ranks=sel["selected_ranks"],
                            completed=sel["plan"]["completed_candidates"],
                            seconds=sel["calibration_seconds"], wrote=sel.get("cache_written", False),
                            forecasts=[{k: row[k] for k in ("ranks", "setup_seconds", "step_seconds",
                                        "projected_seconds", "uncertainty_seconds")} for row in sel["candidates"]])
        print(json.dumps(dict(host=socket.gethostname(), node=args.node, prefix=args.prefix, mode=args.mode,
                              revision=REVISION, package=version("forest-p"), torch=str(torch.__version__),
                              selection=decision, jobs=json.loads(path.read_bytes()) if path.is_file() else []),
                         allow_nan=False))


if __name__ == "__main__":
    main()
