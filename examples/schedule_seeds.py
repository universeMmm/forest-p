"""Compare a two-seed series on each device with independent and joint training."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


MODES = ("inspect", "auto", "confirm", "series-cpu", "series-accelerator", "parallel", "joint", "joint-shared")


def _recipe(name):
    if name == "forecast":
        import forecast
        return forecast
    import masked_gpt
    return masked_gpt


def _job(name):
    return replace(_recipe(name).make_job(), dynamic=False)


def _check(name, job, result):
    metrics = _recipe(name).compare(result, job)
    history = result.report["history"]
    return dict(metrics, validation=result.validation, losses=[r["loss"] for r in history],
                token_counts=[r.get("valid_tokens") for r in history],
                allocations=[r["allocations"] for r in history])


def _solo(name, device, seed):
    plan = _job(name).local(name, device=device)
    row, = plan.run_seeds([seed], check=lambda job, result: _check(name, job, result))
    return dict(quality_ok=True, **row)


def _one_joint(ctx, name, seed):
    job = replace(_job(name), seed=seed)
    result = job.run(ctx)
    if ctx.rank == 0:
        metrics = _check(name, job, result)
        return dict(quality_ok=metrics["quality_ok"], seed=seed, devices=result.report["devices"],
                    steps=job.steps, optimizer_steps=result.report["optimizer_steps"],
                    valid_tokens=result.report.get("valid_tokens"), metrics=metrics)


def _joint_worker(ctx, name, accelerator, seeds, target):
    if [m.device for m in ctx.devices] != [accelerator, "cpu"]:
        raise ValueError("Joint example requires one visible accelerator and one CPU")
    rows = [_one_joint(ctx, name, seed) for seed in seeds]
    if ctx.rank == 0:
        Path(target).write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def _joint(name, accelerator, seeds):
    import torch
    from forest_p.cluster import launch
    with TemporaryDirectory() as folder:
        target = Path(folder) / "report.json"
        store = torch.distributed.FileStore(str(Path(folder) / "store"), -1)
        try:
            launch(_joint_worker, prefix="seeds", host="localhost", store=store,
                   args=(name, accelerator, seeds, str(target)))
        finally:
            del store
        return json.loads(target.read_bytes())


def _cpu_child(name, seed):
    # Do not run two independent TrainingJobs on threads sharing default RNGs.
    program = ("import json,sys; from schedule_seeds import _solo; "
               "print(json.dumps(_solo(sys.argv[1], 'cpu', int(sys.argv[2])), allow_nan=False))")
    raw = subprocess.check_output([sys.executable, "-s", "-B", "-c", program, name, str(seed)],
                                  cwd=Path(__file__).resolve().parent, timeout=180)
    return json.loads(raw)


def schedule(args):
    import forest_p
    import torch
    from forest_p.experiments import ExperimentHistory, RunEstimate, SeedSeries, series_confirmation

    name, accelerator = args.recipe, args.accelerator
    if accelerator:
        visible = (["cuda:0"] if torch.version.cuda and torch.cuda.device_count() == 1 else
                   ["mps"] if torch.backends.mps.is_available() else [])
        if visible != [accelerator]:
            raise ValueError("Select one available accelerator. For CUDA expose a single GPU.")
    elif args.mode not in ("inspect", "auto", "confirm", "series-cpu"):
        raise ValueError("Supply --accelerator mps or --accelerator cuda:0")

    seeds = dict(zip(("a", "b"), args.seeds))
    base = sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
    runner = SeedSeries(seeds, lambda: _job(name), lambda job, result: _check(name, job, result), base=base)
    devices = ["cpu", accelerator] if accelerator else ["cpu"]
    specs = [runner.spec(d) for d in devices]
    context = [name, base, sha256(Path(__file__).read_bytes()).hexdigest(), devices, torch.get_num_threads()]
    history = ExperimentHistory(args.history_dir, json.dumps(context), args.environment)
    groups = [(d,) for d in devices]
    pair = {"a": (accelerator,), "b": ("cpu",)} if accelerator else None
    if accelerator:
        groups.append(tuple(devices))
    jobs = {key: [RunEstimate(group) for group in groups] for key in seeds}

    def submit(task, resources, attempt):
        seed = seeds[task]
        if len(resources) == 2:
            return _joint(name, accelerator, [seed])[0]
        if resources == ("cpu",):
            return _cpu_child(name, seed)
        return _solo(name, resources[0], seed)

    mode = args.mode
    report = plan = shared = confirmation = None
    if mode in ("inspect", "auto", "confirm"):
        plan = history.plan(jobs, series=specs, diagnose=True, reuse_batches=[pair] if pair else None,
                            max_concurrent=args.max_concurrent)
        confirmation = series_confirmation(plan)
        if mode == "confirm":
            report = history.confirm_series(plan, runner.open_series)
        elif mode == "auto" and plan["selected"]:
            report = history.execute(plan, submit, open_series=runner.open_series)
    elif mode.startswith("series-"):
        spec = specs[0 if mode == "series-cpu" else 1]
        report = history.run_series(spec, runner.open_series)
    elif mode == "parallel":
        if args.max_concurrent == 1:
            raise ValueError("Parallel mode needs two simultaneous tasks")
        report = history.run(pair, submit)
    elif mode == "joint":
        report = history.run({key: tuple(devices) for key in seeds}, submit)
    else:
        # A stronger manual control. Its total cannot price separate joint launches.
        start = perf_counter()
        rows = _joint(name, accelerator, args.seeds)
        shared = dict(rows=rows, makespan_seconds=perf_counter()-start)
    return dict(recipe=name, mode=mode, seeds=args.seeds, threads=torch.get_num_threads(),
                installed=Path(forest_p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
                trainer_version=version("forest-p"), plan=plan, report=report, joint_shared=shared,
                confirmation=confirmation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("forecast", "masked_gpt"))
    parser.add_argument("--seeds", nargs=2, type=int, required=True)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--environment", default="local-v1", help="Change when hardware or loading policy changes")
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"))
    parser.add_argument("--mode", choices=MODES, default="inspect")
    parser.add_argument("--max-concurrent", type=int, choices=(1, 2))
    data = schedule(parser.parse_args())
    print(json.dumps(data, allow_nan=False))
    if data["report"] and not data["report"]["quality_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
