"""Run one real pair of variable-length decoder jobs per invocation.

Install forest-p[torch], put variable_decoder.py next to this file and choose
--mode learn explicitly to collect timings during useful work. The default
inspect mode only reads the current plan. --remaining includes today's pair.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
import json
from pathlib import Path

if __package__:
    from . import variable_decoder as decoder
else:
    import variable_decoder as decoder


def _installed_version(package):
    """Never label a source checkout with a different installation's version."""
    try:
        dist = distribution("forest-p")
    except PackageNotFoundError:
        return None
    origin = Path(package.__file__).resolve()
    # A previous build can leave stale .egg-info beside uninstalled sources.
    if dist.read_text("WHEEL") and origin == Path(dist.locate_file("forest_p/__init__.py")).resolve():
        return dist.version
    return None


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inspect", "learn", "fixed"), default="inspect")
    parser.add_argument("--devices", nargs="+", default=["cpu"], help="Allowed devices in preferred order")
    parser.add_argument("--fixed", help="One of --devices, used only with --mode fixed")
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--environment", default="local-v1")
    parser.add_argument("--remaining", type=int, required=True, help="Comparable pairs including this one")
    parser.add_argument("--seeds", nargs=2, type=int, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8, 16, 12])
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--microbatch-size", type=int)
    args = parser.parse_args(argv)
    if args.remaining < 1 or args.steps < 1 or args.batch_size < 1:
        parser.error("Counts must be positive")
    if args.microbatch_size is not None and not 1 <= args.microbatch_size <= args.batch_size:
        parser.error("Use a positive microbatch size no larger than batch size")
    if any(n < 2 or n > decoder.MAX_LENGTH for n in args.lengths):
        parser.error(f"Sequence lengths must be between 2 and {decoder.MAX_LENGTH}")
    if len(set(args.devices)) != len(args.devices):
        parser.error("Do not repeat a device")
    if args.mode == "fixed":
        if args.fixed not in args.devices:
            parser.error("Supply --fixed with a device from --devices")
    elif args.fixed is not None:
        parser.error("Use --fixed only with --mode fixed")
    if not args.environment.strip():
        parser.error("Supply an environment revision")
    return args


def _check(job, result):
    metrics = decoder.compare(result, job)
    rows = result.report["history"]
    return dict(metrics, validation=result.validation, losses=[r["loss"] for r in rows],
                token_counts=[r["valid_tokens"] for r in rows], allocations=[r["allocations"] for r in rows])


def _submit(*args):
    raise RuntimeError("This example only records complete series")


def schedule(args):
    import forest_p
    import torch
    from forest_p.experiments import ExperimentHistory, RunEstimate, SeedSeries, series_start

    package = _installed_version(forest_p)
    config = dict(steps=args.steps, lengths=args.lengths, batch_size=args.batch_size)

    def make_job():
        job = decoder.make_job(**config)
        if args.microbatch_size is not None:
            job = replace(job, microbatch_size=args.microbatch_size)
        return job

    sources = {p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(decoder.__file__))}
    threads = torch.get_num_threads()
    workload = dict(config=config, microbatch_size=args.microbatch_size, sources=sources,
                    devices=sorted(args.devices), threads=threads, launch="fresh-pair")
    # Only compare interchangeable seed pairs. Changing the device preference
    # does not invalidate a timing for the same physical device.
    seeds = dict(zip(("a", "b"), args.seeds))
    runner = SeedSeries(seeds, make_job, _check, base=sources["variable_decoder.py"])
    specs = [runner.spec(device) for device in args.devices]
    for device in args.devices:
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        if device.startswith("cuda:") and (not torch.version.cuda or not torch.cuda.is_available()
                                          or int(device[5:]) >= torch.cuda.device_count()):
            raise ValueError(f"{device} is unavailable")

    history = ExperimentHistory(args.history_dir, json.dumps(workload, sort_keys=True), args.environment)
    plan = decision = report = None
    if args.mode == "fixed":
        report = history.run_series(runner.spec(args.fixed), runner.open_series)
    else:
        jobs = {task: [RunEstimate((device,)) for device in args.devices] for task in seeds}
        plan = history.plan(jobs, series=specs, max_concurrent=1)
        decision = series_start(plan, remaining=args.remaining)
        if args.mode == "learn" and decision["action"] != "unavailable":
            report = history.execute_series_start(plan, _submit, remaining=args.remaining,
                                                  open_series=runner.open_series)
    return dict(mode=args.mode, seeds=args.seeds, devices=args.devices, fixed=args.fixed,
                remaining=args.remaining, environment=args.environment, workload=workload,
                installed=package is not None, trainer_version=package,
                plan=plan, decision=decision, report=report)


def main():
    data = schedule(parse())
    print(json.dumps(data, allow_nan=False))
    if data["mode"] != "inspect" and (not data["report"] or not data["report"]["quality_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
