"""Choose and explicitly run two independent seeds of one trusted recipe."""
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from ._cli_training import _digest, _json_data, _recipe, _unique

PROTOCOL = "forest-p-experiments-v1"
MODES = ("cpu", "accelerator", "parallel", "joint", "auto", "learn", "confirm")


def arguments(commands):
    p = commands.add_parser("experiments", allow_abbrev=False,
                            help="preview or explicitly run a checked two-seed schedule")
    p.add_argument("recipe", type=Path, help="trusted script defining make_job() and compare(result, job)")
    p.add_argument("--seeds", required=True, type=int, nargs=2, metavar=("FIRST", "SECOND"))
    p.add_argument("--history-dir", required=True, type=Path, help="private experiment history")
    p.add_argument("--workload", required=True, help="revision of external data, dependencies and checks")
    p.add_argument("--environment", default="local-v1", help="revise on known hardware or load changes")
    p.add_argument("--steps", type=int, help="total batches per seed")
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), help="opt into a CPU plus one visible accelerator")
    p.add_argument("--run", choices=MODES, help="execute this submission, default is a read-only preview")
    p.add_argument("--remaining", type=int, default=1, help="comparable pairs including this one, for learn")
    p.add_argument("--interchangeable", action="store_true",
                   help="reuse timings across different seeds only when work and quality checks are equivalent")
    p.add_argument("--export", choices=("weights", "adapter"), help="one checked export per seed")
    p.add_argument("--export-dir", type=Path, help="new export directory, required with --run and --export")
    p.add_argument("--output", type=Path, help="write execution receipt to a new file")


def _make(module, steps):
    from .training import TrainingJob

    if not callable(getattr(module, "make_job", None)) or not callable(getattr(module, "compare", None)):
        raise ValueError("Experiments require make_job() and compare(result, job)")
    job = module.make_job()
    if type(job) is not TrainingJob or job.checkpoints is not None:
        raise ValueError("Return a fresh TrainingJob without checkpoints. Use run_seeds for checkpointed series")
    return job if steps is None else replace(job, steps=steps)


def _contract(module, job):
    revision = module.workload_revision(job) if hasattr(module, "workload_revision") else "script"
    if type(revision) is not str or not revision.strip():
        raise ValueError("workload_revision(job) must return a nonempty string")
    return _digest([revision, job.steps, job.batch_size, job.microbatch_size, job.normalization,
                    job.frozen_base, job.dynamic, job._plan_digest, job.timing_window_steps])


def _name(seed, kind):
    return f"seed-{seed}" + (".pt" if kind == "weights" else ".adapter")


def _checked(module, spec, job, result):
    metrics = _json_data(module.compare(result, job))
    if not isinstance(metrics, dict) or metrics.get("quality_ok") is not True:
        raise ValueError("compare(result, job) must return a dict with quality_ok=True")
    info = result.report
    row = dict(quality_ok=True, check=metrics, validation=_json_data(result.validation),
               final_loss=info["history"][-1]["loss"])
    if spec["export"]:
        path = Path(spec["export_dir"]) / _name(job.seed, spec["export"])
        start = perf_counter()
        if spec["export"] == "weights":
            from .training import export_weights
            row["export"] = export_weights(result.model, path)
        else:
            from .hf import export_qv_adapter
            row["export"] = dict(format="peft_qv",
                                 **export_qv_adapter(result.model, path, include_base_path=False))
        row["export_seconds"] = perf_counter() - start
    return row


def _solo(module, job, spec, device, seed):
    plan = job.local(spec["contract"], device=device)
    row, = plan.run_seeds([seed], check=lambda current, result: _checked(module, spec, current, result))
    return dict(quality_ok=True, **row)


def _worker(spec, seed, target, ctx=None):
    # Rebuild from verified source in each process. Do not pickle script callbacks.
    with redirect_stdout(sys.stderr), _recipe(Path(spec["recipe"]), expected=spec["digest"]) as (module, _):
        job = _make(module, spec["steps"])
        if _contract(module, job) != spec["contract"]:
            raise ValueError("Experiment workload changed since scheduling")
        if ctx is None:
            row = _solo(module, job, spec, "cpu", seed)
        else:
            if [m.device for m in ctx.devices] != [spec["accelerator"], "cpu"]:
                raise ValueError("Expected one accelerator and one CPU worker")
            job = replace(job, seed=seed)
            result = job.run(ctx)
            if ctx.rank:
                return
            info = result.report
            row = dict(quality_ok=True, seed=seed, devices=info["devices"], steps=info["steps"],
                       optimizer_steps=info["optimizer_steps"], valid_tokens=info.get("valid_tokens"),
                       metrics=_checked(module, spec, job, result))
        with Path(target).open("x", encoding="utf-8") as out:
            json.dump(row, out, allow_nan=False)


def _joint_worker(ctx, spec, seed, target):
    _worker(spec, seed, target, ctx)


def _isolated(spec, seed, *, joint):
    with TemporaryDirectory() as directory:
        target = Path(directory) / "task.json"
        if joint:
            from ._optional import require_torch
            from .cluster import launch

            store = require_torch().distributed.FileStore(str(Path(directory) / "store"), -1)
            try:
                launch(_joint_worker, store=store, prefix="pair", host="localhost",
                       args=(spec, seed, str(target)))
            finally:
                del store
        else:
            # The accelerator task owns this interpreter's global RNG streams.
            # Keep the CPU task and its imports in a fresh interpreter.
            entry = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
                     "from forest_p._cli_experiments import _worker; _worker(*json.load(sys.stdin))")
            subprocess.run([sys.executable, "-IB", "-c", entry, str(Path(__file__).resolve().parents[1])],
                           input=json.dumps([spec, seed, str(target)]).encode(), stdout=subprocess.DEVNULL,
                           check=True)
        return json.loads(target.read_bytes(), object_pairs_hook=_unique)


def _validate(args):
    from ._training_series import _validate_seeds
    _validate_seeds(args.seeds)
    if not args.workload.strip() or not args.environment.strip() or args.remaining < 1:
        raise ValueError("Use nonempty revisions and a positive --remaining including this pair")
    if args.remaining != 1 and args.run not in (None, "learn"):
        raise ValueError("--remaining applies only to preview or --run learn")
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.run in ("accelerator", "joint", "parallel") and not args.accelerator:
        raise ValueError("Supply --accelerator to permit this assignment")
    if args.accelerator:
        from ._cluster_membership import discover_local_devices
        if tuple(discover_local_devices()) != (args.accelerator, "cpu"):
            raise ValueError("Expose one available accelerator and the CPU, or omit --accelerator")
    if args.export == "adapter" and importlib.util.find_spec("peft") is None:
        raise ImportError("Install forest-p[lora] to export PEFT adapters")
    if args.run is None and (args.output or args.export_dir):
        raise ValueError("Preview does not write files. Supply --run to produce output")
    if args.run is not None and bool(args.export) != bool(args.export_dir):
        raise ValueError("Use --export with a new --export-dir")
    for key in ("recipe", "history_dir", "output", "export_dir"):
        path = getattr(args, key)
        if path:
            path = path.absolute()
            setattr(args, key, path)
            if key in ("output", "export_dir"):
                if path.exists() or path.is_symlink() or not path.parent.is_dir():
                    raise ValueError("Choose new destinations in existing directories")
                if args.history_dir.resolve().is_relative_to(path.resolve()):
                    raise ValueError("Keep the history directory separate from the output")
    from ._cli_export import _key
    if args.output and args.export_dir and _key(args.output) == _key(args.export_dir):
        raise ValueError("Use distinct output paths")
    if args.output and args.history_dir.resolve() in args.output.resolve().parents:
        raise ValueError("Keep the receipt outside the history directory")


def execute(args, version):
    from .experiments import ExperimentHistory, RunEstimate, SeedSeries, series_confirmation, series_start
    from ._optional import require_torch

    started = perf_counter()
    _validate(args)
    torch = require_torch()
    seeds = dict(zip(("a", "b"), args.seeds, strict=True))
    accelerator = args.accelerator
    devices = ["cpu"] + ([accelerator] if accelerator else [])
    with _recipe(args.recipe) as (module, digest):
        job = _make(module, args.steps)
        contract = _contract(module, job)
        spec = dict(recipe=str(args.recipe), digest=digest, accelerator=accelerator, contract=contract,
                    steps=args.steps, export=args.export, export_dir=str(args.export_dir) if args.export_dir else None)
        workload = _digest([PROTOCOL, version, digest, args.workload, contract, devices, torch.get_num_threads(),
                            args.export, None if args.interchangeable else args.seeds])
        runner = SeedSeries(seeds, lambda: job, lambda j, r: _checked(module, spec, j, r), base=workload)
        specs = [runner.spec(device) for device in devices]
        history = ExperimentHistory(args.history_dir, workload, args.environment)
        options = [RunEstimate((device,)) for device in devices]
        pair = {"a": (accelerator,), "b": ("cpu",)} if accelerator else None
        if pair:
            options.append(RunEstimate(tuple(devices)))
        jobs = {name: list(options) for name in seeds}

        def submit(task, resources, attempt):
            if len(resources) == 2 or resources == ("cpu",):
                return _isolated(spec, seeds[task], joint=len(resources) == 2)
            return _solo(module, job, spec, accelerator, seeds[task])

        mode = args.run
        plan = advice = report = confirmation = None
        if mode in (None, "auto", "learn", "confirm"):
            plan = history.plan(jobs, series=specs, diagnose=True, reuse_batches=[pair] if pair else None)
            advice = series_start(plan, remaining=args.remaining)
            confirmation = series_confirmation(plan)
            if mode == "confirm" and confirmation is None:
                raise ValueError("No pending series confirmation. Inspect the plan before confirming")
            if mode == "auto" and not plan["selected"]:
                raise ValueError("No qualified schedule. Inspect the plan or explicitly use --run learn")
            if mode == "learn" and advice["action"] == "unavailable":
                raise ValueError("No available learning action. Inspect the plan or choose a fixed assignment")
        if args.export_dir:
            args.export_dir.mkdir(mode=0o700)
        if mode in ("cpu", "accelerator"):
            report = history.run_series(specs[int(mode == "accelerator")], runner.open_series)
        elif mode == "parallel":
            report = history.run(pair, submit, explain=True)
        elif mode == "joint":
            report = history.run({task: tuple(devices) for task in seeds}, submit, explain=True)
        elif mode == "auto":
            report = history.execute(plan, submit, open_series=runner.open_series)
        elif mode == "learn":
            report = history.execute_series_start(plan, submit, open_series=runner.open_series, remaining=args.remaining)
        elif mode == "confirm":
            report = history.confirm_series(plan, runner.open_series)
    data = dict(protocol=PROTOCOL, command="experiments", trainer_version=version, recipe_sha256=digest,
                workload=workload, seeds=args.seeds, interchangeable=args.interchangeable, steps=job.steps,
                devices=devices, mode=mode or "inspect", plan=plan, advice=advice, export_kind=args.export,
                confirmation=confirmation, report=report, elapsed_seconds=perf_counter()-started)
    data["sha256"] = _digest(data)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False, indent=2)
    return data


def _assignment(data):
    mode, devices = data["mode"], data["devices"]
    if devices not in (["cpu"], ["cpu", "mps"], ["cpu", "cuda:0"]):
        raise ValueError("Invalid CPU and accelerator roster")
    if mode in ("cpu", "accelerator", "joint", "parallel"):
        if not (data["plan"] is data["advice"] is None):
            raise ValueError("Manual run cannot claim an automatic selection")
        if mode != "cpu" and len(devices) != 2:
            raise ValueError("A second device is required")
        if mode == "joint":
            return "assigned", dict.fromkeys(("a", "b"), list(reversed(devices)))
        if mode == "parallel":
            return "assigned", dict(a=[devices[1]], b=["cpu"])
        resource = devices[int(mode == "accelerator")]
    elif mode == "confirm":
        resource = data["confirmation"]["spec"]["resource"]
    elif mode == "learn" and data["advice"]["action"] in ("first", "compare", "confirm"):
        resource = data["advice"]["spec"]["resource"]
    else:
        selected = data["plan"]["selected"]
        choice = data["plan"]["plans"][selected]
        if selected != "series":
            if selected not in ("independent", "mixed", "joint", "single"):
                raise ValueError("Unknown execution strategy")
            return selected, {r["task"]: r["resources"] for r in choice["schedule"]}
        resource = choice["resource"]
    return "series", dict.fromkeys(("a", "b"), [resource])


def summarize(data, verify_export=None):
    """Read only JSON and optionally hash known filenames under a user-supplied directory."""
    from ._cli_export import inspect_export
    from ._training_series import _validate_seeds

    if data.get("sha256") != _digest({k: v for k, v in data.items() if k != "sha256"}):
        raise ValueError("Experiment receipt checksum mismatch")
    report = data["report"]
    kind = data["export_kind"]
    seeds = _validate_seeds(data["seeds"])
    if (data["protocol"] != PROTOCOL or data["command"] != "experiments" or data["mode"] not in MODES
            or len(seeds) != 2 or type(data["interchangeable"]) is not bool
            or not all(re.fullmatch("[a-f0-9]{64}", data[k]) for k in ("recipe_sha256", "workload"))
            or type(data["steps"]) is not int or data["steps"] < 1
            or kind not in (None, "weights", "adapter") or report["quality_ok"] is not True
            or report["failed_tasks"] != [] or report["failed_attempts"] != 0 or report["retries"] != 0
            or len(report["tasks"]) != 2 or not 0 < report["makespan_seconds"] <= data["elapsed_seconds"]):
        raise ValueError("Expected a complete successful two-seed submission")
    selected, assignments = _assignment(data)
    if report["selected"] != selected or set(assignments) != {"a", "b"}:
        raise ValueError("Experiment plan differs from execution")
    if verify_export and (not kind or verify_export.is_symlink() or not verify_export.is_dir()):
        raise ValueError("Expected the original export directory")
    results = []
    by_name = {row["task"]: row for row in report["tasks"]}
    for task, seed in zip(("a", "b"), seeds, strict=True):
        item = by_name[task]
        attempt, = item["attempts"]
        result = attempt["result"]
        metrics = result["metrics"]
        devices = result["devices"]
        if (not all(obj["quality_ok"] is True for obj in (item, attempt, result, metrics, metrics["check"]))
                or type(result["seed"]) is not int or result["seed"] != seed or result["steps"] != data["steps"]
                or result.get("resumed_from_step", 0) != 0 or attempt["attempt"] != 1
                or attempt["failure"] is not None or attempt["error_type"] is not None
                or attempt["start_seconds"] != item["start_seconds"] or attempt["end_seconds"] != item["end_seconds"]
                or attempt["elapsed_seconds"] != item["end_seconds"] - item["start_seconds"]
                or type(result["optimizer_steps"]) is not int or not 0 <= result["optimizer_steps"] <= data["steps"]
                or result["valid_tokens"] is not None and (type(result["valid_tokens"]) is not int
                                                          or result["valid_tokens"] < 0)
                or not devices or len(devices) != len(set(devices)) or not set(devices) <= set(data["devices"])
                or sorted(devices) != sorted(item["resources"]) or sorted(devices) != sorted(assignments[task])
                or not 0 <= item["start_seconds"] <= item["end_seconds"] <= report["makespan_seconds"]
                or ("export" in metrics) != bool(kind)):
            raise ValueError("Inconsistent experiment task")
        path = verify_export / _name(seed, kind) if verify_export else None
        info = inspect_export(dict(metrics, elapsed_seconds=attempt["elapsed_seconds"]), path)
        if kind and info["export"]["format"] != ("peft_qv" if kind == "adapter" else "state_dict"):
            raise ValueError("Unexpected export format")
        results.append(dict(seed=seed, devices=devices, optimizer_steps=result["optimizer_steps"],
                            valid_tokens=result["valid_tokens"], validation=metrics["validation"], **info))
    return dict(command="experiments", mode=data["mode"], trainer_version=data["trainer_version"],
                selected=report["selected"], quality_ok=True, steps=data["steps"], tasks=results,
                makespan_seconds=report["makespan_seconds"], elapsed_seconds=data["elapsed_seconds"])
