"""Sequential local seed runs, with independent checkpoint and device timing keys."""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

from ._optional import require_torch
from ._training_checkpoint import _NAME
from ._training_safety import training_mode
from .training import _random_streams


def _key(kind, *parts):
    encoded = json.dumps(parts, separators=(",", ":"), allow_nan=False).encode()
    return "forest-p-seeds-v1-" + kind + "-" + sha256(encoded).hexdigest()


def _committed(spec):
    # A failed first write may leave a directory and an uncommitted temporary.
    # Never treat an unreadable, corrupt or renamed snapshot as a fresh job.
    folder = spec.folder
    if folder.is_symlink():
        raise ValueError("Checkpoint namespace cannot be a symlink")
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:
        return False
    if any(_NAME.fullmatch(p.name) for p in entries):
        return True
    if any(not p.name.startswith(".pending-") or p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("Unrecognized checkpoint contents")
    return False


def _validate_seeds(seeds):
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("seeds must be a nonempty list or tuple")
    seeds = tuple(seeds)
    if (any(type(s) is not int or not 0 <= s < 1 << 64 for s in seeds)
            or len({s % (1 << 32) for s in seeds}) != len(seeds)):
        raise ValueError("Use unsigned 64-bit seeds with distinct low 32 bits")
    return seeds


def _plans(plan, seeds, start_missing):
    seeds = _validate_seeds(seeds)
    spec = plan.job.checkpoints
    if type(start_missing) is not bool or (start_missing and (spec is None or not spec.resume)):
        raise ValueError("start_missing requires resume=True and checkpoints")
    if plan.policy.target_start_time is not None:
        raise ValueError("A single target_start_time cannot be reused for a series")
    configs = []
    missing = False
    for index, seed in enumerate(seeds):
        saved = spec
        if saved is not None:
            saved = replace(spec, workload=_key("checkpoint", spec.workload, seed))
            if _committed(saved):
                if not spec.resume:
                    raise FileExistsError(f"Checkpoints already exist for seed {seed}")
                if missing:
                    raise ValueError("start_missing can only start a missing suffix")
            elif spec.resume:
                if not start_missing or index == 0:
                    raise ValueError(f"No intact checkpoint found for seed {seed}")
                missing = True
                saved = replace(saved, resume=False)
        job = replace(plan.job, seed=seed, checkpoints=saved)
        # The same checks, data and callbacks must be represented in workload.
        # Position distinguishes process reuse, not whether a device is warm.
        scope = _key("timing", plan.policy.local_workload, "first" if index == 0 else "later",
                     (saved.interval, saved.omit_frozen) if saved else None)
        policy = replace(plan.policy, probe=job.probe, local_workload=scope)
        configs.append(replace(plan, job=job, policy=policy))
    return configs


def run_checked(plan, check):
    """Validate inside the worker, before the launcher admits a successful timing."""
    if not callable(check):
        raise TypeError("check must be callable")
    job = plan.job

    def verify(result):
        start = perf_counter()
        torch = require_torch()
        device = torch.device(result.report["devices"][0])
        with training_mode(torch), _random_streams(torch, device, job.seed):
            data = check(job, result)
            if not isinstance(data, dict) or data.get("quality_ok") is not True:
                raise ValueError(f"Seed {job.seed} check must return quality_ok=True")
            try:
                metrics = json.loads(json.dumps(data, allow_nan=False))
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                raise ValueError(f"Seed {job.seed} check must return finite JSON metrics") from exc
        result.report.update(check=metrics, check_seconds=perf_counter() - start)

    return plan._run_inline(verify)


def _one(plan, check):
    # Finish checking and release this job's result before constructing the next model.
    start = perf_counter()
    result = run_checked(plan, check)
    wall = perf_counter() - start
    report = result.report
    return dict(seed=plan.job.seed, devices=report["devices"], selection=result.selection, metrics=report["check"],
                steps=report["steps"], optimizer_steps=report["optimizer_steps"],
                valid_tokens=report.get("valid_tokens"), resumed_from_step=report.get("resumed_from_step", 0),
                run_seconds=wall, check_seconds=report["check_seconds"])


def run_seeds(plan, seeds, check, start_missing):
    if not callable(check):
        raise TypeError("check must be callable")
    plans = _plans(plan, seeds, start_missing)
    return [_one(current, check) for current in plans]
