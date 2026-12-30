"""Local training and explicit rank-zero recovery from a trusted recipe."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys
from time import perf_counter


_PROTOCOL = "forest-p-local-v1"


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON field in CLI data")
    return result


def _json_data(value):
    # Canonicalize keys before hashing. Scalar tensor validation results
    # are common, but never persist whole tensors or model objects.
    def scalar(item):
        from ._optional import require_torch
        if isinstance(item, require_torch().Tensor) and item.ndim == 0:
            return item.detach().item()
        raise TypeError("Use finite JSON metrics or scalar tensors")

    return json.loads(json.dumps(value, allow_nan=False, default=scalar), object_pairs_hook=_unique)


def _digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def _recipe(path, *, expected=None):
    # Run the same bytes we identify, even if a same-size edit left a stale pyc.
    path = path.resolve(strict=True)
    if path.suffix != ".py" or not path.is_file():
        raise ValueError("Expected a trusted local .py file")
    source = path.read_bytes()
    digest = sha256(source).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Experiment script changed since scheduling")
    name = "_forest_recipe_" + digest
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.path, sys.argv, sys.dont_write_bytecode
    sys.path = [str(path.parent), *sys.path]
    sys.argv = [str(path)]
    sys.dont_write_bytecode = True
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
        yield module, digest
    finally:
        sys.modules.pop(name, None)
        sys.path, sys.argv, sys.dont_write_bytecode = previous


def _prepare(module, digest, args):
    from .training import Checkpoints, TrainingJob

    factory = getattr(module, "make_job", None)
    if not callable(factory):
        raise ValueError("Define make_job() returning a TrainingJob. See forest-p init")
    job = factory()
    if not isinstance(job, TrainingJob):
        raise TypeError("make_job() must return a forest_p.training.TrainingJob")
    if job.checkpoints is not None:
        raise ValueError("Use --checkpoint-dir for CLI jobs. Use the Python API for custom Checkpoints")
    if args.steps is not None:
        job = replace(job, steps=args.steps)
    compare = getattr(module, "compare", None)
    if compare is not None and not callable(compare):
        raise TypeError("compare(result, job) must be callable")
    if compare is None and (args.require_check or args.history_dir is not None):
        raise ValueError("Define compare(result, job) returning a dict with quality_ok=True")
    if args.command == "resume-root":
        # Cluster writers used their own data/configuration key. Local CLI
        # hashes and automatic device routing do not describe that namespace.
        workload = args.workload
        if hasattr(module, "checkpoint_workload"):
            expected = module.checkpoint_workload(job)
            if not isinstance(expected, str) or not expected.strip():
                raise ValueError("checkpoint_workload(job) must return a nonempty string")
            if workload is not None and workload != expected:
                raise ValueError("--workload differs from checkpoint_workload(job)")
            workload = expected
        if workload is None:
            raise ValueError("Supply the original --workload or define checkpoint_workload(job)")
        spec = Checkpoints(args.checkpoint_dir, workload, interval=args.checkpoint_interval,
                           omit_frozen=args.omit_frozen)
        return replace(job, checkpoints=spec), None, compare, None, sha256(workload.encode()).hexdigest()
    # A larger target is allowed on resume. TrainingJob checks the saved
    # state and topology. Imported modules and external data need a revision.
    identity = [_PROTOCOL, digest, args.workload, job.seed, job.batch_size, job.microbatch_size,
                job.normalization, job.dynamic, job.frozen_base, job.timing_window_steps]
    revision = None
    if hasattr(module, "workload_revision"):
        value = module.workload_revision(job)
        if type(value) is not str or not value.strip():
            raise ValueError("workload_revision(job) must return a nonempty string")
        revision = sha256(value.encode()).hexdigest()
        identity.append(revision)
    key = _digest(identity)
    directory = args.checkpoint_dir
    if args.omit_frozen:
        job = replace(job, checkpoints=Checkpoints(directory, key, interval=args.checkpoint_interval, omit_frozen=True))
        directory = None
    timing = [key, bool(args.checkpoint_dir)]
    if args.omit_frozen:
        timing.append("compact")
    if args.checkpoint_interval != 1:
        timing.append(["interval", args.checkpoint_interval])
    plan = job.local(key, device=args.device, checkpoint_dir=directory,
                     checkpoint_interval=args.checkpoint_interval if directory is not None else None,
                     resume=args.command == "resume" or args.resume_preview,
                     probe_budget_seconds=args.probe_budget_seconds, history_dir=args.history_dir,
                     local_fallback=args.local_fallback, reuse_calibrations=args.reuse_calibrations,
                     local_workload=_digest(timing))
    return plan.job, plan, compare, revision, key


def _train(job, plan, compare, args):
    # Run checks inside the inline worker, before a successful timing is admitted.
    check = None
    validation = None
    verified_s = 0.

    def verify(result):
        nonlocal check, verified_s, validation
        started = perf_counter()
        if compare is not None:
            metrics = compare(result, job)
            if not isinstance(metrics, dict) or metrics.get("quality_ok") is not True:
                raise ValueError("compare(result, job) must return a dict with quality_ok=True")
            check = _json_data(metrics)
        validation = _json_data(result.validation)
        verified_s = perf_counter() - started

    if args.command == "resume-root":
        result = job._resume_root(device=args.device, host=args.host, verify=verify)
    else:
        result = plan._run_inline(verify)
    info = result.report
    record = dict(devices=info["devices"], selection=_json_data(result.selection), validation=validation,
                  quality_ok=True if check is not None else None, check=check, check_seconds=verified_s,
                  steps=info["steps"], optimizer_steps=info["optimizer_steps"], valid_tokens=info.get("valid_tokens"),
                  resumed_from_step=info.get("resumed_from_step", 0))
    if "checkpoint_summary" in info:
        record["checkpoint_summary"] = info["checkpoint_summary"]
    if args.command == "resume-root":
        # Keep the original host labels private.
        record["recovery"] = dict(initial_ranks=len(info["initial_topology"]),
                                  executed_steps=info["steps"] - info["resumed_from_step"],
                                  batch_size=job.batch_size, checkpoint_interval=job.checkpoints.interval,
                                  samples_by_rank=info["samples_by_rank"],
                                  retired_samples_by_rank=info["retired_samples_by_rank"])
    if args.export_weights or args.export_adapter:
        from ._cli_export import export
        # Only publish after worker checks and the local launch have both succeeded.
        started = perf_counter()
        record["export"] = export(result.model, args)
        record["export_seconds"] = perf_counter() - started
    return record


def execute(args, version):
    started = perf_counter()
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be positive")
    if not 0 <= args.probe_budget_seconds < 1e20:
        raise ValueError("Use a finite, nonnegative trial budget")
    if args.workload is not None and not args.workload.strip():
        raise ValueError("--workload must not be blank")
    if args.resume_preview and (args.checkpoint_dir is None or args.device != "auto"
                                or args.probe_budget_seconds or args.history_dir is not None):
        raise ValueError("plan --resume requires --checkpoint-dir and uses the saved device without trials or history")
    if (args.local_fallback or args.reuse_calibrations) and (args.history_dir is None or args.device != "auto"):
        raise ValueError("History selection options require --history-dir and automatic device selection")
    if args.checkpoint_interval is None:
        args.checkpoint_interval = 1
    elif args.checkpoint_dir is None or args.checkpoint_interval < 1:
        raise ValueError("Use a positive checkpoint interval with --checkpoint-dir")
    if args.command == "resume-root" and args.host is not None and not args.host.strip():
        raise ValueError("Use a nonempty host identifier")
    # Resolve caller-relative destinations before importing any user code.
    for name in ("checkpoint_dir", "history_dir", "export_weights", "export_adapter", "output"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.absolute())
    if args.history_dir is not None and not args.workload:
        raise ValueError("Include --workload to identify external inputs when using history")
    from ._cli_export import check_paths
    check_paths(args)
    with _recipe(args.recipe) as (module, digest):
        job, plan, compare, revision, key = _prepare(module, digest, args)
        details = dict(command=args.command, trainer_version=version, recipe_sha256=digest,
                       workload=key, seed=job.seed, steps=job.steps,
                       has_check=compare is not None)
        if revision:
            details["revision_sha256"] = revision
        if args.omit_frozen:
            details["omit_frozen"] = True
        if args.command == "plan":
            preview = plan.preview()
            if args.checkpoint_dir is not None:
                cursor = preview.get("checkpoint_cursor_hint", 0)
                details["checkpoint_plan"] = dict(interval=args.checkpoint_interval,
                                                  commits=_commits(cursor, job.steps, args.checkpoint_interval))
            return dict(details, preview=preview)
        run = _train(job, plan, compare, args)
    body = dict(details, **run, protocol=_PROTOCOL, elapsed_seconds=perf_counter() - started)
    body["sha256"] = _digest(body)
    if args.output is not None:
        text = json.dumps(body, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(text + "\n")
    return body


def _commits(cursor, steps, interval):
    return steps // interval - cursor // interval + int(cursor < steps and steps % interval != 0)


def _check_commits(data, cursor, steps):
    if "checkpoint_summary" not in data:  # Receipts from older versions.
        return {}
    row = data["checkpoint_summary"]
    if type(row) is not dict or set(row) != {"interval", "commits", "skipped"}:
        raise ValueError("Invalid checkpoint summary")
    interval, commits, skipped = row["interval"], row["commits"], row["skipped"]
    if (type(interval) is not int or interval < 1 or type(commits) is not int
            or commits != _commits(cursor, steps, interval)
            or type(skipped) is not dict or skipped.keys() - {"integrity", "nonfinite", "cast_overflow"}
            or skipped and cursor == 0 or any(type(v) is not int or v < 1 for v in skipped.values())
            or data["command"] == "resume-root" and data["recovery"]["checkpoint_interval"] != interval):
        raise ValueError("Inconsistent checkpoint summary")
    return dict(checkpoint_summary=row)


def _check_recovery(data, cursor, steps):
    recovery = data.get("recovery")
    if data["command"] != "resume-root":
        if "recovery" in data:
            raise ValueError("Unexpected rank-zero recovery details")
        return {}
    fields = {"initial_ranks", "batch_size", "checkpoint_interval", "executed_steps",
              "samples_by_rank", "retired_samples_by_rank"}
    if not isinstance(recovery, dict) or set(recovery) != fields:
        raise ValueError("Missing or unexpected rank-zero recovery details")
    retained, retired = recovery["samples_by_rank"], recovery["retired_samples_by_rank"]
    batch = recovery["batch_size"]
    if (data["selection"]["source"] != "manual" or data["selection"]["action"] != "direct"
            or any(type(recovery[k]) is not int or recovery[k] < 1
                   for k in ("initial_ranks", "batch_size", "checkpoint_interval"))
            or type(recovery["executed_steps"]) is not int or recovery["executed_steps"] != steps - cursor
            or type(retained) is not list or len(retained) != 1
            or type(retired) is not list or not retired or len(retired) + 1 != recovery["initial_ranks"]
            or any(type(n) is not int or n < 0 for n in retained + retired)
            or sum(retired) > cursor * batch or sum(retained + retired) != steps * batch):
        raise ValueError("Inconsistent rank-zero recovery receipt")
    return dict(recovery=recovery)


def report(path: Path, *, verify_export: Path | None = None):
    """Check for accidental edits before summarizing a local result. No code or pickle loading."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    from ._cli_experiments import PROTOCOL, summarize
    if isinstance(data, dict) and data.get("protocol") == PROTOCOL:
        return summarize(data, verify_export)
    if not isinstance(data, dict) or data.get("protocol") != _PROTOCOL:
        raise ValueError("Expected a forest-p train or resume receipt, including resume-root")
    if data.pop("sha256", None) != _digest(data):
        raise ValueError("Receipt checksum mismatch")
    selection = data["selection"]
    device, = data["devices"]
    check = data["check"]
    steps, updates, cursor = data["steps"], data["optimizer_steps"], data["resumed_from_step"]
    if (type(steps) is not int or steps < 1 or type(updates) is not int or not 0 <= updates <= steps
            or type(cursor) is not int or not 0 <= cursor <= steps
            or (data["command"], selection["source"] == "checkpoint", cursor > 0)
            not in (("train", False, False), ("resume", True, True), ("resume-root", False, True))
            or data["has_check"] is not (check is not None)
            or (check is not None and (not isinstance(check, dict) or check.get("quality_ok") is not True))
            or data["quality_ok"] is not (True if check is not None else None)
            or not math.isfinite(data["elapsed_seconds"]) or data["elapsed_seconds"] < 0
            or [r["device"] for r in selection["roster"] if r["rank"] in selection["selected_ranks"]] != [device]):
        raise ValueError("Inconsistent training receipt")
    from ._cli_export import inspect_export
    return dict(command=data["command"], trainer_version=data["trainer_version"], device=device,
                source=selection["source"], reason=selection.get("reason", selection["source"]), steps=steps,
                resumed_from_step=cursor, optimizer_steps=updates, valid_tokens=data["valid_tokens"],
                validation=data["validation"], quality_ok=data["quality_ok"], elapsed_seconds=data["elapsed_seconds"],
                **_check_recovery(data, cursor, steps), **_check_commits(data, cursor, steps),
                **inspect_export(data, verify_export))

