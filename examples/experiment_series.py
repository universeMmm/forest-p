"""Compare fresh launches with a single process running two independent jobs.

python examples/experiment_series.py
python examples/experiment_series.py --mode series
python examples/experiment_series.py --mode auto --max-concurrent 1
python examples/experiment_series.py --device cuda:0 --mode inspect --reuse-pair
python examples/experiment_series.py --device cuda:0 --mode confirm --reuse-pair

The default inspect mode reads history without submitting work. A series
needs two consistent, successful observations in the same environment.
Run the explicit modes only for work you intend to do. Primary runs both
tasks in fresh processes on the primary device. With --device mps or
--device cuda:0, helper runs the short task on CPU and pair runs it
alongside the standard task on the primary device. A limit of one excludes
pair while keeping sequential assignments and series available.
In inspect or auto mode, --reuse-pair permits a complete CPU and accelerator
pair to qualify from two stable overlapping runs without separate solo jobs.
Check the confirmation field first. When one more observation is needed,
confirm explicitly runs that pair once, even if a series qualifies. Auto
never requests confirmation. A null confirmation means the pair cannot
be confirmed. Confirm needs two available slots and disallows payback options.

The series timer includes loading the example, running both jobs and
restoring the CPU thread count. It excludes interpreter and CLI startup.
Use a dedicated process because PyTorch thread settings are process-wide.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path

from forest_p.experiments import ExperimentHistory, Payback, RunEstimate, SeriesSpec, batch_confirmation

if __package__:
    from . import experiment_history as fresh
else:
    import experiment_history as fresh


def _training_script():
    if __package__:
        from . import train_transformer
    else:
        import train_transformer
    return train_transformer


@contextmanager
def open_series(spec):
    """Share interpreter startup while creating fresh model and optimizer state."""
    script = _training_script()

    def run(task, resources, attempt):
        steps = fresh.STEPS[task]
        job = script.TrainingJob(script.build_model, script.build_optimizer, script.batch, script.loss,
                                 validate=script.validate, steps=steps, batch_size=script.BATCH_SIZE,
                                 microbatch_size=2, seed=120)
        result = job.run(device=spec.resource)
        report = result.report
        metrics = dict(devices=report["devices"], steps=report["optimizer_steps"],
                       resumed_from_step=report.get("resumed_from_step"),
                       selection=report.get("device_selection", {}).get("source"),
                       loss=report["history"][-1]["loss"], validation=result.validation)
        if not math.isfinite(metrics["loss"]) or not math.isfinite(metrics["validation"]):
            raise ValueError("Non-finite Transformer metrics")
        passed = (metrics["devices"] == list(resources) and metrics["steps"] == steps
                  and 0 <= metrics["validation"] <= fresh.TARGET)
        return dict(quality_ok=passed, metrics=metrics)

    # Match OMP_NUM_THREADS=1 in the fresh-process callback.
    threads = script.torch.get_num_threads()
    try:
        script.torch.set_num_threads(1)
        yield run
    finally:
        script.torch.set_num_threads(threads)


def _summary(plan, device):
    selected, info = plan["selected"], plan["history"]
    return dict(selected=selected, reason=plan["reason"], history_status=info["status"],
                predicted_s=plan["plans"][selected]["makespan_seconds"] if selected else None,
                max_concurrent=info.get("max_concurrent"), series=info["series"],
                coverage=info["coverage"], observations=info["observations"],
                diagnostics=fresh.diagnostics(plan, device), cpu_load=info.get("cpu_load"),
                **({"payback": info["payback"]} if "payback" in info else {}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=("cpu", "mps", "cuda:0"), default="cpu")
    p.add_argument("--mode", choices=("inspect", "primary", "helper", "pair", "series", "auto", "confirm"),
                   default="inspect")
    p.add_argument("--history-dir", type=Path, default=Path(".training/copy-series"))
    p.add_argument("--environment", default="local", help="Change when hardware or load conditions change.")
    p.add_argument("--max-concurrent", type=int, help="Maximum number of simultaneous training jobs.")
    p.add_argument("--max-age-seconds", type=fresh.age_seconds, default=3600., help="History validity in seconds.")
    p.add_argument("--separate-cpu-load", action="store_true", help="Split timing history by measured host load.")
    p.add_argument("--repetitions", type=int, help="Project this many submissions without repeating execution.")
    p.add_argument("--acquisition-seconds", type=float, help="Extra time spent collecting history, charged once.")
    p.add_argument("--overhead-seconds", type=float, help="Extra scheduling cost per submission, default 0.")
    p.add_argument("--baseline", choices=("single", "series"), help="Payback reference, default single.")
    fresh.add_pair_option(p)
    args = p.parse_args(argv)
    fresh.check_pair_option(p, args)
    payback = None
    if any(v is not None for v in (args.repetitions, args.acquisition_seconds, args.overhead_seconds, args.baseline)):
        if args.mode not in ("inspect", "auto") or args.repetitions is None or args.acquisition_seconds is None:
            p.error("Use --repetitions and --acquisition-seconds together in inspect or auto mode")
        try:
            payback = Payback(args.repetitions, args.acquisition_seconds, baseline=args.baseline or "single",
                              overhead_seconds=0. if args.overhead_seconds is None else args.overhead_seconds)
        except ValueError as exc:
            p.error(str(exc))
    if args.max_concurrent is not None and args.max_concurrent < 1:
        p.error("--max-concurrent must be a positive integer")
    if args.mode in ("pair", "confirm") and args.max_concurrent == 1:
        p.error(f"{args.mode} requires two simultaneous jobs")
    if args.device == "cpu" and args.mode in ("helper", "pair"):
        p.error("Use mps or cuda:0 as the primary device with a CPU helper")

    base = sha256(fresh.SCRIPT.read_bytes()).hexdigest()
    revision = sha256(base.encode("ascii") + Path(fresh.__file__).read_bytes() + Path(__file__).read_bytes())
    history = ExperimentHistory(args.history_dir, workload=revision.hexdigest(), max_age_seconds=args.max_age_seconds,
                                cpu_resources=("cpu",) if args.separate_cpu_load else (),
                                separate_cpu_load=args.separate_cpu_load,
                                environment=f"{args.device}/{args.environment}")
    spec = SeriesSpec(tuple(fresh.STEPS), args.device, base)
    primary = {task: (args.device,) for task in fresh.STEPS}
    helper = {"short": ("cpu",)}
    pair = {**primary, **helper}
    if args.mode == "series":
        report = history.run_series(spec, open_series)
    elif args.mode in ("inspect", "auto", "confirm"):
        jobs = {task: [RunEstimate(group)] for task, group in primary.items()}
        overlaps = []
        if args.device != "cpu":
            jobs["short"].append(RunEstimate(("cpu",)))
            overlaps.append(pair)
        plan = history.plan(jobs, series=spec, inspect_batches=overlaps, max_concurrent=args.max_concurrent,
                            diagnose=True, payback=payback, reuse_batches=overlaps if args.reuse_pair else None)
        summary = _summary(plan, args.device)
        if args.reuse_pair:
            summary["confirmation"] = batch_confirmation(plan, pair)
        print(json.dumps(summary, allow_nan=False), flush=True)
        if args.mode == "inspect":
            return
        if args.mode == "auto" and not plan["selected"]:
            p.error("No qualified plan. Use --mode inspect to check missing timings or choose a fixed mode.")
        try:
            if args.mode == "confirm":
                report = history.confirm_batch(plan, pair, fresh.train)
            else:
                report = history.execute(plan, fresh.train, open_series=open_series, max_workers=args.max_concurrent)
        except ValueError as exc:
            p.error(str(exc))
    else:
        placements = {"primary": primary, "helper": helper, "pair": pair}
        report = history.run(placements[args.mode], fresh.train, explain=True)
    print(json.dumps(report, allow_nan=False))
    if not report["quality_ok"]:
        raise SystemExit("Experiment failed. Inspect the execution report before resubmitting.")


if __name__ == "__main__":
    main()
