"""Learn costs from actual Transformer jobs. No model or dataset download.

python examples/experiment_history.py --mode inspect
python examples/experiment_history.py --mode primary
python examples/experiment_history.py --mode auto
python examples/experiment_history.py --device mps --mode inspect --reuse-pair
python examples/experiment_history.py --device mps --mode confirm --reuse-pair

Install forest-p[load] for CPU sampling. Add --check-cpu-load to both commands
to record only light-load timings. Use --separate-cpu-load to learn timings
for all devices separately under clear and busy CPU conditions. Run primary
in the current condition before auto. Keep the same environment name.
For a CPU helper, pair timings normally require matching solo timings.
With --reuse-pair, two stable, overlapping pair runs can qualify the
entire pair on their own. Only submit work you already need.
Inspect the confirmation field first. When one more observation is
needed, confirm runs the short job on CPU and the standard job on MPS
or CUDA together once, even if another plan qualifies. A null confirmation
means the pair cannot be confirmed. Auto never submits a confirmation.
Confirm cannot be combined with --fallback.

Use --sample-between-batches to check CPU load between serial jobs too.
This implies --separate-cpu-load and uses a separate history. Keep the
flag for inspect, manual runs and auto. A partial history saves only the
batches with matching clear or busy readings on both sides.

With --separate-cpu-load, auto reports the forecast source and minimum
sample count. A limited forecast has no range. With two or more samples
per batch, low and high seconds sum the observed minima and maxima.
Future runs may take longer or finish sooner.

inspect prints a snapshot even before the first job. It never launches
training. A row's example_mode identifies a matching task you may already
intend to run. It is not an instruction to submit additional jobs.

Use --fallback primary to allow serial work on the primary device when
auto has no qualified plan. Use --fallback pair to allow the short job
on CPU alongside the standard job on the accelerator. With separate CPU
load histories, --fallback adaptive offers both assignments. Inspect the
same options first to see the suggested fallback and its reason.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from forest_p.experiments import ExperimentHistory, RunEstimate, batch_confirmation


SCRIPT = Path(__file__).with_name("train_transformer.py")
STEPS = {"short": 3, "standard": 5}
TARGET = 2.0


def example_mode(row, device):
    if row.get("mode") == "run_series":
        return "series"
    if len(row["assignments"]) > 1:
        return "pair"
    if device != "cpu" and row["assignments"].get("short") == ["cpu"]:
        return "helper"
    return "primary"


def diagnostics(plan, device):
    info = plan["history"]["diagnostics"]
    # Annotate copies. Mutating any part of the original plan invalidates its seal.
    return dict(info, measurements=[dict(r, example_mode=example_mode(r, device))
                                    for r in info["measurements"]])


def age_seconds(text):
    value = float(text)
    if not 0 < value < 1.e20:
        raise argparse.ArgumentTypeError("Use a positive finite validity period below 1e20 seconds")
    return value


def add_pair_option(parser):
    parser.add_argument("--reuse-pair", action="store_true",
                        help="Price a full pair from two stable timings. Use --mode confirm to request "
                             "the second timing explicitly.")


def check_pair_option(parser, args):
    if args.mode == "confirm" and not args.reuse_pair:
        parser.error("--mode confirm requires --reuse-pair")
    if args.reuse_pair and (args.mode not in ("inspect", "auto", "confirm") or args.device == "cpu"):
        parser.error("--reuse-pair requires inspect, auto or confirm mode and an MPS or CUDA primary device")


def train(task, resources, attempt):
    device, = resources
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--device", device, "--steps", str(STEPS[task])],
                            env=dict(os.environ, OMP_NUM_THREADS="1"), stdout=subprocess.PIPE,
                            text=True, check=True)
    metrics = json.loads(result.stdout)
    passed = (metrics["devices"] == [device] and metrics["steps"] == STEPS[task]
              and math.isfinite(metrics["loss"]) and 0 <= metrics["validation"] <= TARGET)
    return dict(quality_ok=passed, metrics=metrics)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=("cpu", "mps", "cuda:0"), default="cpu", help="Primary device.")
    p.add_argument("--mode", choices=("inspect", "primary", "helper", "pair", "auto", "confirm"), default="primary")
    p.add_argument("--fallback", choices=("primary", "pair", "adaptive"),
                   help="Allow a fallback in inspect or auto when no plan qualifies.")
    p.add_argument("--history-dir", type=Path, default=Path(".training/copy-history"))
    p.add_argument("--max-age-seconds", type=age_seconds, default=3600., help="History validity in seconds.")
    p.add_argument("--environment", default="local", help="Change when hardware or other costs change.")
    p.add_argument("--check-cpu-load", action="store_true",
                   help="Reuse CPU timings only after checking current load with forest-p[load].")
    p.add_argument("--separate-cpu-load", action="store_true",
                   help="Keep separate clear and busy timings for all devices. Implies --check-cpu-load.")
    p.add_argument("--sample-between-batches", action="store_true",
                   help="Check CPU load between serial jobs. Implies --separate-cpu-load.")
    add_pair_option(p)
    args = p.parse_args(argv)
    check_pair_option(p, args)
    separate_load = args.separate_cpu_load or args.sample_between_batches
    if args.fallback and args.mode not in ("inspect", "auto"):
        p.error("--fallback requires --mode inspect or --mode auto")
    if args.device == "cpu" and (args.mode in ("helper", "pair") or args.fallback in ("pair", "adaptive")):
        p.error("Use mps or cuda:0 as the primary device with a CPU helper")
    if args.fallback == "adaptive" and not separate_load:
        p.error("--fallback adaptive requires --separate-cpu-load or --sample-between-batches")

    # A workload revision identifies data, budgets, model and acceptance criteria.
    revision = sha256(SCRIPT.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    check_load = args.check_cpu_load or separate_load
    history = ExperimentHistory(args.history_dir, workload=revision, environment=f"{args.device}/{args.environment}",
                                max_age_seconds=args.max_age_seconds,
                                cpu_resources=("cpu",) if check_load else (),
                                separate_cpu_load=separate_load, sample_between_batches=args.sample_between_batches)
    primary = {task: (args.device,) for task in STEPS}
    helper = {"short": ("cpu",)}
    pair = {**primary, **helper}
    if args.mode in ("inspect", "auto", "confirm"):
        jobs = {task: [RunEstimate(group)] for task, group in primary.items()}
        overlaps = []
        if args.device != "cpu":
            jobs["short"].append(RunEstimate(("cpu",)))
            overlaps.append(pair)
        choices = None
        if args.fallback:
            choices = {"primary": primary, "pair": pair}
            if args.fallback != "adaptive":
                choices = {args.fallback: choices[args.fallback]}
        plan = history.plan(jobs, inspect_batches=overlaps, fallbacks=choices, diagnose=True,
                            reuse_batches=overlaps if args.reuse_pair else None)
        load = plan["history"].get("cpu_load")
        summary = dict(selected=plan["selected"], reason=plan["reason"],
                       observations=plan["history"]["observations"],
                       history_status=plan["history"]["status"], coverage=[], diagnostics=diagnostics(plan, args.device))
        for row in plan["history"]["coverage"]:
            summary["coverage"].append(dict(row, example_mode=example_mode(row, args.device)))
        summary["predicted_s"] = (plan["plans"][plan["selected"]]["makespan_seconds"]
                                  if plan["selected"] else None)
        if "forecast" in plan["history"]:
            summary["forecast"] = plan["history"]["forecast"]
        if load is not None:
            summary["cpu_load"] = load
        if args.fallback:
            summary["fallback"] = plan["history"]["fallback"]
        if args.reuse_pair:
            summary["confirmation"] = batch_confirmation(plan, pair)
        print(json.dumps(summary, allow_nan=False), flush=True)
        if args.mode == "inspect":
            return
        if args.sample_between_batches:
            flag = " --sample-between-batches"
        elif separate_load:
            flag = " --separate-cpu-load"
        else:
            flag = " --check-cpu-load" if check_load else ""
        if args.reuse_pair:
            flag += " --reuse-pair"
        if args.mode == "auto" and not plan["selected"] and not (args.fallback and summary["fallback"]["suggested"]):
            if summary["diagnostics"]["state"] == "clock_conflict":
                p.error("Conflicting history timestamps. Check the system clock before reusing timings.")
            if args.reuse_pair and not args.fallback:
                p.error(f"No qualified plan. Check --mode inspect{flag} with the same device and history. "
                        "No extra jobs were launched.")
            if args.fallback:
                p.error(f"No qualified plan or fallback ({summary['fallback']['reason']}). "
                        f"Review --mode inspect{flag} --fallback {args.fallback} with the same device and environment.")
            status = load["status"] if load else None
            if status in ("uncertain", "unavailable") or (status == "busy" and not separate_load):
                advice = "Check forest-p[load] and CPU counters. " if status == "unavailable" else ""
                required = "clear or busy" if separate_load else "clear"
                p.error(f"No qualified plan with CPU load {status}. {advice}Retry with a {required} reading "
                        f"or run --mode primary{flag} to choose the device explicitly.")
            condition = f" under {status} CPU load" if load else ""
            p.error(f"No qualified plan. Run --mode primary{flag} in the same environment{condition} first.")
        try:
            if args.mode == "confirm":
                report = history.confirm_batch(plan, pair, train)
            else:
                execute = history.execute if plan["selected"] else history.execute_fallback
                report = execute(plan, train)
        except ValueError as exc:
            if args.fallback:
                flag += f" --fallback {args.fallback}"
            mode = "inspect" if args.mode == "confirm" else "auto"
            p.error(f"{exc} Rerun --mode {mode}{flag} with the same device and environment to replan.")
    else:
        assignments = {"primary": primary, "helper": helper, "pair": pair}
        report = history.run(assignments[args.mode], train, explain=True)
    print(json.dumps(report, allow_nan=False))
    if not report["quality_ok"]:
        raise SystemExit("One or more experiments failed. Inspect task results.")


if __name__ == "__main__":
    main()
