"""Train a native copy Transformer or an optional random GPT-2 on cyclic token sequences.

python examples/train_transformer.py --device cpu
python examples/train_transformer.py --device cpu --steps 5 --timing-window-steps 2
python examples/train_transformer.py --device cpu --steps 8 --sequence-cycle 4,4,4,12
python examples/train_transformer.py --cluster --preview-devices --steps 192 --sequence-cycle 4,4,4,12
python examples/train_transformer.py --cluster --steps 64 --cache-dir .training/transformer
python examples/train_transformer.py --cluster --steps 64 --cache-dir .training/transformer --explain-selection
python examples/train_transformer.py --cluster --fixed-device cpu --inline-single --steps 64 --trace-startup
python examples/train_transformer.py --cluster --local-single-trials --local-trial-order cpu_first --selection-target-seconds 2 --steps 192 --trace-startup
python examples/train_transformer.py --model gpt2 --cluster --local-single-trials --local-trial-order cpu_first --selection-target-seconds 2 --steps 192 --trace-startup
python examples/train_transformer.py --cluster --preview-devices --steps 64 --cache-dir .training/transformer --expected-runs 4

On a host with multiple devices, run the first command below twice to record
two complete calibrations. Then allow reuse at a different training budget
without spending time on new probes.

python examples/train_transformer.py --cluster --steps 8 --history-dir .training/copy-selection --calibrate
python examples/train_transformer.py --cluster --steps 64 --history-dir .training/copy-selection --reuse-calibrations --probe-budget-seconds 0
"""

from time import perf_counter

_SCRIPT_START = perf_counter()

import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from forest_p.cluster import AutoDevices, launch
from forest_p.training import Checkpoints, TrainingJob


_IMPORTED = perf_counter()
BATCH_SIZE = 7
GPT_BATCH = 16
GPT_LENGTH = 128


def build_model():
    return torch.nn.Transformer(d_model=16, nhead=2, num_encoder_layers=1,
                                num_decoder_layers=1, dim_feedforward=32,
                                dropout=0., batch_first=True)


def build_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=.05, momentum=.9)


def batch(step, start, stop, device, *, sequence_cycle=()):
    # In a dataset-backed job, index the same global list of row IDs on every rank.
    generator = torch.Generator().manual_seed(5200 + step)
    length = sequence_cycle[step % len(sequence_cycle)] if sequence_cycle else 6
    rows = torch.randn(BATCH_SIZE, length, 16, generator=generator)
    return rows[start:stop].to(device)


def loss(model, source):
    positions = torch.eye(source.size(1), 16, device=source.device).expand(len(source), -1, -1)
    return torch.nn.functional.mse_loss(model(source, positions), source)


def validate(model):
    inputs = batch(-1, 0, BATCH_SIZE, next(model.parameters()).device)
    return float(loss(model, inputs))


def _gpt_model():
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(vocab_size=128, n_positions=GPT_LENGTH, n_embd=256, n_layer=3, n_head=4,
                     attn_pdrop=0., resid_pdrop=0., embd_pdrop=0., bos_token_id=0, eos_token_id=1,
                     use_cache=False)
    return GPT2LMHeadModel(cfg).float().train()


def _gpt_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=.02, momentum=.9)


def _gpt_batch(step, start, stop, device, *, sequence_cycle=()):
    generator = torch.Generator().manual_seed(8801 + step)
    offsets = torch.randint(128, (GPT_BATCH, 1), generator=generator)
    length = sequence_cycle[step % len(sequence_cycle)] if sequence_cycle else GPT_LENGTH
    return {"input_ids": ((offsets[start:stop] + torch.arange(length)) % 128).to(device)}


def _gpt_validate(model):
    from forest_p.hf import causal_lm_loss

    data = _gpt_batch(-1, 0, GPT_BATCH, next(model.parameters()).device)
    total, count = causal_lm_loss(model, data)
    return (total / count).item()


def _cycle_suffix(cycle):
    # Each validated length fits in one byte. Hash the entire ordered cycle,
    # even when the current job only reaches a prefix of it.
    return "-cycle-" + sha256(bytes(cycle)).hexdigest() if cycle else ""


def _make_job(args):
    gpt = args.model == "gpt2"
    identity = "gpt2-cyclic-v1" if gpt else "transformer-copy-v1"
    cycle = getattr(args, "sequence_cycle", ())
    make_batch = _gpt_batch if gpt else batch
    if cycle:
        # Bind training and trial batches only. Validation keeps its fixed length.
        make_batch = partial(make_batch, sequence_cycle=cycle)
        identity += _cycle_suffix(cycle)
    checkpoints = (Checkpoints(args.checkpoint_dir, identity, interval=2, resume=args.resume)
                   if args.checkpoint_dir else None)
    options = dict(steps=args.steps, seed=args.seed, dynamic=checkpoints is None,
                   checkpoints=checkpoints, timing_window_steps=args.timing_window_steps)
    if gpt:
        from forest_p.hf import causal_lm_loss
        if not args.preview_devices:
            # Charge Transformers imports once to the launcher, not just the
            # first candidate. Preview never imports or initializes a model.
            from transformers import GPT2Config, GPT2LMHeadModel  # noqa: F401
        return TrainingJob(_gpt_model, _gpt_optimizer, make_batch, causal_lm_loss,
                           batch_size=GPT_BATCH, normalization="tokens", validate=_gpt_validate, **options)
    return TrainingJob(build_model, build_optimizer, make_batch, loss, validate=validate,
                       batch_size=BATCH_SIZE, microbatch_size=2, **options)


def _metrics(result):
    report = result.report
    metrics = dict(devices=report["devices"], steps=report["optimizer_steps"],
                   resumed_from_step=report.get("resumed_from_step"),
                   loss=report["history"][-1]["loss"], validation=result.validation)
    if "timing_windows" in report:
        metrics["timing_windows"] = report["timing_windows"]
    if report.get("normalization") == "tokens":
        metrics.update(valid_tokens=report["valid_tokens"], initial_loss=report["history"][0]["loss"],
                       trainable=sum(p.numel() for p in result.model.parameters() if p.requires_grad))
    return metrics


def _report_cycle(metrics, plan, sequence_cycle):
    if sequence_cycle:
        metrics["sequence_cycle"] = list(sequence_cycle)
    if "step_cycle" in plan:
        metrics["step_cycle"] = plan["step_cycle"]


def _show_metrics(metrics, selection, sequence_cycle=()):
    metrics["selection"] = selection.get("source")
    plan = selection.get("plan", {})
    _report_cycle(metrics, plan, sequence_cycle)
    if metrics["selection"] == "checkpoint":
        metrics.update(selection_reason=selection["reason"], probe_steps=plan["probe_steps"],
                       completed_candidates=plan["completed_candidates"],
                       completed_steps=selection["steps"] - metrics["resumed_from_step"])
    if "probe_payback" in plan:
        metrics["selection_reason"] = selection.get("reason")
        for key in ("probe_payback", "cost_source", "cost_prior", "probe_cost_seconds", "saving_per_run_seconds",
                    "effective_runs", "skip_reason"):
            if plan.get(key) is not None:
                metrics[key] = plan[key]
    if "accelerator_primary" in plan or "probe_window_steps" in plan or "local_single_trials" in plan:
        for key in ("accelerator_primary", "probe_window_steps", "local_single_trials", "candidate_count", "pruned_candidates",
                    "completed_candidates", "probe_steps", "skip_reason"):
            if plan.get(key) is not None:
                metrics[key] = plan[key]
    if plan.get("budget_seconds") or "probe_timing" in plan or "budget_guard" in plan:
        for field in ("probe_timing", "budget_guard", "probe_history", "probe_forecast_tolerance_seconds", "skip_reason"):
            if plan.get(field) is not None:
                metrics[field] = plan[field]
    reuse = plan.get("profile_reuse")
    if reuse is not None:
        metrics.update(selection_reason=selection.get("reason"), profile_reuse=reuse)
    if selection.get("cpu_load") is not None:
        metrics.update(selection_reason=selection.get("reason"), cpu_load=selection["cpu_load"])
    if isinstance(selection.get("history_write"), dict):
        metrics["history_write"] = selection["history_write"]
    if "target" in plan:
        metrics["selection_reason"] = selection.get("reason")
        metrics["selection_target"] = plan["target"]
    if "local_budget" in plan:
        metrics["local_budget"] = plan["local_budget"]
    if "local_fallback" in plan:
        metrics["local_fallback"] = plan["local_fallback"]
        metrics["selection_reason"] = selection.get("reason")
    if "challenge_ranks" in plan:
        metrics["challenge_ranks"] = plan["challenge_ranks"]
    for field in ("probe_cutoff", "partial_probe"):
        if field in plan:
            metrics[field] = plan[field]
    if "explanation" in selection:
        metrics["selection_explanation"] = selection["explanation"]
        if "candidate_count" in plan:
            metrics["trial_plan"] = {key: plan[key] for key in (
                "candidate_count", "pruned_candidates", "probe_steps", "completed_candidates",
                "budget_seconds", "overrun_seconds", "local_single_trials", "local_trial_order") if key in plan}
    print(json.dumps(metrics, allow_nan=False))


def show(result, sequence_cycle=()):
    _show_metrics(_metrics(result), result.report.get("device_selection", {}), sequence_cycle)


def _traced_run(job, parent_pid, *, ctx=None, device=None):
    started = perf_counter()
    result = job.run(ctx) if ctx is not None else job.run(device=device)
    finished = perf_counter()
    same = os.getpid() == parent_pid
    metrics = _metrics(result)
    metrics["startup"] = dict(execution="direct" if ctx is None else "inline" if same else "spawn",
                              worker_start=started, worker_end=finished, seed=job.seed,
                              worker_import_s=0. if same else _IMPORTED - _SCRIPT_START,
                              threads=torch.get_num_threads())
    if "validation_seconds" in result.report:
        metrics["startup"]["validation_s"] = result.report["validation_seconds"]
    return metrics


def _finish_trace(metrics, started):
    metrics["startup"].update(script_start=_SCRIPT_START, imports_end=_IMPORTED,
                              launch_start=started, launcher_end=perf_counter())


def worker(ctx, job, metrics_path=None, trace_pid=None, *, sequence_cycle=()):
    if trace_pid is not None and ctx.rank == 0:
        metrics = _traced_run(job, trace_pid, ctx=ctx)
        metrics_path.write_text(json.dumps(metrics, allow_nan=False), encoding="utf-8")
        return
    result = job.run(ctx)
    if ctx.rank == 0:
        if metrics_path is None:
            show(result, sequence_cycle)
        else:
            metrics_path.write_text(json.dumps(_metrics(result), allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("copy", "gpt2"), default="copy",
                        help="Native copy task or synthetic next-token prediction with forest-p[hf].")
    parser.add_argument("--sequence-cycle", metavar="L1,L2,...",
                        help="Repeat training lengths by global step (copy 2-16, GPT-2 2-128). "
                             "Validation stays at 6 or 128 respectively.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--device", default="auto")
    target.add_argument("--cluster", action="store_true", help="Select devices on this host using AutoDevices.")
    parser.add_argument("--inline-single", action="store_true",
                        help="Run a sole local winner in this process. Probes spawn by default.")
    parser.add_argument("--local-single-trials", action="store_true",
                        help="Only compare single devices on this host. Run trials and training in this process.")
    parser.add_argument("--local-trial-order", choices=("registered", "cpu_first", "challenge"),
                        help="With two devices, challenge tries only the alternative to the fallback "
                             "and requires a selection target.")
    parser.add_argument("--guard-challenge-target", action="store_true",
                        help="Check remaining target time, any worker floor and probe reserve before a challenge.")
    parser.add_argument("--challenge-cutoff", choices=("off", "elapsed", "bound"),
                        help="Check a challenge after synchronized updates. Use bound to also test the "
                             "lowest possible projection given the completed samples.")
    parser.add_argument("--local-fallback", metavar="auto|interval|DEVICE",
                        help="Use recent manual controls as the local budget fallback. interval compares "
                             "the slowest winner against the fastest rival and checks subsequent slowdowns. "
                             "A device name also gives a cold preference if eligible and uncontradicted.")
    parser.add_argument("--selection-target-seconds", type=float,
                        help="Stop local trials early if the estimated selection and worker time fits this target. "
                             "Includes the selection explanation when training.")
    parser.add_argument("--target-include-startup", action="store_true",
                        help="Start the target clock at script entry, before framework imports.")
    parser.add_argument("--local-budget-history", action="store_true",
                        help="Use per-device probe costs and past warm worker durations from --history-dir.")
    parser.add_argument("--local-probe-reserve", action="append", metavar="DEVICE=SECONDS",
                        help="Allow this much time for a particular device during guarded local trials. Repeatable.")
    parser.add_argument("--max-candidates", type=int,
                        help="Limit the cluster shortlist while retaining every eligible single device.")
    parser.add_argument("--fixed-device", help="Use the cluster entry point with a fixed cpu, mps or cuda:N worker.")
    parser.add_argument("--seed", type=int, default=120, help="Model seed. The copy data stays fixed.")
    parser.add_argument("--trace-startup", action="store_true",
                        help="Report local process timings and the actual worker mode. Enables timing windows "
                             "and, for cluster training, the selection explanation.")
    reporting = parser.add_mutually_exclusive_group()
    reporting.add_argument("--preview-devices", action="store_true",
                           help="Print the cluster selection plan as JSON and exit before probing or training.")
    reporting.add_argument("--explain-selection", action="store_true",
                           help="Include the device decision and timing evidence in the final cluster results.")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--timing-window-steps", type=int, metavar="N",
                        help="Report elapsed training time and sample counts every N new batches. "
                             "Synchronizes rank zero's device and isolates timing history by N.")
    parser.add_argument("--cache-dir")
    parser.add_argument("--expected-runs", type=int,
                        help="Count this run and planned repeats. Only amortize probes across runs with "
                             "--cache-dir and without --require-calibration-agreement.")
    parser.add_argument("--history-dir", help="Record local selection and training times for this workload.")
    parser.add_argument("--max-age-seconds", type=float,
                        help="Ignore cached timings and history older than this many seconds (default 3600).")
    parser.add_argument("--check-cpu-load", action="store_true",
                        help="Check CPU load during cluster device selection using forest-p[load].")
    parser.add_argument("--accelerator-primary", action="store_true",
                        help="Require an accelerator as rank zero. CPU helpers remain eligible.")
    parser.add_argument("--probe-repeats", type=int, help="Actual updates after the cold probe step (default 3).")
    parser.add_argument("--probe-window-steps", type=int,
                        help="Sync the outer probe after this many consecutive warm updates (default 1).")
    parser.add_argument("--probe-budget-seconds", type=float,
                        help="Soft limit checked between trials. Zero prevents new calibration.")
    parser.add_argument("--probe-payback", choices=("optimistic", "median", "eligible", "robust", "observed"),
                        help="Estimate whether to start new probes from past complete calibrations. "
                             "Median, eligible, robust and observed require --history-dir. Eligible applies the selection "
                             "criteria. Robust discounts uncertain savings and needs a majority. Observed caps unverified extrapolation. "
                             "Use --explain-selection to record training loops. Default is optimistic.")
    parser.add_argument("--guard-probe-budget", action="store_true",
                        help="Estimate remaining cost from current trials and, with --history-dir, check past cost before starting.")
    parser.add_argument("--probe-forecast-tolerance-seconds", type=float,
                        help="Allow this much forecast error with --guard-probe-budget (default 0, at most the budget). "
                             "The elapsed-time cutoff stays unchanged.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-calibrations", action="store_true",
                      help="Rescore at least two complete calibrations from --history-dir.")
    mode.add_argument("--calibrate", action="store_true",
                      help="Probe even short jobs on a cache miss. Reusable history requires more steps than repeats.")
    parser.add_argument("--require-calibration-agreement", action="store_true",
                        help="Check a cached choice against repeated calibrations from --history-dir. "
                             "Without a cached choice, rescore those calibrations directly.")
    parser.add_argument("--checkpoint-dir", help="Save snapshots for the selected deterministic example.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue up to --steps total batches. With --cluster, keep the saved devices and skip probes.")
    args = parser.parse_args()
    if args.sequence_cycle is not None:
        limit = GPT_LENGTH if args.model == "gpt2" else 16
        lengths = [value.strip() for value in args.sequence_cycle.split(",")]
        if any(not re.fullmatch(r"[0-9]{1,3}", value) or not 2 <= int(value) <= limit for value in lengths):
            parser.error(f"--sequence-cycle requires comma-separated integer lengths from 2 to {limit}")
        args.sequence_cycle = tuple(map(int, lengths))
    else:
        args.sequence_cycle = ()
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.trace_startup:
        if args.preview_devices:
            parser.error("--trace-startup requires a real job, not --preview-devices")
        if args.timing_window_steps is None:
            args.timing_window_steps = args.steps
        if args.cluster:
            args.explain_selection = True
    if args.timing_window_steps is not None and args.timing_window_steps < 1:
        parser.error("--timing-window-steps must be a positive integer")
    if not args.cluster:
        for option in ("cache_dir", "history_dir", "max_age_seconds", "probe_budget_seconds", "calibrate",
                       "reuse_calibrations", "require_calibration_agreement", "check_cpu_load", "guard_probe_budget",
                       "probe_forecast_tolerance_seconds", "accelerator_primary", "probe_repeats", "probe_window_steps",
                       "probe_payback", "preview_devices", "explain_selection", "expected_runs",
                       "inline_single", "local_single_trials", "local_trial_order", "selection_target_seconds",
                       "target_include_startup", "local_budget_history", "local_probe_reserve", "local_fallback",
                       "guard_challenge_target", "challenge_cutoff",
                       "max_candidates", "fixed_device"):
            value = getattr(args, option)
            if value is not None and value is not False:
                parser.error(f"--{option.replace('_', '-')} requires --cluster")
    if (args.local_trial_order is not None or args.selection_target_seconds is not None) and not args.local_single_trials:
        parser.error("--local-trial-order and --selection-target-seconds require --local-single-trials")
    if args.local_fallback is not None:
        if not args.local_single_trials:
            parser.error("--local-fallback requires --local-single-trials")
        if not re.fullmatch(r"auto|interval|cpu|mps|cuda:(?:0|[1-9][0-9]*)", args.local_fallback):
            parser.error("--local-fallback must be auto, interval, cpu, mps or cuda:N")
    if args.selection_target_seconds is not None and not 0 < args.selection_target_seconds < 1e20:
        parser.error("--selection-target-seconds must be positive and finite")
    if args.local_trial_order == "challenge" and (args.selection_target_seconds is None or args.calibrate):
        parser.error("challenge requires --selection-target-seconds and conflicts with --calibrate")
    if args.guard_challenge_target and args.local_trial_order != "challenge":
        parser.error("--guard-challenge-target requires --local-trial-order challenge")
    if args.challenge_cutoff not in (None, "off") and args.local_trial_order != "challenge":
        parser.error("--challenge-cutoff requires --local-trial-order challenge")
    if args.target_include_startup and args.selection_target_seconds is None:
        parser.error("--target-include-startup requires --selection-target-seconds")
    if args.local_budget_history and (not args.history_dir or not args.local_single_trials
                                      or not (args.guard_probe_budget or args.selection_target_seconds)):
        parser.error("--local-budget-history requires --local-single-trials, --history-dir and a guard or target")
    reserves = {}
    for entry in args.local_probe_reserve or ():
        if not args.local_single_trials or not (args.guard_probe_budget or args.guard_challenge_target):
            parser.error("--local-probe-reserve requires --local-single-trials and a budget or challenge guard")
        device, _, value = entry.partition("=")
        try:
            seconds = float(value)
        except ValueError:
            parser.error("--local-probe-reserve must use DEVICE=SECONDS")
        if (device in reserves or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", device)
                or not 0 < seconds < 1e20):
            parser.error("--local-probe-reserve requires a unique device and positive finite seconds")
        reserves[device] = seconds
    if (args.selection_target_seconds is not None or args.local_budget_history or reserves) and not args.preview_devices:
        args.explain_selection = True
    if args.max_candidates is not None and args.max_candidates < 2:
        parser.error("--max-candidates must be at least two")
    if args.fixed_device is not None:
        if not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", args.fixed_device):
            parser.error("--fixed-device must be cpu, mps or cuda:N")
        if (args.accelerator_primary or args.calibrate or args.reuse_calibrations
                or args.require_calibration_agreement or args.resume or args.probe_payback):
            parser.error("--fixed-device conflicts with automatic selection or checkpoint resume")
    if args.expected_runs is not None and not 1 <= args.expected_runs <= 2**31 - 1:
        parser.error("--expected-runs must be a positive integer up to 2147483647")
    repeats = 3 if args.probe_repeats is None else args.probe_repeats
    width = 1 if args.probe_window_steps is None else args.probe_window_steps
    if args.sequence_cycle and width > 1:
        parser.error("--sequence-cycle cannot be combined with --probe-window-steps above 1")
    if not 3 <= repeats <= 100:
        parser.error("--probe-repeats must be between 3 and 100")
    if width < 1 or repeats % width or repeats // width < 3:
        parser.error("--probe-window-steps must divide --probe-repeats into at least three full windows")
    if args.history_dir is not None and not args.history_dir.strip():
        parser.error("--history-dir requires a nonempty directory")
    if args.max_age_seconds is not None:
        if not 0 < args.max_age_seconds < 1e20:
            parser.error("--max-age-seconds must be finite, positive and below 1e20")
        if not (args.history_dir or (args.cache_dir or "").strip()):
            parser.error("--max-age-seconds requires --history-dir or --cache-dir")
    if args.probe_payback in ("median", "eligible", "robust", "observed") and not args.history_dir:
        parser.error(f"--probe-payback {args.probe_payback} requires --history-dir")
    if args.reuse_calibrations and not args.history_dir:
        parser.error("--reuse-calibrations requires --history-dir")
    if args.require_calibration_agreement and not args.history_dir:
        parser.error("--require-calibration-agreement requires --history-dir")
    if args.require_calibration_agreement and args.calibrate:
        parser.error("--require-calibration-agreement cannot be combined with --calibrate")
    if args.probe_budget_seconds is not None and not 0 <= args.probe_budget_seconds < 1e20:
        parser.error("--probe-budget-seconds must be finite and in [0, 1e20)")
    if args.guard_probe_budget and args.probe_budget_seconds is None:
        parser.error("--guard-probe-budget requires --probe-budget-seconds")
    tolerance = args.probe_forecast_tolerance_seconds
    if tolerance is not None and not 0 <= tolerance < 1e20:
        parser.error("--probe-forecast-tolerance-seconds must be finite and nonnegative")
    if tolerance and not args.guard_probe_budget:
        parser.error("Positive --probe-forecast-tolerance-seconds requires --guard-probe-budget")
    if tolerance and tolerance > args.probe_budget_seconds:
        parser.error("--probe-forecast-tolerance-seconds must not exceed --probe-budget-seconds")
    if args.calibrate and args.probe_budget_seconds == 0:
        parser.error("--calibrate cannot be combined with a zero probe budget")
    if args.resume and not args.checkpoint_dir:
        parser.error("--resume requires --checkpoint-dir")
    job = _make_job(args)
    if args.cluster:
        guard = {"guard_probe_budget": True} if args.guard_probe_budget else {}
        if args.inline_single or args.local_single_trials:
            guard["inline_single"] = True
        if args.local_single_trials:
            guard["local_single_trials"] = True
        if args.local_trial_order is not None:
            guard["local_trial_order"] = args.local_trial_order
        if args.guard_challenge_target:
            guard["guard_challenge_target"] = True
        if args.challenge_cutoff is not None:
            guard["challenge_cutoff"] = args.challenge_cutoff
        if args.local_fallback is not None:
            guard["local_fallback"] = args.local_fallback
        if args.selection_target_seconds is not None:
            guard["selection_target_seconds"] = args.selection_target_seconds
        if args.target_include_startup:
            guard["target_start_time"] = _SCRIPT_START
        if args.local_budget_history:
            guard["local_budget_history"] = True
        if reserves:
            guard["local_probe_reserves"] = tuple(reserves.items())
        if args.max_candidates is not None:
            guard["max_candidates"] = args.max_candidates
        if args.fixed_device is not None:
            guard["fixed_devices"] = (args.fixed_device,)
        if tolerance:
            guard["probe_forecast_tolerance_seconds"] = tolerance
        if args.accelerator_primary:
            guard["accelerator_primary"] = True
        if args.explain_selection:
            guard["explain_selection"] = True
        if args.expected_runs is not None:
            guard["expected_runs"] = args.expected_runs
        if args.max_age_seconds is not None:
            guard["max_age_seconds"] = args.max_age_seconds
        if args.probe_payback in ("median", "eligible", "robust", "observed"):
            guard["probe_payback"] = args.probe_payback
        if args.probe_repeats is not None:
            guard["repeats"] = repeats
        if width > 1:
            guard["probe_window_steps"] = width
        workload = (f"gpt2-cyclic-v1-3x256-l128-fp32-sgd-b16-dynamic-{job.dynamic}"
                    if args.model == "gpt2" else f"copy-v1-fp32-sgd-b7-m2-dynamic-{job.dynamic}")
        if args.timing_window_steps is not None:
            workload += f"-timing-{args.timing_window_steps}"
        if args.sequence_cycle:
            guard["step_cycle"] = args.sequence_cycle
            workload += _cycle_suffix(args.sequence_cycle)
        policy = AutoDevices(job.probe, steps=job.steps, workload=workload,
                             cache_dir=args.cache_dir, history_dir=args.history_dir,
                             check_cpu_load=args.check_cpu_load,
                             require_calibration_agreement=args.require_calibration_agreement,
                             reuse_calibrations=args.reuse_calibrations, probe_budget_seconds=args.probe_budget_seconds,
                             max_probe_fraction=None if args.calibrate else .25, **guard)
        if args.preview_devices:
            from forest_p.cluster import preview_devices

            preview = preview_devices(policy)
            _report_cycle(preview, preview.get("plan", {}), args.sequence_cycle)
            print(json.dumps(preview, allow_nan=False))
            return
        if args.history_dir or args.explain_selection:
            # Only the launcher sees the final timings, load sample and history write outcome.
            with TemporaryDirectory(prefix="forest-p-copy-") as folder:
                path = Path(folder) / "metrics.json"
                worker_args = (job, path)
                if args.trace_startup:
                    worker_args += (os.getpid(),)
                    started = perf_counter()
                membership = launch(worker, prefix="copy", args=worker_args, device_selection=policy)
                metrics = json.loads(path.read_text(encoding="utf-8"))
                if args.trace_startup:
                    _finish_trace(metrics, started)
                    metrics["startup"]["history_key"] = membership.selection.get("history_key")
            _show_metrics(metrics, membership.selection or {}, args.sequence_cycle)
        else:
            entry = partial(worker, sequence_cycle=args.sequence_cycle) if args.sequence_cycle else worker
            launch(entry, prefix="copy", args=(job,), device_selection=policy)
    elif args.trace_startup:
        started = perf_counter()
        metrics = _traced_run(job, os.getpid(), device=args.device)
        _finish_trace(metrics, started)
        _show_metrics(metrics, {}, args.sequence_cycle)
    else:
        show(job.run(device=args.device), args.sequence_cycle)


if __name__ == "__main__":
    main()
