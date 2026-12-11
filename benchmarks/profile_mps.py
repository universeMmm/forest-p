"""Diagnose FP32 TinyDecoder training on MPS.

Stage measurements include host dispatch, device work and a queue drain. Optional
call-level measurements serialize individual operations in a separate pass.
Eager regions span the same logical forward operator's output and input gradients
for both native and fused routes. Their queue drains change the timings seen by
the online learner, so region timings do not identify individual kernel costs or
predict ordinary training throughput.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmarks.devices import metadata, select
from benchmarks.tiny_decoder import WORKLOADS, Corpus, Training, model_source_sha256
from benchmarks.train import CORPUS_SHA, checked_data


def timestamp():
    torch.mps.synchronize()
    return time.perf_counter()


def stages(session):
    """Drain the MPS queue at each boundary. Values include host dispatch and waits."""
    times = [timestamp()]
    session.model.train()
    x, y = session.corpus.batch(session.generator, session.device)
    session.optimizer.zero_grad(set_to_none=True)
    times.append(timestamp())
    with session.autocast():
        logits = session.forward(x)
        times.append(timestamp())
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.reshape(-1))
        times.append(timestamp())
    loss.backward()
    times.append(timestamp())
    session.optimizer.step()
    times.append(timestamp())
    names = ("input_and_zero", "forward", "loss", "backward", "adamw")
    return {name: 1000 * (end - start) for name, start, end in zip(names, times, times[1:])}


@contextmanager
def measure_ffn_blocks(durations, config):
    """Enclose the two linears and intervening GELU derivative in one timed interval."""
    linear = torch.ops.aten.linear_backward.default
    fused_ops = (getattr(torch.ops.forest_p, "mps_gelu_mlp_backward", None),
                 getattr(torch.ops.forest_ffn_half, "backward", None))
    start = None
    in_fused = False

    def measure_linear(x, dy, weight, mask):
        nonlocal start
        if not in_fused and weight.shape == (config.width, config.ffn):
            if start is not None:
                raise RuntimeError("Unexpected overlapping FFN backward regions")
            start = timestamp()
        result = linear(x, dy, weight, mask)
        if not in_fused and weight.shape == (config.ffn, config.width):
            if start is None:
                raise RuntimeError("Cannot identify the beginning of the FFN backward region")
            durations["ffn_backward"].append(1000 * (timestamp() - start))
            start = None
        return result

    def measure_fused(fused):
        def measured(*args, **kwargs):
            nonlocal in_fused
            in_fused = True
            begin = timestamp()
            try:
                result = fused(*args, **kwargs)
                durations["ffn_backward"].append(1000 * (timestamp() - begin))
                return result
            finally:
                in_fused = False
        return measured

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.ops.aten.linear_backward, "default", measure_linear))
        for fused_op in fused_ops:
            if fused_op is not None:
                stack.enter_context(patch.object(fused_op, "default", measure_fused(fused_op.default)))
        yield
    if start is not None or len(durations["ffn_backward"]) != config.layers:
        raise RuntimeError("Inductor's FFN layout changed; inspect its generated backward graph")


@contextmanager
def measure_attention_blocks(durations, config):
    """Time the interval after the output projection VJP and before the QKV VJP."""
    linear = torch.ops.aten.linear_backward.default
    start = None

    def measure_linear(x, dy, weight, mask):
        nonlocal start
        if weight.shape == (3 * config.width, config.width):
            if start is None:
                raise RuntimeError("Missing output projection before an attention QKV backward")
            durations["attention_backward"].append(1000 * (timestamp() - start))
            start = None
        result = linear(x, dy, weight, mask)
        if weight.shape == (config.width, config.width):
            if start is not None:
                raise RuntimeError("Missing QKV projection between attention backward regions")
            start = timestamp()
        return result

    with patch.object(torch.ops.aten.linear_backward, "default", measure_linear):
        yield
    measured = len(durations["attention_backward"])
    if start is not None or measured != config.layers:
        raise RuntimeError(f"Expected {config.layers} complete attention regions, observed {measured}; "
                           "inspect the generated Inductor backward graph")


def backward_calls(session, mode):
    """Time external calls made by the warmed Inductor backward graph in a separate pass."""
    from torch._inductor.select_algorithm import extern_kernels

    durations = defaultdict(list)
    x, y = session.corpus.batch(session.generator, session.device)
    session.optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(session.forward(x).flatten(0, 1), y.reshape(-1))

    def measure(op, name):
        def wrapped(*args, **kwargs):
            # The two FFN, QKV, attention output and head weights have distinct shapes.
            label = f"{name}{tuple(args[2].shape)}" if name == "linear_backward" else name
            start = timestamp()
            output = op(*args, **kwargs)
            durations[label].append(1000 * (timestamp() - start))
            return output
        return wrapped

    with ExitStack() as stack:
        targets = [(torch.ops.aten.linear_backward, "default", "linear_backward"),
                   (extern_kernels, "bmm", "attention_bmm"),
                   (torch.ops.forest_p.mps_residual_rms_norm_backward, "default", "forest_norm_backward")]
        if mode == "attention_blocks":
            stack.enter_context(measure_attention_blocks(durations, session.config))
        elif mode == "ffn_blocks":
            stack.enter_context(measure_ffn_blocks(durations, session.config))
        else:
            for target, attr, name in targets:
                stack.enter_context(patch.object(target, attr, measure(getattr(target, attr), name)))
        loss.backward()
    torch.mps.synchronize()
    session.optimizer.step()
    return {name: {"calls": len(values), "ms": sum(values)} for name, values in durations.items()}


def eager_regions(session):
    """Measure from an output gradient to its input gradient on a separate eager update."""
    import forest_p
    from benchmarks import tiny_decoder

    durations = defaultdict(list)

    def track(name, x, output):
        clock = []

        def begin(grad):
            clock.append(timestamp())

        def end(grad):
            if len(clock) != 1:
                raise RuntimeError(f"Unexpected backward ordering in {name}")
            durations[name].append(1000 * (timestamp() - clock.pop()))

        output.register_hook(begin)
        x.register_hook(end)

    def instrument(fn, name):
        def call(x, *args, **kwargs):
            output = fn(x, *args, **kwargs)
            track(name, x, output)
            return output
        return call

    with ExitStack() as stack:
        for target, attr, name in ((tiny_decoder, "gelu_mlp", "ffn"),
                                   (forest_p, "packed_causal_attention", "causal_attention")):
            stack.enter_context(patch.object(target, attr, instrument(getattr(target, attr), name)))
        for block in session.model.blocks:
            for name in ("qkv", "proj"):
                layer = getattr(block, name)
                stack.enter_context(patch.object(layer, "forward", instrument(layer.forward, name)))
        session.step()
        timestamp()
    if len(durations) != 4 or any(len(values) != session.config.layers for values in durations.values()):
        raise RuntimeError("Incomplete eager backward region measurements")
    return {name: {"calls": len(values), "ms": sum(values)} for name, values in durations.items()}


def optimizer_hooks():
    try:
        automatic = import_module("forest_p._automatic_training")
    except ModuleNotFoundError as exc:
        if exc.name == "forest_p._automatic_training":
            return None  # Archived wheels may predate automatic orchestration.
        raise
    from torch.optim.optimizer import _global_optimizer_post_hooks, _global_optimizer_pre_hooks

    return dict(static_dispatch=automatic.static_dispatch,
                pre=automatic._before_update in _global_optimizer_pre_hooks.values(),
                post=automatic._after_update in _global_optimizer_post_hooks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, default="tiny")
    parser.add_argument("--engine", choices=("eager", "compile"), default="compile")
    parser.add_argument("--variable-length", action="store_true",
                        help="profile the natural speech batches used for the throughput comparison")
    parser.add_argument("--eager-region-steps", type=int, default=0,
                        help="Separate eager updates timing FFN, attention and projections.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", default=1729, type=int)
    parser.add_argument("--steps", default=16, type=int)
    parser.add_argument("--warmup", default=12, type=int)
    parser.add_argument("--backward-call-steps", default=0, type=int,
                        help="Extra steps timing Inductor's individual external calls with queue drains.")
    parser.add_argument("--ffn-block-steps", default=0, type=int,
                        help="Extra steps timing whole FFN backward regions, including the GELU derivative.")
    parser.add_argument("--attention-block-steps", default=0, type=int,
                        help="Extra steps timing attention backward between the output and QKV projections.")
    parser.add_argument("--arm", choices=("both", "off", "on"), default="both",
                        help="Select one arm for a process-wide Metal profiler capture.")
    native_adamw = ("workload", "single", "foreach", "fused")
    parser.add_argument("--adamw", choices=(*native_adamw, "forest-p"), default="workload",
                        help="AdamW implementation for the forest-p arm.")
    parser.add_argument("--native-adamw", choices=native_adamw, default="workload",
                        help="PyTorch AdamW implementation for the native arm.")
    parser.add_argument("--verify-hooks", action="store_true",
                        help="Require active online hooks for on, or fixed dispatch without hooks for off.")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1 or min(args.backward_call_steps, args.ffn_block_steps,
                                                args.attention_block_steps, args.eager_region_steps) < 0:
        parser.error("steps and warmup must be positive and optional profile step counts nonnegative")
    if args.eager_region_steps and (args.arm != "on" or args.engine != "eager"):
        parser.error("--eager-region-steps requires --engine eager --arm on")
    if args.engine == "eager" and any((args.backward_call_steps, args.ffn_block_steps, args.attention_block_steps)):
        parser.error("Inductor call and block profiling requires --engine compile")
    if args.verify_hooks and args.arm == "both":
        parser.error("Hook verification requires a separate process for --arm on or off")
    device, dtype = select("mps", "fp32", require_fast_path=args.arm != "off")
    hooks = optimizer_hooks()
    online = args.arm == "on"
    if args.verify_hooks and hooks != dict(static_dispatch=not online, pre=online, post=online):
        raise RuntimeError(f"Unexpected optimizer hooks for the {args.arm} profile: {hooks}")
    config = WORKLOADS[args.workload]
    text = checked_data(args.data.read_bytes())
    arms = ["off", "on"] if args.arm == "both" else [args.arm]
    if args.variable_length:
        from benchmarks._variable_corpus import VariableCorpus

        updates = (args.warmup + args.steps + args.eager_region_steps + args.backward_call_steps
                   + args.ffn_block_steps + args.attention_block_steps)
        corpora = {arm: VariableCorpus(text, steps=updates, seed=args.seed, config=config) for arm in arms}
    else:
        corpora = dict.fromkeys(arms, Corpus(text, config))
    sessions = {}
    requested = {"on": args.adamw, "off": args.native_adamw}
    for arm in arms:
        # Older workload implementations accepted only their default optimizer.
        options = {} if requested[arm] == "workload" else {"adamw": requested[arm]}
        sessions[arm] = Training(corpora[arm], seed=args.seed, device=device, dtype=dtype,
                                 enabled=arm == "on", compiled=args.engine == "compile", **options)
    for session in sessions.values():
        for _ in range(args.warmup):
            session.step()
        torch.mps.synchronize()

    samples = {arm: [] for arm in arms}
    for i in range(args.steps):
        for arm in arms if i % 2 == 0 else reversed(arms):
            samples[arm].append(stages(sessions[arm]))
    idle = []
    for _ in range(100):
        start = timestamp()
        idle.append(1000 * (timestamp() - start))
    medians = {arm: {name: statistics.median(sample[name] for sample in values)
                     for name in values[0]} for arm, values in samples.items()}
    summary = {"stage_median_ms": medians}
    if args.variable_length:
        summary["stage_share_percent"] = {}
        for arm, values in samples.items():
            totals = {name: sum(row[name] for row in values) for name in values[0]}
            duration = sum(totals.values())
            summary["stage_share_percent"][arm] = {name: ms * 100 / duration for name, ms in totals.items()}
    result = dict(workload=config.name, engine=args.engine, parameter_count=sum(p.numel() for p in sessions[arms[0]].model.parameters()),
                  model_source_sha256=model_source_sha256(),
                  optimizer="AdamW", optimizer_hooks=hooks,
                  metadata=metadata(device), corpus_sha256=CORPUS_SHA, seed=args.seed,
                  warmup=args.warmup, steps=args.steps, empty_sync_ms=statistics.median(idle),
                  samples_ms=samples)
    if args.eager_region_steps:
        regions = [eager_regions(sessions["on"]) for _ in range(args.eager_region_steps)]
        result["eager_regions"] = regions
        summary["eager_region_median_ms"] = {name: statistics.median(s[name]["ms"] for s in regions)
                                             for name in regions[0]}
    for key, count in (("backward_calls", args.backward_call_steps), ("ffn_blocks", args.ffn_block_steps),
                       ("attention_blocks", args.attention_block_steps)):
        if not count:
            continue
        calls = {arm: [] for arm in arms}
        for i in range(count):
            for arm in arms if i % 2 == 0 else reversed(arms):
                calls[arm].append(backward_calls(sessions[arm], key))
        result[key] = calls
        summary[f"{key}_median_ms"] = {
            arm: {name: statistics.median(sample[name]["ms"] for sample in values if name in sample)
                  for name in sorted({name for sample in values for name in sample})}
            for arm, values in calls.items()
        }
    if args.variable_length:
        digests = {corpus.audit_consumed() for corpus in corpora.values()}
        if len(digests) != 1:
            raise ValueError("Profiler arms consumed different batches")
        result["actual_batches_sha256"] = digests.pop()
        result["variable_batches"] = corpora[arms[0]].manifest
    result["normalization_layouts"] = {arm: getattr(session, "norm_layout", "legacy") for arm, session in sessions.items()}
    result["optimizer_configs"] = {}
    for arm, session in sessions.items():
        group, = session.optimizer.param_groups
        result["optimizer_configs"][arm] = dict(requested=requested[arm], fused=bool(group["fused"]),
                                               foreach=bool(group["foreach"]))
    result.update(summary)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
