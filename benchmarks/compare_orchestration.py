"""Compare fixed and adaptive forest-p operator dispatch on the same TinyDecoder."""

import argparse
from contextlib import nullcontext
import hashlib
import io
from itertools import permutations
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import effect
from benchmarks.train import CORPUS_SHA, checked_data


# Fixed in advance for both arms, in nats per held-out character.
MAX_VALIDATION_LOSS_DIFFERENCE = 0.005


def initial_weights_hash(model):
    import torch

    # Serialise in model order on CPU, identically in each fresh worker.
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buffer)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def worker(args):
    import forest_p
    from benchmarks._matched_routes import operator_implementation_hash
    from benchmarks.devices import metadata, select, sync
    from benchmarks.tiny_decoder import Corpus, LR, TINY, Training, model_source_sha256

    enabled = args.arm != "native"
    device, dtype = select(args.device, "fp32", require_fast_path=enabled)
    text = checked_data(args.data.read_bytes())
    batches = None
    if args.variable_length:
        from benchmarks._variable_corpus import VariableCorpus

        corpus = VariableCorpus(text, steps=args.steps, seed=args.seed, config=TINY)
        batches = corpus.manifest
    else:
        corpus = Corpus(text, TINY)
    session = Training(corpus, seed=args.seed, enabled=enabled, device=device, dtype=dtype, compiled=False,
                       norm_layout=getattr(args, "norm_layout", "auto"), adamw=getattr(args, "adamw", "workload"))
    hooks = None
    if getattr(args, "verify_hooks", False):
        from forest_p import _automatic_training as automatic
        from torch.optim.optimizer import _global_optimizer_pre_hooks, _global_optimizer_post_hooks

        fixed = args.arm in ("native", "static") or (args.matched_events and args.arm != "capture")
        hooks = dict(static_dispatch=automatic.static_dispatch,
                     pre=automatic._before_update in _global_optimizer_pre_hooks.values(),
                     post=automatic._after_update in _global_optimizer_post_hooks.values())
        if (hooks["static_dispatch"] != fixed or hooks["pre"] != (not fixed)
                or hooks["post"] != (not fixed) or (automatic._hooks is None) != fixed):
            raise RuntimeError(f"Unexpected forest-p optimizer hooks for {args.arm}: {hooks}")
    weights_hash = initial_weights_hash(session.model)
    run_metadata = metadata(device)
    source_dir = Path(forest_p.__file__).parent
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(source_dir.glob("*.py"))}
    op_hash = operator_implementation_hash((source_dir / "_torch_ops.py").read_bytes())

    matched = None
    fixed_events = None
    if args.fixed_events:
        from benchmarks._matched_routes import FixedEvents
        fixed_events = FixedEvents(device, session.optimizer)
    capture = choices = None
    if args.matched_events:
        from benchmarks._matched_routes import MatchedRoutes, capture_metadata, checked_steps, previous_choices

        plan = None
        if args.arm != "capture":
            capture_path = args.plan or (args.output / f"{args.seed}-capture.json")
            capture = json.loads(capture_path.read_text(encoding="utf-8"))
            controls = dict(seed=args.seed, steps=args.steps, tail_steps=args.tail_steps,
                            initial_weights_sha256=weights_hash, corpus_sha256=CORPUS_SHA,
                            precision=str(dtype), model_source_sha256=model_source_sha256(),
                            package_source_sha256=source_hashes)
            for key, value in (("norm_layout", session.norm_layout),
                               ("fused", bool(session.optimizer.param_groups[0]["fused"])),
                               ("foreach", bool(session.optimizer.param_groups[0]["foreach"]))):
                if key in capture:
                    controls[key] = value
            if capture.get("variable_batches") != batches:
                raise ValueError("Capture input lengths or batch contents differ from this run")
            if (any(capture[key] != value for key, value in controls.items())
                    or capture_metadata(run_metadata) != capture_metadata(capture["metadata"])):
                raise ValueError("Capture provenance differs from the replay inputs or source")
            choices = capture
            if args.arm == "previous":
                choices = json.loads(args.routes_from.read_text(encoding="utf-8"))
                if choices.get("variable_batches") != batches:
                    raise ValueError("Previous policy did not use the same variable batches")
                plan = previous_choices(capture, choices)
            else:
                plan = checked_steps(capture)
        trace_class = MatchedRoutes
        if getattr(args, "indexed_trace", False):
            from benchmarks._matched_routes import IndexedRoutes
            trace_class = IndexedRoutes
        matched = trace_class(device, session.optimizer, args.arm, plan,
                                variable_lengths=args.variable_length)

    instrumentation = matched or fixed_events
    with instrumentation.instrument() if instrumentation is not None else nullcontext():
        sync(device)
        start = time.perf_counter()
        cutoff = args.steps - args.tail_steps
        for step in range(1, args.steps + 1):
            if instrumentation is not None:
                instrumentation.begin(step)
            loss = session.step()
            if instrumentation is not None:
                instrumentation.end()
            if step in (1, cutoff, args.steps):
                sync(device)
                now = time.perf_counter()
                if step == 1:
                    first_step_s = now - start
                if step == cutoff:
                    tail_start = now
    training_s = now - start
    tail_s = now - tail_start
    if batches is not None:
        seen_hash = corpus.audit_consumed()
        if seen_hash != batches["batches_sha256"]:
            raise RuntimeError("Actual training batches differ from the input manifest")
    state = bytes(session.generator.get_state().tolist())
    train_loss = loss.item()
    native_validation = args.matched_events or args.fixed_events or args.native_validation or args.variable_length
    if native_validation:
        # Compare trained weights through the same native evaluation graph even
        # across builds that admit different fused kernels for this shape.
        for block in session.model.blocks:
            block.enabled = False
    validation_loss = session.validation()
    variable_loss = None
    if args.variable_length:
        from benchmarks._variable_validation import heldout_speech_loss

        variable_loss = heldout_speech_loss(session, corpus)
    if not (math.isfinite(train_loss) and math.isfinite(validation_loss)
            and (variable_loss is None or math.isfinite(variable_loss))):
        raise RuntimeError(f"Non-finite loss for {args.arm}, seed {args.seed}")
    report = forest_p.training_report(session.optimizer)
    if (args.arm in ("native", "static") or capture is not None) and report and report.get("workloads"):
        raise RuntimeError("The static control registered adaptive decisions.")
    if args.arm in ("dynamic", "capture") and capture is None and device.type != "cpu":
        if not report or not report["workloads"]:
            raise RuntimeError("Ordinary training did not activate adaptive dispatch.")
        observed = sum(w["steps"] for w in report["workloads"])
        if observed not in (args.steps, args.steps - 1):
            raise RuntimeError("The policy did not observe the complete training budget.")
        if not all(w["selected"] for w in report["workloads"]):
            raise RuntimeError("The dynamic arm found no eligible operators on this GPU.")

    audit = matched.report() if matched is not None else None
    if args.variable_length and args.arm == "capture":
        from benchmarks._matched_routes import variable_decisions

        audit["attribution"] = variable_decisions(matched.steps, batches["steps"], report, TINY.layers,
                                                   norm_layout=session.norm_layout)
    if capture is not None:
        if audit["timing_sha256"] != capture["matched"]["timing_sha256"]:
            raise ValueError("Replayed GPU timing schedule differs from the capture")
        if args.arm != "static" and audit["route_sha256"] != choices["matched"]["route_sha256"]:
            raise ValueError("Replayed operator choices differ from the live learner")
        if hashlib.sha256(state).hexdigest() != capture["final_sampler_sha256"]:
            raise ValueError("Replayed training batches differ from the capture")
        if args.arm == "static" and any(v["native"] for v in audit["route_calls"].values()):
            raise ValueError("A fixed-dispatch call unexpectedly selected the native route")
    tokens = TINY.batch * TINY.length
    full_tokens = batches["valid_tokens"] if batches is not None else args.steps * tokens
    tail_tokens = (sum(b["valid_tokens"] for b in batches["steps"][-args.tail_steps:])
                   if batches is not None else args.tail_steps * tokens)
    return dict(arm=args.arm, seed=args.seed, steps=args.steps, tail_steps=args.tail_steps,
                metadata=run_metadata, model_source_sha256=model_source_sha256(), corpus_sha256=CORPUS_SHA,
                package_source_sha256=source_hashes,
                operator_implementation_sha256=op_hash,
                initial_weights_sha256=weights_hash, final_sampler_sha256=hashlib.sha256(state).hexdigest(),
                parameter_count=sum(p.numel() for p in session.model.parameters()), layers=TINY.layers,
                width=TINY.width, heads=TINY.heads, ffn=TINY.ffn, batch=TINY.batch,
                sequence_length="variable" if batches is not None else TINY.length,
                forest_p_enabled=enabled, compiled=False, precision=str(dtype), optimizer="AdamW",
                fused=bool(session.optimizer.param_groups[0]["fused"]),
                foreach=bool(session.optimizer.param_groups[0]["foreach"]), norm_layout=session.norm_layout,
                lr=LR, first_step_s=first_step_s, training_s=training_s,
                tail_s=tail_s, tail_tokens_s=tail_tokens / tail_s, full_tokens=full_tokens, tail_tokens=tail_tokens,
                full_tokens_s=full_tokens / training_s, train_loss=train_loss,
                validation_loss=validation_loss, validation_path="native" if native_validation else "training_config",
                variable_batches=batches, variable_validation_loss=variable_loss,
                variable_validation_tokens=corpus.validation_valid_tokens if batches is not None else None,
                actual_batches_sha256=seen_hash if batches is not None else None,
                policy=report, matched=audit, optimizer_hooks=hooks,
                fixed_events=fixed_events.report() if fixed_events is not None else None,
                external_sync_steps=sorted({0, 1, cutoff, args.steps}))


def paired_summary(pairs, baseline="static", candidate="dynamic", *, live_policies=False,
                   ordinary_builds=False, kernel_files=()):
    rows = []
    by_arm = {baseline: [], candidate: []}
    for runs in pairs:
        static, dynamic = runs[baseline], runs[candidate]
        if live_policies:
            # Both captures execute their real policy. Validate the per-step eligible
            # calls, hardware and all non-policy sources, allowing distinct timings.
            from benchmarks._matched_routes import previous_choices

            previous_choices(dynamic, static)
        if ordinary_builds or kernel_files:
            from benchmarks._matched_routes import validate_policy_builds

            validate_policy_builds(dynamic, static, kernel_files=kernel_files)
        controls = ("seed", "initial_weights_sha256", "final_sampler_sha256", "model_source_sha256",
                    "corpus_sha256", "precision", "steps", "tail_steps", "parameter_count",
                    "compiled", "lr", "optimizer", "fused", "batch",
                    "sequence_length", "external_sync_steps", "validation_path")
        if baseline == "native":
            if static["arm"] != "native" or static["forest_p_enabled"] or not dynamic["forest_p_enabled"]:
                raise ValueError("The native comparison requires forest-p off and on respectively")
        else:
            controls += ("forest_p_enabled",)
            if "norm_layout" in static or "norm_layout" in dynamic:
                controls += ("norm_layout",)
        if "foreach" in static or "foreach" in dynamic:
            controls += ("foreach",)
        if not (live_policies or ordinary_builds or kernel_files):
            controls += ("package_source_sha256", "metadata")
        for key in controls:
            if static[key] != dynamic[key]:
                raise RuntimeError(f"Unmatched {key} for seed {static['seed']}")
        for key in ("variable_batches", "actual_batches_sha256", "full_tokens", "tail_tokens",
                    "variable_validation_tokens"):
            if static.get(key) != dynamic.get(key):
                raise ValueError(f"Unmatched variable-length {key} for seed {static['seed']}")
        if not live_policies and (static.get("matched") is not None or dynamic.get("matched") is not None):
            if static["matched"]["timing_sha256"] != dynamic["matched"]["timing_sha256"]:
                raise ValueError("Paired GPU instrumentation differed")
        for arm in by_arm:
            by_arm[arm].append(runs[arm])
        rows.append(dict(seed=static["seed"], order=list(runs),
                         full_throughput_ratio=dynamic["full_tokens_s"] / static["full_tokens_s"],
                         tail_throughput_ratio=dynamic["tail_tokens_s"] / static["tail_tokens_s"],
                         training_seconds_saved=static["training_s"] - dynamic["training_s"],
                         validation_loss_difference=dynamic["validation_loss"] - static["validation_loss"]))
    loss_gap = max(abs(row["validation_loss_difference"]) for row in rows)
    metrics = ["first_step_s", "training_s", "tail_tokens_s", "full_tokens_s", "validation_loss"]
    variable = pairs[0][baseline].get("variable_batches") is not None
    if variable:
        metrics.append("variable_validation_loss")
    medians = {arm: {key: statistics.median(run[key] for run in runs) for key in metrics}
               for arm, runs in by_arm.items()}
    summary = dict(medians=medians, pairs=rows,
                full_throughput_change=effect([r["full_throughput_ratio"] for r in rows]),
                training_time_saved=effect([r["full_throughput_ratio"] for r in rows], fraction_saved=True),
                tail_throughput_change=effect([r["tail_throughput_ratio"] for r in rows]),
                max_abs_validation_loss_difference=loss_gap,
                validation_loss_tolerance=MAX_VALIDATION_LOSS_DIFFERENCE,
                quality_check_passed=loss_gap <= MAX_VALIDATION_LOSS_DIFFERENCE)
    if variable:
        for row, pair in zip(rows, pairs):
            row["valid_tokens"] = pair[baseline]["full_tokens"]
            row["variable_validation_loss_difference"] = (
                pair[candidate]["variable_validation_loss"] - pair[baseline]["variable_validation_loss"])
        gap = max(abs(row["variable_validation_loss_difference"]) for row in rows)
        summary["max_abs_variable_validation_loss_difference"] = gap
        summary["quality_check_passed"] &= gap <= MAX_VALIDATION_LOSS_DIFFERENCE
    return summary


def run_arm(args, seed, arm, output, *, old_capture=False, routes_from=None):
    print(f"seed {seed}, {output.name}, {'previous ' if old_capture else ''}{arm}", flush=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--data", str(args.data.resolve()),
               "--output", str(output.resolve()), "--steps", str(args.steps), "--tail-steps",
               str(args.tail_steps), "--seed", str(seed), "--arm", arm, "--device", args.device]
    if args.matched_events:
        command.append("--matched-events")
    for option in ("norm_layout", "adamw"):
        if getattr(args, option, None) is not None:
            command.extend(("--" + option.replace("_", "-"), getattr(args, option)))
    if getattr(args, "indexed_trace", False):
        command.append("--indexed-trace")
    if getattr(args, "verify_hooks", False):
        command.append("--verify-hooks")
    if args.native_validation:
        command.append("--native-validation")
    if args.variable_length:
        command.append("--variable-length")
    if routes_from is not None:
        command.extend(("--routes-from", str(routes_from.resolve())))
    env = os.environ.copy()
    if old_capture:
        paths = [str(args.previous_pythonpath.resolve())]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
    subprocess.run(command, check=True, env=env)
    record = json.loads((output / f"{seed}-{arm}.json").read_text(encoding="utf-8"))
    if old_capture:
        expected = args.previous_pythonpath / "forest_p" / "__init__.py"
        if Path(record["metadata"]["forest_p_module"]).resolve() != expected.resolve():
            raise RuntimeError("Previous live capture did not load the requested source tree")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="pinned Tiny Shakespeare input.txt")
    parser.add_argument("--output", type=Path, required=True, help="new directory for paired results")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--norm-layout", choices=("auto", "legacy", "standalone", "chain", "combined"), default="auto",
                        help="select the placement of RMSNorm in the four-layer decoder")
    parser.add_argument("--adamw", choices=("workload", "single", "foreach", "fused", "forest-p"), default="workload",
                        help="select the optimizer implementation for both arms")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--tail-steps", type=int, help="timed tail length (default: half of all steps)")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--native-validation", action="store_true",
                        help="evaluate trained weights through the same PyTorch reference across builds")
    parser.add_argument("--variable-length", action="store_true",
                        help="Tiny Shakespeare speech batches, normalized by their unpadded target tokens")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native-baseline", action="store_true",
                       help="compare ordinary PyTorch training with default forest-p training")
    modes.add_argument("--fixed-events", action="store_true",
                       help="one fixed-dispatch run, same post-update GPU event every eight steps across builds")
    modes.add_argument("--matched-events", action="store_true",
                        help="capture live default routes, then replay both choices with identical GPU timing")
    parser.add_argument("--previous-pythonpath", type=Path,
                        help="also compare an older policy; directory containing its forest_p package")
    parser.add_argument("--arm", choices=("native", "static", "dynamic", "capture", "previous"), help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--indexed-trace", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verify-hooks", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--routes-from", type=Path, help="previous live capture for a previous-policy replay")
    args = parser.parse_args()
    if args.tail_steps is None:
        args.tail_steps = args.steps // 2
    if args.pairs < 1 or not 0 < args.tail_steps < args.steps:
        parser.error("require at least one pair and 0 < tail-steps < steps")
    if args.variable_length and (args.device != "mps" or args.steps < 8):
        parser.error("--variable-length requires MPS and at least eight updates")
    if args.previous_pythonpath is not None:
        if not args.matched_events or args.arm is not None:
            parser.error("--previous-pythonpath requires a multi-arm --matched-events run")
        if not (args.previous_pythonpath / "forest_p" / "__init__.py").is_file():
            parser.error("--previous-pythonpath must contain forest_p/__init__.py")
    if args.fixed_events:
        if args.arm not in (None, "static") or args.device == "cpu" or args.steps < 8:
            parser.error("--fixed-events requires a static GPU run of at least eight steps")
        args.arm = "static"
        args.output.mkdir(parents=True, exist_ok=True)
    if args.arm == "capture" and not args.matched_events:
        parser.error("--arm capture requires --matched-events")
    if args.arm == "native" and args.matched_events:
        parser.error("native training does not replay forest-p operator events")
    if args.native_baseline and args.arm is not None:
        parser.error("--native-baseline runs its own pair of workers")
    if args.native_baseline:
        args.verify_hooks = args.native_validation = True
    if (args.arm == "previous") != (args.routes_from is not None) or (args.arm == "previous" and not args.matched_events):
        parser.error("--routes-from requires --arm previous and --matched-events")
    if args.matched_events and args.device == "cpu":
        parser.error("--matched-events requires a GPU with timing events")
    if args.arm:
        # This happens before importing the optional torch integration, including
        # for directly invoked workers in a counterbalanced cross-build run.
        if args.arm in ("native", "static") or (args.matched_events and args.arm in ("dynamic", "previous")):
            os.environ["FOREST_P_STATIC_DISPATCH"] = "1"
        else:
            os.environ.pop("FOREST_P_STATIC_DISPATCH", None)
        result = worker(args)
        path = args.output / f"{args.seed}-{args.arm}.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, allow_nan=False)
        return

    checked_data(args.data.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    previous = args.previous_pythonpath is not None
    old_dir = args.output / "previous-captures"
    if previous:
        old_dir.mkdir()
    orders = list(permutations(("static", "previous", "dynamic")))
    pairs = []
    captures = []
    baseline = "native" if args.native_baseline else "static"
    for index in range(args.pairs):
        seed = args.seed + index
        if previous:
            live_pair = {}
            for location in ((old_dir, args.output) if index % 2 == 0 else (args.output, old_dir)):
                arm = "previous" if location == old_dir else "dynamic"
                live_pair[arm] = run_arm(args, seed, "capture", location, old_capture=location == old_dir)
            if args.variable_length:
                captures.append(live_pair)
            arms = orders[index % len(orders)]
        else:
            if args.matched_events:
                live = run_arm(args, seed, "capture", args.output)
            arms = (baseline, "dynamic") if index % 2 == 0 else ("dynamic", baseline)
        runs = {}
        for arm in arms:
            source = old_dir / f"{seed}-capture.json" if arm == "previous" else None
            runs[arm] = run_arm(args, seed, arm, args.output, routes_from=source)
        pairs.append(runs)
        if not previous and args.variable_length and args.matched_events:
            captures.append({"capture": live, "static": runs["static"]})
    if previous:
        comparisons = {f"{candidate}_over_{baseline}": paired_summary(pairs, baseline, candidate)
                       for baseline, candidate in (("static", "dynamic"), ("static", "previous"),
                                                   ("previous", "dynamic"))}
        summary = dict(comparisons=comparisons,
                       quality_check_passed=all(x["quality_check_passed"] for x in comparisons.values()))
        if captures:
            live = paired_summary(captures, "previous", "dynamic", live_policies=True)
            summary["live_captures_dynamic_over_previous"] = live
            summary["quality_check_passed"] &= live["quality_check_passed"]
    else:
        summary = paired_summary(pairs, baseline)
        if captures:
            # Capture runs before both replays. Includes real policy work and
            # trace collection; its order is never counterbalanced.
            summary["live_capture_vs_static_replay"] = paired_summary(captures, "static", "capture")
            summary["quality_check_passed"] &= summary["live_capture_vs_static_replay"]["quality_check_passed"]
    body = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(body + "\n", encoding="utf-8")
    print(body)
    if not summary["quality_check_passed"]:
        raise SystemExit("Paired validation loss difference exceeds tolerance; see summary.json.")


if __name__ == "__main__":
    main()
