"""Deliver two verified Qwen2.5-0.5B PEFT adapters using existing dev51 workers.

Learn uses one real submission at a time. A declared horizon includes the current
pair of seeds. The default auto mode never starts an exploratory placement.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_p.experiments import ExperimentHistory, RunEstimate, batch_confirmation
from examples.qwen_mac_queue import PLACEMENTS, TASKS, environment, placement
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_delivery import deliver, training_only
from benchmarks.qwen_mac_worker import (LABEL, ROOT, connected, endpoint, inspect_workers, launch,
                                         require, write)
from benchmarks.qwen_queue_quality import compare_seed

WORKLOAD = "qwen-32x2-peft-return-v1"
SPLIT = PLACEMENTS["split"]
SOURCES = ("examples/qwen_deliver.py", "examples/qwen_mac_queue.py", "benchmarks/qwen_delivery.py",
           "benchmarks/qwen_mac_worker.py", "benchmarks/qwen_queue_quality.py",
           "benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py")


def sources():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}


def choose(history, peer, mode, remaining):
    """Return a printable decision plus the sealed plan to submit exactly once."""
    require(type(remaining) is int and remaining > 0, "remaining includes this submission")
    require(peer or mode in ("local", "auto", "learn"), "Open the helper SSH master first")
    if mode in PLACEMENTS:
        return dict(action="manual", chosen=mode, reason="explicit"), None
    require(mode in ("auto", "learn"), "Unknown scheduling mode")
    learning = peer and mode == "learn"
    options = [RunEstimate(group) for group in LABEL if peer or group == ("a",)]
    jobs = {k: options for k in TASKS}
    plan = history.plan(jobs, diagnose=True, reuse_batches=[SPLIT] if peer else [],
                        fallbacks={"split": SPLIT} if learning else {"local": PLACEMENTS["local"]})
    info = plan["history"]
    row = next((r for r in info["coverage"] if r.get("whole_batch")), None)
    pending = batch_confirmation(plan, SPLIT) if learning else None
    if pending and pending["reason"] == "insufficient_samples" and remaining >= 2:
        price = pending["selected_seconds"]
        if price is None or pending["compatible_seconds"][1] < price * (1 - plan["min_gain"]):
            return dict(action="confirm", chosen="split", reason="one_observation"), plan
    if plan["selected"]:
        selected = plan["plans"][plan["selected"]]
        schedule = selected["schedule"]
        name = placement({r["task"]: r["resources"] for r in schedule})
        if name == "split" and max(r["start_seconds"] for r in schedule) >= min(r["end_seconds"] for r in schedule):
            name = "serial_cross_host"
        return dict(action="execute", chosen=name, reason=plan["selected"],
                    predicted_seconds=selected["makespan_seconds"]), plan
    if (learning and remaining >= 3 and row and not row["blocked_by"] and row["samples"] == 0
            and row["needed"] == 2 and row["reason"] == "missing_overlap"
            and info["fallback"]["suggested"] == "split"):
        return dict(action="first", chosen="split", reason="explicit_learning"), plan
    reason = ("absent" if not peer else "no_eligible_history" if not learning else
              "short_horizon" if remaining < 3 else (row or {}).get("reason") or "unavailable")
    if learning:
        # The second query may see a concurrent writer. Never silently replace a new plan.
        plan = history.plan(jobs, diagnose=True, reuse_batches=[SPLIT],
                            fallbacks={"local": PLACEMENTS["local"]})
        require(plan["history"]["snapshot"] == info["snapshot"] and plan["selected"] is None,
                "History changed while planning. Plan again.")
    suggestion = plan["history"]["fallback"]["suggested"]
    return dict(action="local" if suggestion else "stop", chosen=suggestion, reason=reason), plan


def submit(history, decision, plan, run):
    action = decision["action"]
    if action == "manual":
        return history.run(PLACEMENTS[decision["chosen"]], run, explain=True)
    if action == "execute":
        return history.execute(plan, run)
    if action == "confirm":
        return history.confirm_batch(plan, SPLIT, run)
    require(action in ("first", "local") and plan["history"]["fallback"]["suggested"] == decision["chosen"],
            "No safe fallback. Inspect the history or specify a manual placement.")
    return history.execute_fallback(plan, run)


def request(args, meta, key, folder, directory, mode, first, remaining):
    folder.mkdir(parents=True, exist_ok=False)

    def run(task, resources, attempt):
        label = LABEL[tuple(sorted(resources))]
        seed = first + TASKS.index(task)
        try:
            report = deliver(args, folder, seed, label, meta["hosts"])
            return dict(quality_ok=True, seed=seed, label=label, report=report)
        except Exception:
            (folder / (task + ".error")).write_text(traceback.format_exc())
            raise

    started = perf_counter()
    peer = len(meta["hosts"]) == 2 and connected(args)
    history = ExperimentHistory(directory, WORKLOAD, key)
    decision, plan = choose(history, peer, mode, remaining)
    execution = submit(history, decision, plan, run)
    seconds = perf_counter() - started
    record = dict(first_seed=first, requested=mode, peer=peer, remaining=remaining, decision=decision,
                  plan=plan, execution=execution, seconds=seconds)
    write(folder / "request.json", record)
    require(execution["quality_ok"] is True and not execution["failed_attempts"],
            f"Delivery failed. Inspect {folder}")
    print(json.dumps(dict(first_seed=first, requested=mode, seconds=seconds, **decision)), flush=True)
    return record


def schedule(first):
    modes = ["learn", *PLACEMENTS]
    return [dict(first_seed=first + i*2, remaining=4-i, order=modes[::1 if i%2 == 0 else -1]) for i in range(4)]


def study(args, meta, key):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    order = schedule(args.first_seed)
    write(root / "manifest.json", dict(workers=meta, sources=sources(), schedule=order))
    launch(args, root, args.first_seed, "preflight", meta["hosts"])
    for row in order:
        first = row["first_seed"]
        group = root / str(first)
        runs = {first: [], first + 1: []}
        for mode in row["order"]:
            directory = root / "learn-history" if mode == "learn" else group / ("history-" + mode)
            record = request(args, meta, key, group / mode, directory, mode, first, row["remaining"])
            execution = record["execution"]
            require(record["peer"] and execution["history"]["status"] == "recorded", "Lost helper or history")
            if record["decision"]["chosen"] == "split":
                require(execution["history"]["outcomes"][0]["accepted"], "No actual overlap")
            for task in execution["tasks"]:
                result = task["attempts"][0]["result"]
                runs[result["seed"]].append((result["label"], training_only(result["report"])))
        write(group / "quality.json", {seed: compare_seed(rows) for seed, rows in runs.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "fixture", "worker-python", "socket", "ssh-config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=29597)
    p.add_argument("--first-seed", type=int, default=95401)
    p.add_argument("--revision", default="1")
    p.add_argument("--history", type=Path)
    p.add_argument("--remaining", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--mode", choices=["study", "learn", "auto", *PLACEMENTS], default="auto")
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if args.mode == "study" and (args.plan_only or args.history):
        p.error("study uses its own empty history and runs all controls")
    if args.mode != "study" and not args.history:
        p.error("supply --history")
    if args.mode == "learn" and (args.remaining is None or args.remaining < 1):
        p.error("learn requires --remaining including this pair")
    if args.mode != "learn" and args.remaining is not None:
        p.error("only learn takes --remaining")
    if not args.plan_only and not args.output:
        p.error("supply a new --output directory")
    if not 0 <= args.first_seed <= 2**31-8:
        p.error("invalid seed range")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    endpoint(args)
    key = _digest([environment(args), sources()])
    peer = args.mode != "local" and connected(args)
    if args.plan_only:
        decision, _ = choose(ExperimentHistory(args.history, WORKLOAD, key), peer, args.mode, args.remaining or 1)
        print(json.dumps(dict(peer=peer, **decision), indent=2))
        return
    require(peer or args.mode in ("local", "auto", "learn"), "Open the helper SSH master first")
    meta = inspect_workers(args, peer)
    if args.mode == "study":
        study(args, meta, key)
    else:
        request(args, meta, key, args.output, args.history, args.mode, args.first_seed, args.remaining or 1)


if __name__ == "__main__":
    main()
