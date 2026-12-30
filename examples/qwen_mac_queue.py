"""Schedule two independent Qwen LoRA seeds on two preconfigured Macs.

See benchmarks/QWEN_MAC_QUEUE.md for the worker layout and measurement protocol.
The CLI uses an existing SSH master and never distributes weights or datasets.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_p.experiments import ExperimentHistory, RunEstimate
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_mac_worker import (LABEL, VERSION, connected, endpoint, files, inspect_workers,
                                         launch, require, write)
from benchmarks.qwen_queue_quality import compare_seed, validate_run

TASKS = ("first", "second")
DRIVER = "examples/qwen_mac_queue.py"
SOURCES = ("benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py",
           "benchmarks/qwen_mac_worker.py", "benchmarks/qwen_queue_quality.py", DRIVER)
PLACEMENTS = {
    "local": dict(first=("a",), second=("a",)),
    "remote": dict(first=("b",), second=("b",)),
    "joint": dict(first=("a", "b"), second=("a", "b")),
    "split": dict(first=("a",), second=("b",)),
}


def rounds(first):
    result = []
    for i in range(6):
        order = ([] if i < 2 else ["auto"]) + list(PLACEMENTS)
        result.append(dict(first_seed=first + 2*i, prior=i < 2, order=order[::-1] if i % 2 else order))
    return result


def environment(args):
    # Include the link configuration only as a private digest. Use --revision
    # for changes invisible to this process (load, hardware, network, caches).
    return _digest([VERSION, files(args), args.host, args.revision,
                    sha256(args.ssh_config.read_bytes()).hexdigest(),
                    str(args.worker_python.absolute()), str(args.model_dir.resolve())])


def forecast(history, peer):
    options = [RunEstimate(group) for group in LABEL if peer or group == ("a",)]
    return history.plan({name: options for name in TASKS}, diagnose=True,
                        reuse_batches=[PLACEMENTS["split"]] if peer else [])


def placement(mapping):
    groups = {k: tuple(v) for k, v in mapping.items()}
    return next((name for name, fixed in PLACEMENTS.items() if groups == fixed), "mixed")


def decide(history, peer, mode):
    require(peer or mode in ("local", "auto"), "Fixed placement needs an active SSH master")
    plan = forecast(history, peer) if mode == "auto" else None
    if plan and plan["selected"]:
        choice = plan["plans"][plan["selected"]]
        mapping = {r["task"]: r["resources"] for r in choice["schedule"]}
        reason = plan["selected"]
        concurrent = (max(r["start_seconds"] for r in choice["schedule"])
                      < min(r["end_seconds"] for r in choice["schedule"]))
    else:
        mapping = PLACEMENTS["local" if plan else mode]
        reason = "no_eligible_history" if plan else "manual"
        concurrent = mode == "split"
    chosen = placement(mapping)
    if chosen == "split" and not concurrent:
        chosen = "serial_cross_host"
    return dict(peer=peer, requested=mode, chosen=chosen, assignments=mapping, reason=reason), plan


def request(args, meta, key, mode, seed, folder, directory):
    folder.mkdir(parents=True, exist_ok=False)
    seeds = dict(zip(TASKS, (seed, seed + 1)))

    def worker(task, resources, attempt):
        label = LABEL[tuple(sorted(resources))]
        try:
            receipt = launch(args, folder, seeds[task], label, meta["hosts"])
            validate_run(receipt, label, seeds[task])
            return dict(quality_ok=True, seed=seeds[task], label=label, report=receipt)
        except Exception:
            (folder / (task + ".error")).write_text(traceback.format_exc())
            raise

    started = perf_counter()
    peer = len(meta["hosts"]) == 2 and connected(args)
    history = ExperimentHistory(directory, "qwen-lora-32x2", environment=key)
    decision, plan = decide(history, peer, mode)
    if plan and plan["selected"]:
        execution = history.execute(plan, worker)
    else:
        execution = history.run(decision["assignments"], worker, explain=True)
    seconds = perf_counter() - started
    record = dict(**decision, first_seed=seed, plan=plan, execution=execution, seconds=seconds)
    write(folder / "request.json", record)
    require(execution["quality_ok"] is True and not execution["failed_attempts"],
            f"Execution failed, inspect {folder}")
    print(f"{seed} {mode} -> {decision['chosen']} {seconds:.3f}s ({decision['reason']})", flush=True)
    return record


def study(args, meta, key):
    root = args.output
    schedule = rounds(args.first_seed)
    write(root / "schedule.json", schedule)
    launch(args, root, args.first_seed, "preflight", meta["hosts"])
    for entry in schedule:
        first = entry["first_seed"]
        current = root / str(first)
        runs = {first: [], first + 1: []}
        for mode in entry["order"]:
            directory = root / "prior"
            if not entry["prior"]:
                directory = current / ("history-" + mode)
                if mode == "auto":
                    shutil.copytree(root / "prior", directory)
            record = request(args, meta, key, mode, first, current / mode, directory)
            report = record["execution"]
            require(record["peer"] and report["history"]["status"] == "recorded", "Missing helper or history")
            if mode == "split" or record["chosen"] == "split":
                require(report["history"]["outcomes"][0]["accepted"], "Missing actual overlap")
            for task in report["tasks"]:
                result = task["attempts"][0]["result"]
                runs[result["seed"]].append((result["label"], result["report"]))
        write(current / "quality.json", {seed: compare_seed(rows) for seed, rows in runs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "fixture", "worker-python", "socket", "ssh-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=29597)
    parser.add_argument("--revision", default="1")
    parser.add_argument("--first-seed", type=int, default=95301)
    parser.add_argument("--mode", choices=["study", "auto", *PLACEMENTS], default="auto")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    if args.mode == "study" and (args.plan_only or args.history):
        parser.error("study creates its own history and requires execution")
    if args.mode != "study" and not args.history:
        parser.error("supply --history for single requests")
    if not args.plan_only and not args.output:
        parser.error("supply a fresh --output directory")
    if not 0 <= args.first_seed < 2**31 - 12:
        parser.error("invalid seed range")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    endpoint(args)
    peer = args.mode != "local" and connected(args)
    key = environment(args)
    if args.plan_only:
        history = ExperimentHistory(args.history, "qwen-lora-32x2", environment=key)
        decision, plan = decide(history, peer, args.mode)
        if plan and plan["selected"]:
            decision["prediction"] = plan["plans"][plan["selected"]]
        print(json.dumps(decision, indent=2))
        return
    require(peer or args.mode in ("auto", "local"), "Open the SSH master first")
    meta = inspect_workers(args, peer)
    if args.mode == "study":
        from benchmarks.check_qwen_macs import _sources
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "sources.json", _sources(SOURCES))
        write(args.output / "workers.json", meta)
        study(args, meta, key)
    else:
        request(args, meta, key, args.mode, args.first_seed, args.output, args.history)


if __name__ == "__main__":
    main()
