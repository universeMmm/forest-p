"""Measure history reuse with fresh Qwen experiments and isolated serial controls."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_qwen_history import compare_runs
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_jobs import launch, prepare, read_report
from forest_p.experiments import ExperimentHistory, RunEstimate

TASKS = ("first", "second")
TARGET = 4.65


def model_digest(directory):
    # Include model files, config and tokenizer. Hash once per study, outside the timers.
    files = {}
    for path in sorted(directory.iterdir()):
        if path.suffix not in (".safetensors", ".json", ".txt", ".model", ".bin") or not path.is_file():
            continue
        h = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                h.update(chunk)
        files[path.name] = h.hexdigest()
    if not any(name.endswith((".safetensors", ".bin")) for name in files):
        raise ValueError("Provide local model weights")
    return _digest(files)


def options(accelerator):
    return {"first": [RunEstimate((accelerator,), None), RunEstimate(("cpu",), None)],
            "second": [RunEstimate((accelerator,), None)]}


def eligible(row, seed, device):
    if not compare_runs(row, row)["quality_ok"]:
        return False
    report = row["report"]
    return (row["seed"] == seed and report["contract"]["devices"] == [device]
            and report["validation_loss"] <= TARGET < report["validation_before"])


def runs(record):
    return [task["attempts"][-1]["result"]["run"] for task in record["execution"]["tasks"]]


def quality(records):
    by_seed = {}
    for record in records:
        for row in runs(record):
            by_seed.setdefault(row["seed"], []).append(row)
    return [dict(seed=seed, **compare_runs(a, b)) for seed, rows in sorted(by_seed.items())
            for a, b in combinations(rows, 2)]


def measure(args):
    model = model_digest(args.model_dir)
    folder = args.output
    fixture = prepare(args.corpus, folder)
    settings = dict(fixture=fixture, model_sha256=model, epochs=args.epochs, cpu_threads=args.cpu_threads,
                    accelerator=args.accelerator, target=TARGET, max_length=64, microbatch_size=1,
                    batch_size=2, lr=.0001, task="qwen2-qv-r8-fp32-v1")
    workload, environment = _digest(settings), f"local-{args.accelerator}-cpu-{args.cpu_threads}"
    jobs = options(args.accelerator)
    history = ExperimentHistory(folder / "history", workload=workload, environment=environment)
    controls = ExperimentHistory(folder / "controls", workload=workload, environment=environment)
    serial = {name: (args.accelerator,) for name in TASKS}
    pair = dict(first=("cpu",), second=(args.accelerator,))
    data = dict(settings=settings, first_seed=args.first_seed, holdouts=args.holdouts, records=[],
                initial=history.plan(jobs)["history"]["status"])
    target = folder / "measurements.json"

    def submit(index, kind, assigned=None):
        seeds = [args.first_seed + index * 2, args.first_seed + index * 2 + 1]
        store = controls if kind == "control" else history

        def run(task, resources, attempt):
            seed = seeds[TASKS.index(task)]
            device = "cpu" if resources == ("cpu",) else "accelerator"
            row = launch(args, folder, seed, device, kind, start)
            row["report"] = read_report(folder, row)
            return dict(run=row, quality_ok=eligible(row, seed, resources[0]))

        start = time.perf_counter()
        plan = None if assigned is not None else store.plan(jobs)
        selected_at = time.perf_counter()
        if assigned is not None:
            execution = store.run(assigned, run)
        else:
            execution = store.execute(plan, run)
        wall = time.perf_counter() - start
        data["records"].append(dict(index=index, kind=kind, seeds=seeds, execution=execution, plan=plan,
                                    plan_s=selected_at - start, wall_s=wall))
        write_json_atomic(target, data, trailing_newline=True)
        print(index, kind, round(wall, 4), execution["selected"], execution["history"], flush=True)
        if not execution["quality_ok"] or execution["history"]["status"] != "recorded":
            raise ValueError("Unsuccessful execution or recording. Inspect measurements.json and logs.")

    def check(index):
        checks = quality([r for r in data["records"] if r["index"] == index])
        if not checks or not all(c["quality_ok"] for c in checks):
            raise ValueError(f"Quality mismatch in group {index} {checks}")

    submit(0, "serial", serial)
    submit(0, "cpu", {"first": ("cpu",)})
    data["before_overlap"] = history.plan(jobs)
    submit(0, "pair", pair)
    check(0)
    for index in range(1, args.holdouts + 1):
        for kind in (("history", "control") if index % 2 else ("control", "history")):
            submit(index, kind, serial if kind == "control" else None)
        check(index)
    changed = ExperimentHistory(folder / "history", workload=workload, environment=environment + "-changed")
    data["changed_environment"] = changed.plan(jobs)["history"]["status"]
    data["final_plan"] = history.plan(jobs)
    write_json_atomic(target, data, trailing_newline=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--first-seed", type=int, default=52301)
    p.add_argument("--holdouts", type=int, default=2)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.set_defaults(epochs=1)
    args = p.parse_args()
    if min(args.holdouts, args.cpu_threads) < 1 or not 0 <= args.first_seed <= 2**64 - 2 * (args.holdouts + 1):
        p.error("Use positive counts and unsigned 64-bit seeds")
    measure(args)


if __name__ == "__main__":
    main()
