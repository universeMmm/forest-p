"""Measure two independent Qwen LoRA experiments on one accelerator and CPU.

All five placements train both seeds from scratch. Measure each placement
from before the first launch to the last process exit. The first group
provides calibration data. Keep later groups separate for evaluation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_trials import prepare

PLACEMENTS = {
    "accelerator": ("accelerator", "accelerator"), "cpu": ("cpu", "cpu"), "joint": ("joint", "joint"),
    "split": ("accelerator", "cpu"), "reverse": ("cpu", "accelerator"),
}


def order(index):
    """Rotate the position of the parallel trials and alternate direction."""
    names = list(PLACEMENTS)
    offset = index % len(names)
    names = names[offset:] + names[:offset]
    return names[::-1] if index % 2 else names


def command(args, folder, seed, device, target, *, steps=None):
    choices = {"accelerator": ["single", "--devices", args.accelerator],
               "cpu": ["single", "--devices", "cpu"],
               "joint": ["local-pair", "--devices", args.accelerator, "cpu"]}
    budget = ["--epochs", str(args.epochs)] if steps is None else ["--steps", str(steps)]
    return [sys.executable, "-B", str(Path(__file__).with_name("qwen_cluster.py")),
            "--model-dir", str(args.model_dir), "--mode", *choices[device],
            "--train", str(folder / "train.txt"), "--validation", str(folder / "validation.txt"),
            "--max-length", "64", *budget, "--batch-size", "2", "--microbatch-size", "1",
            "--lr", "0.0001", "--cpu-threads", str(args.cpu_threads), "--seed", str(seed), "--output", str(target)]


def launch(args, folder, seed, device, label, origin, *, steps=None):
    target = folder / f"{label}-{seed}.json"
    cmd = command(args, folder, seed, device, target, steps=steps)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS=str(args.cpu_threads))
    start = time.perf_counter() - origin
    try:
        with target.with_suffix(".log").open("xb") as log:
            status = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    except OSError:
        status = -1
    end = time.perf_counter() - origin
    return dict(seed=seed, device=device, start_s=start, end_s=end, status=status, file=target.name)


def read_report(folder, row):
    try:
        from benchmarks.compare_qwen_cluster import _unique, _finite
        return json.loads((folder / row["file"]).read_bytes(), object_pairs_hook=_unique,
                          parse_float=_finite, parse_constant=_finite)
    except (OSError, ValueError, OverflowError):
        return None


def measure(args):
    folder = args.output
    digest = prepare(args.corpus, folder)
    data = dict(accelerator=args.accelerator, fixture_sha256=digest, cpu_threads=args.cpu_threads,
                epochs=args.epochs, cases=[], scope="Local FileStore. Parent wall includes interpreter startup, "
                "worker launch, training, validation, report and exit. Fixture preparation and audit are excluded.")
    for i in range(args.groups):
        a = args.first_seed + 2 * i
        case = dict(seeds=[a, a + 1], order=order(i), strategies={})
        data["cases"].append(case)
        for label in case["order"]:
            work = list(zip(case["seeds"], PLACEMENTS[label]))
            origin = time.perf_counter()
            if label in ("split", "reverse"):
                with ThreadPoolExecutor(2) as executor:
                    tasks = [executor.submit(launch, args, folder, seed, device, label, origin) for seed, device in work]
                    runs = [task.result() for task in tasks]
            else:
                runs = [launch(args, folder, seed, device, label, origin) for seed, device in work]
            wall = time.perf_counter() - origin
            for row in runs:
                row["report"] = read_report(folder, row)
            case["strategies"][label] = dict(wall_s=wall, runs=runs)
            write_json_atomic(folder / "jobs.json", data, indent=2, trailing_newline=True)
            print(case["seeds"], label, round(wall, 3), [r["status"] for r in runs], flush=True)
    if any(r["status"] or r["report"] is None for c in data["cases"]
           for entry in c["strategies"].values() for r in entry["runs"]):
        raise SystemExit("Incomplete jobs. Inspect jobs.json and individual logs.")
    return data


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=52201)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--cpu-threads", type=int, default=4)
    return p


if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    if (not args.model_dir.is_dir() or min(args.groups, args.epochs, args.cpu_threads) < 1
            or not 0 <= args.first_seed <= 2**64 - 2 * args.groups):
        p.error("Provide a local model, positive counts and unsigned 64-bit seeds")
    measure(args)
