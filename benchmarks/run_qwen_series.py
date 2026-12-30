"""Measure two Qwen LoRA jobs in fresh or shared processes on one host.

Each group uses the same two seeds in all four arms. Group costs include
interpreter entry, step and report checks, publication and process exit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._background_cpu import cpu_competition
from benchmarks.audit_qwen_history import compare_runs
from benchmarks.check_cpu_load import _progress
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_history import TASKS, model_digest
from benchmarks.run_qwen_jobs import prepare, read_report
from benchmarks.run_qwen_queue import STEPS, TARGETS, eligible


# Each ordered neighbour pair occurs once. Within each pressure condition
# the order is reversed for the second pair of seeds.
GROUPS = (
    ((53001, 53002), False, ("fresh", "inline", "parallel", "reuse")),
    ((53003, 53004), True, ("inline", "reuse", "fresh", "parallel")),
    ((53005, 53006), True, ("parallel", "fresh", "reuse", "inline")),
    ((53007, 53008), False, ("reuse", "parallel", "inline", "fresh")),
)


def flatten(row):
    """Expose per-job worker-clock windows for quality checks only."""
    return [dict(seed=job["seed"], device=proc["device"], start_s=job["start_s"], end_s=job["end_s"],
                 status=proc["status"], file=proc["file"], report=job["report"])
            for proc in row["processes"] for job in proc["report"]["jobs"]]


def quality(records):
    by_seed = {}
    for record in records:
        for row in flatten(record):
            by_seed.setdefault(row["seed"], []).append(row)
    return [dict(seed=seed, **compare_runs(a, b)) for seed, rows in sorted(by_seed.items())
            for a, b in combinations(rows, 2)]


def _command(args, jobs, device, reuse, target):
    folder = args.output
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("qwen_series.py")),
           "--model-dir", str(args.model_dir), "--train", str(folder / "train.txt"),
           "--validation", str(folder / "validation.txt"), "--device", device,
           "--cpu-threads", str(args.cpu_threads), "--output", str(target)]
    if reuse:
        cmd.append("--reuse")
    for seed, steps in jobs:
        cmd.extend(["--job", str(seed), str(steps)])
    return cmd


def _launch(args, proc, cmd, origin, active, slot):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS=str(args.cpu_threads))
    target = args.output / proc["file"]
    proc["start_s"] = time.perf_counter() - origin
    try:
        with target.with_suffix(".log").open("xb") as log:
            with subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                active[slot] = child.pid
                try:
                    proc["status"] = child.wait()
                finally:
                    active[slot] = None
    finally:
        proc["end_s"] = time.perf_counter() - origin
    proc["report"] = read_report(args.output, proc)
    if proc["status"] != 0 or not proc["report"]:
        raise ValueError(f"Failed Qwen process. Inspect {target.with_suffix('.log').name}")


def _execute(args, row, origin, psutil):
    arm = row["arm"]
    jobs = [(seed, STEPS[task]) for seed, task in zip(row["seeds"], TASKS, strict=True)]
    batches = [[job] for job in jobs] if arm in ("fresh", "parallel") else [jobs]
    active = [None] * len(batches)

    def submit(pool, slot):
        batch = batches[slot]
        cpu = arm == "parallel" and slot == 0
        target = args.output / f"{row['launch_label']}-{batch[0][0]}.json"
        cmd = _command(args, batch, "cpu" if cpu else args.accelerator, arm == "reuse", target)
        proc = dict(file=target.name, device="cpu" if cpu else "accelerator", status=-1, report=None)
        row["processes"].append(proc)
        return pool.submit(_launch, args, proc, cmd, origin, active, slot)

    def collect(futures):
        # Sum concurrent RSS at the same poll. Summing separate process
        # high-water marks would charge peaks reached at different times.
        while wait(futures, timeout=.05).not_done:
            rss = 0
            for pid in active.copy():
                if pid is not None:
                    try:
                        rss += psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            if rss:
                row["rss_samples"] += 1
                row["sampled_peak_rss_bytes"] = max(row["sampled_peak_rss_bytes"], rss)
        for future in futures:
            future.result()

    with ThreadPoolExecutor(max_workers=2) as pool:
        if arm == "parallel":
            collect([submit(pool, i) for i in range(len(batches))])
        else:
            for i in range(len(batches)):
                collect([submit(pool, i)])
    if not row["rss_samples"]:
        raise ValueError("Missing RSS observations")
    for proc, batch in zip(row["processes"], batches, strict=True):
        report = proc["report"]
        expected_device = "cpu" if proc["device"] == "cpu" else args.accelerator
        if (report["protocol"] != "qwen-series-worker-v1" or report["device"] != expected_device
                or report["reuse"] is not (arm == "reuse")
                or [j["seed"] for j in report["jobs"]] != [s for s, _ in batch]):
            raise ValueError("Unexpected Qwen worker or seed order")
    if arm == "parallel":
        processes = row["processes"]
        if max(p["start_s"] for p in processes) >= min(p["end_s"] for p in processes):
            raise ValueError("Parallel Qwen processes did not overlap")
    for run, seed, task in zip(flatten(row), row["seeds"], TASKS, strict=True):
        device = "cpu" if run["device"] == "cpu" else args.accelerator
        if not eligible(run, seed, device, task):
            raise ValueError(f"Failed quality check at {row['launch_label']} seed {seed}")


def measure(args):
    if type(args.workers) is not int or not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use at most six workers and at most 60% of logical CPUs")
    import psutil

    folder = args.output
    settings = dict(model_sha256=model_digest(args.model_dir), fixture=prepare(args.corpus, folder),
                    task="qwen2-qv-r8-queue-v1", steps=STEPS, targets=TARGETS, cpu_threads=args.cpu_threads,
                    accelerator=args.accelerator, max_length=64, microbatch_size=1, batch_size=2, lr=.0001)
    data = dict(protocol="qwen-series-v1", workers=args.workers, settings=settings,
                records=[], quality={}, complete=False, errors=[])

    def save():
        write_json_atomic(folder / "measurements.json", data, trailing_newline=True)

    try:
        for index, (seeds, pressure, order) in enumerate(GROUPS):
            for arm in order:
                label = f"{len(data['records']):02d}-{arm}"
                row = dict(index=index, seeds=list(seeds), arm=arm, launch_label=label,
                           wall_s=0., processes=[], sampled_peak_rss_bytes=0, rss_samples=0)
                data["records"].append(row)
                save()
                with cpu_competition(workers=args.workers) if pressure else nullcontext() as load:
                    if pressure:
                        row["pressure"] = dict(start=load.snapshot())
                    start = time.perf_counter()
                    try:
                        _execute(args, row, start, psutil)
                    finally:
                        row["wall_s"] = time.perf_counter() - start
                        if pressure:
                            row["pressure"]["end"] = load.snapshot()
                save()
                if pressure:
                    snapshots = row["pressure"]
                    _progress(snapshots["start"], snapshots["end"], row["wall_s"], args.workers)
                checks = quality(r for r in data["records"] if r["index"] == index)
                data["quality"][str(seeds[0])] = checks
                if not all(c["quality_ok"] for c in checks):
                    raise ValueError(f"Quality mismatch at {label}")
                save()
                print(label, "pressure" if pressure else "normal", f"wall={row['wall_s']:.3f}",
                      f"sampled RSS={row['sampled_peak_rss_bytes'] / (1 << 20):.1f} MiB", flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.set_defaults(cpu_threads=4)
    measure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
