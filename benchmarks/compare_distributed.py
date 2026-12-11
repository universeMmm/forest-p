"""Compare DDP and ZeRO-2 on one node with the same global batch and training seeds."""

import argparse
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
from threading import current_thread, main_thread
import time

from benchmarks.report import paired
from benchmarks.train import CORPUS_SHA, checked_data


@dataclass(frozen=True)
class Arm:
    world: int
    engine: str
    forest: str

    @property
    def name(self):
        return f"{self.world}x-{self.engine}-{self.forest}"


def read_run(path, arm, seed, args):
    run = json.loads(path.read_text(encoding="utf-8"))
    forest = run["forest"]
    if isinstance(forest, bool):
        forest = "on" if forest else "off"
    expected = (args.device, arm.engine, arm.world, arm.forest, seed, args.steps, args.global_batch)
    actual = (run["device"], run["engine"], run["world_size"], forest, run["seed"],
              run["steps"], run["global_batch"])
    if actual != expected:
        raise ValueError(f"Training result identity differs: {actual} vs {expected}")
    for k in ("tokens_s", "elapsed_s", "validation_loss"):
        if not math.isfinite(run[k]) or run[k] < 0 or (k != "validation_loss" and run[k] == 0):
            raise ValueError(f"Invalid {k}: {run[k]}")
    if run["target_s"] is not None and not (math.isfinite(run["target_s"]) and run["target_s"] > 0):
        raise ValueError("Invalid time to quality")
    return run


def launcher_command(nproc, launcher, host):
    if launcher == "file" or (launcher == "auto" and host == "win32"):
        return [sys.executable, "-m", "benchmarks._spawn_local", "--nproc", str(nproc)]
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
            "--nnodes=1", f"--nproc-per-node={nproc}", "-m", "benchmarks.distributed_train"]


class _LauncherTermination(KeyboardInterrupt):
    """A default SIGTERM arrived while the comparison supervised its launcher."""


def _on_launcher_termination(_signal, _frame):
    raise _LauncherTermination


def _run_launcher(command, log, env):
    if (os.name != "posix" or current_thread() is not main_thread()
            or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL):
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    previous = signal.signal(signal.SIGTERM, _on_launcher_termination)
    try:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                              start_new_session=True) as process:
            try:
                return process.wait()
            except KeyboardInterrupt:
                # Both launchers clean up their ranks on SIGINT.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
                try:
                    # Allow the launcher to run its worker shutdown before reaping it.
                    process.wait(timeout=35)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
    except _LauncherTermination:
        signal.signal(signal.SIGTERM, previous)
        os.kill(os.getpid(), signal.SIGTERM)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_arm(arm, seed, args, *, probe=False):
    prefix = args.output / (f"probe-{arm.name}" if probe else f"{arm.name}-{seed}")
    output = prefix.with_suffix(".json")
    command = [*launcher_command(arm.world, args.launcher, sys.platform),
               "--device", args.device, "--engine", arm.engine, "--forest", arm.forest,
               "--precision", args.precision,
               "--data", str(args.data.resolve()), "--steps", str(args.steps),
               "--global-batch", str(args.global_batch), "--seed", str(seed), "--output", str(output.resolve())]
    if probe:
        command.append("--probe")
    log_path = prefix.with_suffix(".log")
    with log_path.open("w", encoding="utf-8") as log:
        print(prefix.name, flush=True)
        env = os.environ.copy()
        # torchrun otherwise chooses one thread only when nproc > 1, biasing the 1-rank reference.
        env.setdefault("OMP_NUM_THREADS", "1")
        if sys.platform == "darwin":
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        returncode = _run_launcher(command + ["--origin", str(time.perf_counter())], log, env)
    if returncode:
        raise RuntimeError(f"Distributed launcher exited {returncode}; see {log_path.name}")
    if probe:
        record = json.loads(output.read_text(encoding="utf-8"))
        if record["probe"] is not True or not record.get("kernels"):
            raise ValueError("Missing distributed kernel probe evidence")
        return record
    return read_run(output, arm, seed, args)


def summarize(runs, seeds, world, device, failures):
    required = set(seeds)
    groups = {arm: rows for arm, rows in runs.items() if set(rows) == required}
    summary = {"device": device, "complete_configurations": {}, "comparisons": {}, "strong_scaling_efficiency_pct": {},
               "incomplete": {arm.name: reason for arm, reason in failures.items()}}
    for arm, rows in groups.items():
        values = list(rows.values())
        median_tokens = statistics.median(r["tokens_s"] for r in values)
        quality = [r["target_s"] for r in values if r["target_s"] is not None]
        mem = [r["peak_bytes"] for r in values if r["peak_bytes"] is not None]
        summary["complete_configurations"][arm.name] = dict(
            seeds=sorted(rows), tokens_s=median_tokens, tokens_per_rank_s=median_tokens / arm.world,
            tokens_per_gpu_s=median_tokens / arm.world if device == "cuda" else None,
            peak_bytes=max(mem) if len(mem) == len(values) else None,
            median_final_loss=statistics.median(r["validation_loss"] for r in values),
            reached_target=len(quality), target_s=statistics.median(quality) if len(quality) == len(values) else None)
        single = Arm(1, arm.engine, arm.forest)
        if arm.world > 1 and single in groups:
            ratios = [rows[s]["tokens_s"] / (arm.world * groups[single][s]["tokens_s"]) for s in seeds]
            summary["strong_scaling_efficiency_pct"][arm.name] = 100 * statistics.geometric_mean(ratios)

    contrasts = [(Arm(world, eng, "off"), Arm(world, eng, "on")) for eng in ("ddp", "zero2")]
    contrasts += [(Arm(world, "ddp", "off"), Arm(world, "zero2", "off")),
                  (Arm(world, "zero2", "off"), Arm(world, "ddp", "on"))]
    for baseline, new in contrasts:
        if baseline not in groups or new not in groups:
            continue
        off, on = ({s: {"steady_tokens_s": r["tokens_s"], "target_s": r["target_s"]}
                    for s, r in groups[a].items()} for a in (baseline, new))
        summary["comparisons"][f"{new.name} vs {baseline.name}"] = paired(off, on)
    return summary


def markdown(summary):
    def display(value):
        return f"{value:.2f}" if value is not None else "—"

    description = ("CPU 两组均运行 PyTorch 原生算子，用于评估 DDP 和检查开关一致性。"
                   if summary["device"] == "cpu" else "CUDA 各组已在同一节点按配置检查实际执行的设备内核。")
    lines = ["# 分布式训练对照", "", description, "",
             "| 配置 | 全局 token/s | 每进程 token/s | 达标时间（秒） | 达标次数 | 扩展效率 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in summary["complete_configurations"].items():
        efficiency = summary["strong_scaling_efficiency_pct"].get(name)
        ef = "—" if efficiency is None else f"{efficiency:.2f}%"
        lines.append(f"| {name} | {row['tokens_s']:.2f} | {row['tokens_per_rank_s']:.2f} "
                     f"| {display(row['target_s'])} | {row['reached_target']}/{len(row['seeds'])} | {ef} |")
    lines.extend(["", "| 配对配置 | 吞吐变化（95% 区间） | 达标耗时节省（95% 区间） |",
                  "| --- | ---: | ---: |"])
    for name, result in summary["comparisons"].items():
        cells = []
        for key in ("throughput_change", "time_saved"):
            entry = result[key]
            if entry is None:
                cells.append("未全部达标")
            else:
                ci = entry["ci95_percent"]
                interval = f"[{ci[0]:+.2f}%, {ci[1]:+.2f}%]" if ci else "单对样本"
                cells.append(f"{entry['percent']:+.2f}% {interval}")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    if summary["incomplete"]:
        lines.extend(["", "未完成配置", ""])
        lines.extend(f"- {name} — {reason}" for name, reason in summary["incomplete"].items())
    return "\n".join(lines) + "\n"


def compare(args):
    import torch
    from forest_p import select_device

    if min(args.nproc, args.steps, args.global_batch, args.pairs) < 1 or args.global_batch % args.nproc:
        raise ValueError("Positive sizes and a global batch divisible by nproc are required")
    if args.device == "auto":
        args.device = "cuda" if select_device().type == "cuda" else "cpu"
    if args.device == "cuda" and torch.cuda.device_count() < args.nproc:
        raise ValueError("Not enough visible NVIDIA GPUs for the requested ranks")
    if args.device == "cuda" and args.precision == "auto":
        # Keep the one-card scaling reference at the same precision as every multi-card arm.
        for index in range(args.nproc):
            with torch.cuda.device(index):
                if torch.cuda.get_device_capability(index)[0] < 8 or not torch.cuda.is_bf16_supported():
                    args.precision = "fp32"
                    break
    checked_data(args.data.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    worlds = [args.nproc]
    if args.single_device_baseline and args.nproc != 1:
        worlds.append(1)
    seeds = list(range(args.seed, args.seed + args.pairs))
    engines = ("ddp", "zero2") if args.device == "cuda" else ("ddp",)
    arms = [Arm(n, e, f) for n in worlds for e in engines for f in ("off", "on")]
    missing_zero = "zero2" in engines and util.find_spec("deepspeed") is None
    failures = {arm: "DeepSpeed is not installed" for arm in arms if arm.engine == "zero2" and missing_zero}
    devices = [{"name": torch.cuda.get_device_name(i), "capability": torch.cuda.get_device_capability(i),
                "uuid": str(getattr(torch.cuda.get_device_properties(i), "uuid", "unavailable"))}
               for i in range(args.nproc)] if args.device == "cuda" else []
    manifest = dict(device=args.device, worlds=worlds, seeds=seeds, global_batch=args.global_batch,
                    steps=args.steps, engines=engines, precision=args.precision,
                    omp_threads_per_worker=os.environ.get("OMP_NUM_THREADS", "1"),
                    pytorch=str(torch.__version__), cuda=torch.version.cuda,
                    hardware=devices, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), os=platform.platform(),
                    corpus_sha256=CORPUS_SHA, launcher=launcher_command(args.nproc, args.launcher, sys.platform),
                    model="4-layer TinyDecoder",
                    deepspeed=metadata.version("deepspeed") if "zero2" in engines and not missing_zero else None)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    runs = defaultdict(dict)
    if args.device == "cuda":
        for arm in arms:
            if arm not in failures:
                try:
                    run_arm(arm, seeds[0], args, probe=True)
                except (RuntimeError, ValueError, KeyError, OSError) as exc:
                    failures[arm] = str(exc)
    for i, seed in enumerate(seeds):
        for arm in (arms if i % 2 == 0 else reversed(arms)):
            if arm in failures:
                continue
            try:
                runs[arm][seed] = run_arm(arm, seed, args)
            except (RuntimeError, ValueError, KeyError, OSError) as exc:
                failures[arm] = str(exc)
    summary = summarize(runs, seeds, args.nproc, args.device, failures)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = markdown(summary)
    (args.output / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    if failures:
        raise RuntimeError(f"Incomplete distributed comparison; see {args.output / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--nproc", type=int, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--global-batch", type=int, default=16)
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto",
                        help="auto uses BF16 if every NVIDIA rank supports it, otherwise FP32")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--single-device-baseline", action="store_true",
                        help="measure one rank at the same global batch to compute strong scaling efficiency")
    parser.add_argument("--launcher", choices=("auto", "torchrun", "file"), default="auto",
                        help="auto uses spawn + FileStore on Windows, torchrun on Linux and macOS")
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
