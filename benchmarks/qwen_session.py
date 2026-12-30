"""One offline Qwen child per assigned device, with explicit sequential requests.

Each task gets a fresh base, adapter, optimizer and data cursor. The child
owns all training imports. Its ready signal accounts for interpreter startup
and preparation separately from the per-task intervals.
"""
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


def _row(task, origin, started, report):
    return dict(file=task.output.name, status=0, seed=task.seed, report=report,
                device="cpu" if task.devices == ["cpu"] else "accelerator",
                start_s=started, end_s=perf_counter() - origin)


def _worker(config):
    from benchmarks.qwen_series import _job, _peak_rss
    from benchmarks.qwen_cluster import run
    from benchmarks.run_qwen_queue import STEPS, eligible

    folder = Path(config["output"])
    signals = Path(config["signals"])
    args = SimpleNamespace(model_dir=Path(config["model_dir"]), device=config["device"],
                           cpu_threads=config["cpu_threads"], train=folder / "train.txt",
                           validation=folder / "validation.txt")
    jobs = []
    for name, seed in config["tasks"]:
        job = _job(args, seed, STEPS[name], folder)
        job.output = folder / f"{config['label']}-{seed}.json"
        jobs.append((name, job))
    origin = perf_counter()
    write_json_atomic(signals / "ready", True, overwrite=False)
    for name, job in jobs:
        # EOF means the scheduler deliberately stopped the series.
        if not sys.stdin.buffer.read(1):
            return
        started = perf_counter() - origin
        report = run(job, inline=True)
        gc.collect()
        row = _row(job, origin, started, report)
        passed = eligible(row, job.seed, args.device, name)
        receipt = dict(quality_ok=passed, digest=_digest(report), peak_rss_bytes=_peak_rss())
        write_json_atomic(signals / name, receipt, overwrite=False)
        if not passed:
            return


def _wait(child, path, timeout):
    # Private, atomically published acknowledgements keep stdout available
    # for library diagnostics and work with Windows and POSIX subprocesses.
    deadline = perf_counter() + timeout
    while not path.is_file():
        if child.poll() is not None:
            if path.is_file():
                break
            raise RuntimeError(f"Qwen worker ended without {path.name} (status {child.returncode})")
        left = deadline - perf_counter()
        if left <= 0:
            raise TimeoutError(f"Qwen worker timed out waiting for {path.name}")
        try:
            child.wait(timeout=min(.01, left))
        except subprocess.TimeoutExpired:
            pass
    return _load(path)


def _command(config):
    return [sys.executable, "-B", str(Path(__file__).resolve()), json.dumps(config)]


@contextmanager
def session(args, tasks, device, label, *, timeout=300):
    """Start exactly one child. Call run(task, (device,), 1) in mapping order.

    Output is a new <label>-<seed>.json for each completed job. Row times
    are relative to this session's launch, excluding startup and teardown.
    A timeout, failed quality check or invalid report ends this session.
    """
    if (not isinstance(tasks, dict) or not tasks or not set(tasks) <= {"first", "second"}
            or any(type(s) is not int or not 0 < s < 2**64 for s in tasks.values())
            or len(set(tasks.values())) != len(tasks)):
        raise ValueError("Use distinct positive seeds for first and/or second")
    if not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", device):
        raise ValueError("Expected a single device")
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", label):
        raise ValueError("Use a simple session label")
    if type(timeout) not in (int, float) or not 0 < timeout < math.inf:
        raise ValueError("Expected a positive timeout")
    folder = Path(args.output)
    planned = list(tasks.items())
    for _, seed in planned:
        if os.path.lexists(folder / f"{label}-{seed}.json"):
            raise FileExistsError("Use new report names")
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS=str(args.cpu_threads))
    with TemporaryDirectory(dir=folder) as tmp, (folder / f"{label}-{planned[0][1]}.log").open("xb") as log:
        config = dict(output=str(folder), model_dir=str(args.model_dir), signals=tmp, tasks=planned,
                      label=label, device=device, cpu_threads=args.cpu_threads)
        origin = perf_counter()
        child = subprocess.Popen(_command(config), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, bufsize=0)
        try:
            if _wait(child, Path(tmp) / "ready", timeout) is not True:
                raise RuntimeError("Invalid readiness signal")
            index = 0
            frozen = None

            def run(task, resources, attempt):
                nonlocal index, frozen
                if (index >= len(planned) or planned[index][0] != task or resources != (device,)
                        or type(attempt) is not int or attempt != 1):
                    raise ValueError("Expected the next assigned task exactly once")
                seed = planned[index][1]
                next_index = index + 1
                index = len(planned)  # Never resubmit an ambiguous or failed request.
                started = perf_counter() - origin
                child.stdin.write(b"1")
                receipt = _wait(child, Path(tmp) / task, timeout)
                target = folder / f"{label}-{seed}.json"
                report = _load(target)
                if (receipt["digest"] != _digest(report) or type(receipt["quality_ok"]) is not bool
                        or type(receipt["peak_rss_bytes"]) is not int or receipt["peak_rss_bytes"] < 1):
                    raise ValueError("Invalid Qwen worker receipt")
                contract = report["contract"]
                if contract["seed"] != seed or contract["devices"] != [device]:
                    raise ValueError("Wrong Qwen assignment")
                if frozen is not None and contract["frozen_sha256"] != frozen:
                    raise ValueError("Base changed during the series")
                frozen = contract["frozen_sha256"]
                if receipt["quality_ok"]:
                    index = next_index
                job = SimpleNamespace(output=target, seed=seed, devices=[device])
                return dict(quality_ok=receipt["quality_ok"], peak_rss_bytes=receipt["peak_rss_bytes"],
                            run=_row(job, origin, started, report))

            yield run
            child.stdin.close()
            if child.wait(timeout=timeout):
                raise RuntimeError(f"Qwen worker failed with status {child.returncode}")
        finally:
            if child.poll() is None:
                child.kill()
            child.stdin.close()
            child.wait(timeout=10)


if __name__ == "__main__":
    _worker(json.loads(sys.argv[1]))
