"""Run fresh single-device Qwen jobs in one interpreter, optionally reusing a CPU template."""
import time
_START = time.perf_counter()

import argparse
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import parse_args, run
from benchmarks.report import write_json_atomic


def _peak_rss():
    """Process high-water mark in bytes. Does not measure discrete GPU memory."""
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return high if sys.platform == "darwin" else high * 1024


def _job(args, seed, steps, folder):
    return parse_args(["--model-dir", str(args.model_dir), "--mode", "single", "--devices", args.device,
                       "--train", str(args.train), "--validation", str(args.validation),
                       "--steps", str(steps), "--batch-size", "2", "--microbatch-size", "1",
                       "--max-length", "64", "--cpu-threads", str(args.cpu_threads),
                       "--lr", "0.0001", "--seed", str(seed), "--output", str(folder / f"{seed}.json")])


def measure(args, *, origin=None):
    if origin is None:
        origin = time.perf_counter()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Use a new output file")
    if not args.job or len({s for s, _ in args.job}) != len(args.job):
        raise ValueError("Provide distinct seeds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        tasks = [_job(args, seed, steps, Path(tmp)) for seed, steps in args.job]
        factory = None
        if args.reuse:
            from forest_p.hf import QwenLoRAFactory
            factory = QwenLoRAFactory(args.model_dir)
        jobs = []
        try:
            for task in tasks:
                start = time.perf_counter() - origin
                report = run(task, inline=True, factory=factory)
                # TrainingResult and all optimizer/model references stay inside
                # run(). Collect cyclic trainer references before the next copy.
                gc.collect()
                jobs.append(dict(seed=task.seed, start_s=start, end_s=time.perf_counter() - origin,
                                 report=report))
        finally:
            if factory is not None:
                factory.close()
        if len({r["report"]["contract"]["frozen_sha256"] for r in jobs}) != 1:
            raise ValueError("The base model changed within a series")
    result = dict(protocol="qwen-series-worker-v1", device=args.device, reuse=args.reuse,
                  peak_rss_bytes=_peak_rss(), elapsed_s=time.perf_counter() - origin,
                  base_loads=factory.base_loads if factory else len(jobs),
                  tokenizer_loads=factory.tokenizer_loads if factory else len(jobs), jobs=jobs)
    write_json_atomic(args.output, result, overwrite=False, trailing_newline=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-dir", "train", "validation", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--job", action="append", nargs=2, type=int, required=True, metavar=("SEED", "STEPS"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--reuse", action="store_true")
    measure(p.parse_args(argv), origin=_START)


if __name__ == "__main__":
    main()
