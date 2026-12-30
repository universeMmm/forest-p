"""Compare two fixed TinyDecoder jobs on one accelerator and CPU.

The serial runs supply estimates for plan_experiments. Independent jobs then
run concurrently in fresh processes, capturing contention and common startup.
Input generation is excluded. All reports must pass the same quality check.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from forest_p.experiments import RunEstimate, plan_experiments


def measure(folder, accelerator, steps, seeds=(51301, 51302)):
    folder.mkdir(parents=True, exist_ok=False)
    settings = {
        "gpu": ["--mode", "native", "--devices", accelerator, "--microbatches", 16 if accelerator == "mps" else 32],
        "cpu": ["--mode", "native", "--devices", "cpu", "--microbatches", 8],
        "joint": ["--mode", "cluster", "--expect-devices", accelerator.split(":")[0] + ",cpu"],
    }
    resources = {"cpu": ("cpu",), "gpu": (accelerator,), "joint": (accelerator, "cpu")}
    jobs, references = {}, {}
    for seed in seeds:
        jobs[seed] = ["--seed", seed, "--steps", steps, "--batch", 64, "--cpu-threads", 4,
                      "--fixture", folder / f"inputs-{seed}.pt"]
        run([*jobs[seed], "--make-fixture"])

    def execute(seed, mode, label):
        output = folder / f"{label}-{seed}-{mode}.json"
        wall = run([*jobs[seed], *settings[mode], "--output", output])
        result = json.loads(output.read_bytes())
        if seed not in references:
            references[seed] = result
        delta = verify(references[seed], result, 2.e-4)
        return dict(seed=seed, mode=mode, wall_seconds=wall, validation_loss=result["validation"]["loss"],
                    difference=delta, report=output.name)

    options = {str(seed): [] for seed in seeds}
    serial = {}
    for mode in ("gpu", "joint", "cpu"):
        start = time.perf_counter()
        runs = [execute(seed, mode, "serial") for seed in seeds]
        serial[mode] = dict(wall_seconds=time.perf_counter() - start, runs=runs)
        for row in runs:
            options[str(row["seed"])].append(RunEstimate(resources[mode], row["wall_seconds"], quality_ok=True))
    estimate = plan_experiments(options)
    def concurrent(modes):
        start = time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(execute, seed, mode, "parallel") for seed, mode in zip(seeds, modes)]
            runs = [task.result() for task in tasks]
        return dict(wall_seconds=time.perf_counter() - start, runs=runs)

    result = dict(steps=steps, seeds=seeds, serial=serial, parallel=concurrent(("gpu", "cpu")),
                  reversed_parallel=concurrent(("cpu", "gpu")), plan=estimate,
                  note="One host, two jobs. Serial measurements informed the offline estimate. "
                       "Parallel wall time includes host contention. All runs were checked against their GPU reference.")
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs=2, default=(51301, 51302))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if len(set(args.seeds)) != 2:
        parser.error("use two distinct seeds")
    result = measure(args.output, args.accelerator, args.steps, args.seeds)
    print({mode: run["wall_seconds"] for mode, run in result["serial"].items()},
          result["parallel"]["wall_seconds"], result["reversed_parallel"]["wall_seconds"],
          result["plan"]["selected"], result["plan"]["reason"])
