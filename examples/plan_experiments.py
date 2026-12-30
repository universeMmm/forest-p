"""Compare recorded serial costs or synthetic estimates. No jobs are launched."""

import argparse
import json
from pathlib import Path

from forest_p.experiments import RunEstimate, plan_experiments


def replay(path):
    data = json.loads(path.read_text())
    jobs = {}
    for experiment in data["experiments"]:
        runs = experiment["runs"]
        options = []
        for kind in ("single", "all"):
            row = runs[kind]
            accepted = (abs(row["validation"] - runs["single"]["validation"]) <= data["validation_tolerance"]
                        and sum(row["tokens_by_worker"]) == data["training_tokens"])
            # wall_seconds already includes all setup and cleanup.
            options.append(RunEstimate(tuple(row["devices"]), row["wall_seconds"], quality_ok=accepted))
        # Probe projections for the CPU are not completed, quality-checked jobs.
        options.append(RunEstimate(("cpu",), None))
        jobs[str(experiment["seed"])] = options
    return jobs


def synthetic():
    resources = (("mac",), ("cuda-host",), ("mac", "cuda-host"))
    times = dict(first=(9., 14., 5.), second=(14., 9., 20.), third=(12., 12., 12.))
    return {job: [RunEstimate(group, seconds, quality_ok=True) for group, seconds in zip(resources, row)]
            for job, row in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Use invented costs for two independent hosts.")
    parser.add_argument("--strategy", choices=("auto", "single", "joint", "independent", "mixed"), default="auto")
    parser.add_argument("--min-gain", type=float, default=.05, help="Minimum gain over a single device.")
    args = parser.parse_args()
    if args.synthetic:
        jobs = synthetic()
        evidence = "Synthetic two-host example. No concurrency measurements."
    else:
        jobs = replay(Path(__file__).resolve().parents[1] / "benchmarks" / "selection-320-m5.json")
        evidence = "Apple M5, 320 steps, two seeds. Serial job replay. No CPU-only or concurrent measurements."
    result = plan_experiments(jobs, strategy=args.strategy, min_gain=args.min_gain)
    print(json.dumps(dict(evidence=evidence, **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
