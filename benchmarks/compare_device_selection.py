"""Paired, single-host end-to-end measurements of TinyDecoder device selection.

Time a fresh interpreter through exit, including setup, calibration if any,
training, validation and writing the report. Input generation is outside the
timer. The first seed calibrates a fresh cache. Later budgets reuse raw timings.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


def run(command, *, env=None):
    start = time.perf_counter()
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("hybrid_decoder_scaling.py")),
                    *map(str, command)], check=True, env=env)
    return time.perf_counter() - start


def verify(reference, result, tolerance):
    for key in ("fixture_identity", "source_sha256", "workload_config", "optimizer", "seed", "precision",
                "steps", "batch", "tokens", "sequence_lengths"):
        if result[key] != reference[key]:
            raise ValueError(f"Invalid comparison, different {key}")
    delta = abs(result["validation"]["loss"] - reference["validation"]["loss"])
    if not math.isfinite(delta) or delta > tolerance:
        raise ValueError(f"Validation loss differs by {delta}, limit {tolerance}")
    return delta


def compare(args, devices):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    cache = folder / "cache"
    cluster = ["--mode", "cluster"]
    auto = [*cluster, "--device-policy", "auto"]
    cached = [*auto, "--selection-cache", cache]
    caps = {"cpu": 8, "cuda": 32, "mps": 16}
    routes = []
    for device in devices:
        flags = ["--mode", "native", "--devices", device, "--microbatches", caps[device.split(":")[0]]]
        routes.extend([(f"torch-{device}", [*flags, "--native-operators"]), (f"single-{device}", flags)])
    routes.extend([("all", cluster), ("auto", cached)])
    rows = []
    for steps in args.steps:
        for index, seed in enumerate(args.seeds):
            base = folder / f"{steps}-{seed}"
            job = ["--batch", args.batch, "--steps", steps, "--cpu-threads", args.cpu_threads,
                   "--seed", seed, "--data", args.data, "--fixture", base.with_suffix(".pt")]
            run([*job, "--make-fixture"])
            trials = routes[::-1] if index % 2 else routes[:]
            if steps == args.steps[0] and len(devices) > 1:
                trials.insert(0, ("uncached", auto))
                if index == 0:
                    trials.insert(1, ("calibrate", [*cached, "--calibrate"]))
            reference = None
            for mode, flags in trials:
                dest = folder / f"{base.name}-{mode.replace(':', '_')}.json"
                wall = run([*job, *flags, "--output", dest])
                result = json.loads(dest.read_bytes())
                if reference is None:
                    reference = result
                delta = verify(reference, result, args.loss_tolerance)
                selection = result.get("device_selection", {})
                if mode == "auto" and len(devices) > 1 and selection.get("source") != "cache":
                    raise ValueError("Missing matching measurements for the cached comparison")
                rows.append(dict(steps=steps, seed=seed, mode=mode, devices=result["devices"],
                                 wall_seconds=wall, training_seconds=result["training_seconds"],
                                 selection_seconds=selection.get("calibration_seconds", 0.),
                                 source=selection.get("source"), tokens_per_second=result["tokens_per_second"],
                                 validation_loss=result["validation"]["loss"], loss_delta=delta, report=dest.name))
    summary = []
    for steps, mode in dict.fromkeys((r["steps"], r["mode"]) for r in rows):
        group = [r for r in rows if (r["steps"], r["mode"]) == (steps, mode)]
        summary.append(dict(steps=steps, mode=mode, runs=len(group),
                            median_wall_seconds=statistics.median(r["wall_seconds"] for r in group),
                            median_training_seconds=statistics.median(r["training_seconds"] for r in group)))
    report = dict(devices=devices, loss_tolerance=args.loss_tolerance, summary=summary, runs=rows)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    from forest_p._cluster_membership import discover_local_devices

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for fixtures and JSON reports.")
    parser.add_argument("--data", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.add_argument("--steps", type=int, nargs="+", default=[12])
    parser.add_argument("--seeds", type=int, nargs="+", default=[51101, 51102])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--loss-tolerance", type=float, default=2e-4)
    args = parser.parse_args()
    if (min(*args.steps, args.batch, args.cpu_threads) < 1 or not 0 <= args.loss_tolerance < math.inf
            or any(len(set(group)) != len(group) for group in (args.steps, args.seeds))):
        parser.error("Use positive sizes, distinct step counts and seeds, and a finite nonnegative tolerance")
    compare(args, discover_local_devices())


if __name__ == "__main__":
    main()
