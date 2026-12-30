"""Measure end-to-end time to a fixed validation-loss target on a local pair.

Each run starts a fresh process. Only a finite, reached target counts. A job
that uses fewer steps is allowed to win, but must follow the same loss curve
within tolerance at all checks it shares with the PyTorch control.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run


CASES = [(51801, None), (51802, None), (51803, "16,96,32,128,64")]


def check_trajectory(result, *, target, every, limit):
    """Reject missing checks, late stops and different data/optimizer cursors."""
    report = result["quality_target"]
    steps, batch = result["steps"], result["batch"]
    if (type(batch) is not int or batch < 1 or type(steps) is not int
            or type(result["workload_config"].get("length")) is not int
            or any(type(n) is not int or not 1 <= n <= result["workload_config"]["length"]
                   for n in result["sequence_lengths"])
            or not 0 < result["training_seconds"] < math.inf
            or report["target_loss"] != target or report["validate_every"] != every
            or report["max_steps"] != limit or not 1 <= steps <= limit
            or steps != result["optimizer"]["steps"] or len(result["sequence_lengths"]) != steps
            or result["samples"] != steps * batch or len(result["history"]) != steps):
        raise ValueError("Inconsistent quality target, data cursor or optimizer progress")
    for index, update in enumerate(result["history"], 1):
        parts = update["allocations"]
        if (update["step"] != index or any(type(n) is not int or n < 0 for n in parts)
                or sum(parts) != batch):
            raise ValueError("Invalid step index or sample allocation")
    checks = report["trajectory"]
    expected = list(range(every, steps, every)) + [steps]
    if [r["step"] for r in checks] != expected or (steps != limit and steps % every):
        raise ValueError("Not all scheduled validation points were checked")
    elapsed = 0.
    for row in checks:
        if (not math.isfinite(row["loss"]) or row["loss"] < 0
                or (row["step"] != steps and row["loss"] <= target)
                or row["tokens"] != sum(result["sequence_lengths"][:row["step"]]) * batch
                or not elapsed < row["elapsed_seconds"] < math.inf
                or not 0 <= row["seconds"] <= row["elapsed_seconds"] - elapsed + 1.e-9):
            raise ValueError("Invalid loss, token count, time or first-hit step")
        elapsed = row["elapsed_seconds"]
    final = checks[-1]
    reached = final["loss"] <= target
    if (report["reached"] != reached or (not reached and steps != limit)
            or result["validation"]["loss"] != final["loss"] or result["tokens"] != final["tokens"]
            or report["first_hit_step"] != (steps if reached else None)
            or report["first_hit_seconds"] != (elapsed if reached else None)
            or report["first_hit_tokens"] != (final["tokens"] if reached else None)):
        raise ValueError("The final validated state is inconsistent with stopping")
    return {r["step"]: r["loss"] for r in checks}


def compare(reference, result, curves):
    for key in ("fixture_identity", "source_sha256", "workload_config", "seed", "precision", "batch"):
        if result[key] != reference[key]:
            raise ValueError(f"Cannot compare different {key}")
    if ({k: v for k, v in reference["optimizer"].items() if k != "steps"}
            != {k: v for k, v in result["optimizer"].items() if k != "steps"}):
        raise ValueError("Cannot compare different optimizers")
    common = min(reference["steps"], result["steps"])
    if result["sequence_lengths"][:common] != reference["sequence_lengths"][:common]:
        raise ValueError("Different length schedules")
    control, observed = curves
    return max(abs(control[i] - observed[i]) for i in control.keys() & observed.keys())


def measure(folder, accelerator, *, limit=96, target=2.75, every=16):
    folder.mkdir(parents=True, exist_ok=False)
    cap = 16 if accelerator == "mps" else 32
    single = ["--mode", "native", "--devices", accelerator, "--microbatches", cap]
    auto = ["--mode", "cluster", "--device-policy", "auto"]
    summary = dict(target=target, every=every, limit=limit, accelerator=accelerator, tolerance=.0002, cases=[])
    for index, (seed, cycle) in enumerate(CASES):
        work = folder / str(seed)
        work.mkdir()
        common = ["--steps", limit, "--batch", 64, "--cpu-threads", 4, "--seed", seed,
                  "--fixture", work / "input.pt"]
        if cycle:
            common += ["--length-cycle", cycle]
        run([*common, "--make-fixture"])
        fixed = [("torch", [*single, "--native-operators"]), ("single", single),
                 ("cpu", ["--mode", "native", "--devices", "cpu", "--microbatches", 8]),
                 ("joint", ["--mode", "cluster", "--expect-devices", accelerator.split(":")[0] + ",cpu"])]
        cache = [*auto, "--selection-cache", work / "cache"]
        adaptive = [("auto", auto), ("calibrate", [*cache, "--calibrate"]), ("cached", cache)]
        order = fixed + adaptive if index % 2 == 0 else adaptive + fixed[::-1]
        rows, reports, curves = {}, {}, {}
        for name, flags in order:
            path = work / (name + ".json")
            wall = run([*common, *flags, "--output", path, "--target-loss", target, "--validate-every", every])
            if not 0 < wall < math.inf:
                raise ValueError("Process wall time must be positive and finite")
            result = reports[name] = json.loads(path.read_bytes())
            curves[name] = check_trajectory(result, target=target, every=every, limit=limit)
            info = result.get("device_selection", {})
            source = info.get("source")
            if name in ("calibrate", "cached") and source != {"calibrate": "measured", "cached": "cache"}[name]:
                raise ValueError(f"Unexpected selection source for {name}")
            q = result["quality_target"]
            rows[name] = dict(devices=result["devices"], source=source, selection_s=info.get("calibration_seconds", 0.),
                              wall_s=wall, training_s=result["training_seconds"], steps=result["steps"],
                              tokens=result["tokens"], final_loss=result["validation"]["loss"], quality=q)
            (work / "timings.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
        ref = reports["torch"]
        for name, row in rows.items():
            delta = compare(ref, reports[name], (curves["torch"], curves[name]))
            row.update(max_shared_loss_delta=delta, eligible=row["quality"]["reached"] and delta <= summary["tolerance"])
        base = [name for name, _ in fixed if rows[name]["eligible"]]
        fastest = min(base, key=lambda n: rows[n]["wall_s"], default=None)
        gaps = {n: rows[n]["wall_s"] / rows[fastest]["wall_s"] - 1 if fastest and rows[n]["eligible"] else None
                for n, _ in adaptive}
        summary["cases"].append(dict(seed=seed, length_cycle=cycle, fixture=ref["fixture_identity"], runs=rows,
                                     source_sha256=sha256(json.dumps(ref["source_sha256"], sort_keys=True).encode()).hexdigest(),
                                     fastest_fixed=fastest, relative_gap=gaps))
        summary["comparison"] = {}
        for name, _ in adaptive:
            good = [row["relative_gap"][name] for row in summary["cases"] if row["relative_gap"][name] is not None]
            summary["comparison"][name] = dict(eligible_pairs=len(good), total=len(summary["cases"]),
                                               median=median(good) if good else None, worst=max(good, default=None))
        (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        print(seed, fastest, gaps, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--target-loss", type=float, default=2.75)
    parser.add_argument("--validate-every", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.validate_every) < 1 or not 0 <= args.target_loss < math.inf:
        parser.error("Use a finite nonnegative threshold and positive steps and interval")
    measure(args.output, args.accelerator, limit=args.steps, target=args.target_loss, every=args.validate_every)
