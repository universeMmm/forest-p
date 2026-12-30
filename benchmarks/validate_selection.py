"""Hold-out, single-host comparison of launch cost, including cold trials.

The tested accelerator is fixed before any timings. The old step-only policy
would admit calibration at every default budget. Force it for the calibration
control, then reuse only that run's raw measurements in the cached control.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify


CASES = [(128, 51201, None), (256, 51202, None), (320, 51203, None), (512, 51204, None),
         (128, 51205, "16,96,32,128,64")]


def compare(folder, accelerator, *, with_prior=False):
    folder.mkdir(parents=True, exist_ok=False)
    cap = {"mps": 16, "cuda": 32}[accelerator.split(":")[0]]
    single = ["--mode", "native", "--devices", accelerator, "--microbatches", cap]
    auto = ["--mode", "cluster", "--device-policy", "auto"]
    results = []
    cases = [(512, 51501, None)] if with_prior else CASES
    for i, (steps, seed, lengths) in enumerate(cases):
        work = folder / str(seed)
        work.mkdir()
        job = ["--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
               "--fixture", work / "input.pt"]
        if lengths:
            job.extend(["--length-cycle", lengths])
        run([*job, "--make-fixture"])
        cached = [*auto, "--selection-cache", work / "cache"]
        fixed = [("torch", [*single, "--native-operators"]), ("single", single), ("all", ["--mode", "cluster"])]
        adaptive = [("cold", auto), ("forced", [*cached, "--calibrate"]), ("cached", cached)]
        order = fixed + adaptive if i % 2 == 0 else adaptive + fixed[::-1]
        if with_prior:
            # Separate, post-holdout experiment. Illustrative user estimates,
            # specified before this job, never derived from its timings.
            fixed = fixed[1:]
            adaptive = [("cold", auto), ("prior", [*auto, "--probe-cost-seconds", 6,
                                                   "--saving-per-run-seconds", 2])]
            order = [adaptive[1], fixed[1], fixed[0], adaptive[0]]
        rows = {}
        reference = None
        for mode, flags in order:
            path = work / (mode + ".json")
            wall = run([*job, *flags, "--output", path])
            result = json.loads(path.read_bytes())
            if reference is None:
                reference = result
            info = result.get("device_selection", {})
            row = dict(wall=wall, train=result["training_seconds"], selection=info.get("calibration_seconds", 0.),
                       devices=result["devices"], source=info.get("source"), reason=info.get("reason"),
                       loss=result["validation"]["loss"])
            rows[mode] = row
            (work / "timings.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
            verify(reference, result, 2e-4)
            if mode in ("forced", "cached") and row["source"] != {"forced": "measured", "cached": "cache"}[mode]:
                raise ValueError(f"Unexpected control path {mode}")
            if mode == "prior" and row["reason"] != "estimated_cost_exceeds_savings":
                raise ValueError("Expected an explicit cost veto")
        best = min(rows[k]["wall"] for k, _ in fixed)
        gap = {k: rows[k]["wall"] / best - 1. for k, _ in adaptive}
        results.append(dict(steps=steps, seed=seed, length_cycle=lengths, runs=rows, relative_gap=gap,
                            source_sha256=reference["source_sha256"]["forest_p._device_selection"],
                            fixture=reference["fixture_identity"]))
        summary = {k: dict(median=median(r["relative_gap"][k] for r in results),
                           worst=max(r["relative_gap"][k] for r in results)) for k, _ in adaptive}
        report = dict(accelerator=accelerator, cases=results, relative_gap=summary)
        if with_prior:
            report["prior"] = dict(probe_cost_seconds=6, saving_per_run_seconds=2)
        (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(seed, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--with-prior", action="store_true", help="Run the separate 512-step cost-estimate check.")
    args = parser.parse_args()
    compare(args.output, args.accelerator, with_prior=args.with_prior)
