"""Alternating paired tests of an optional historical split on a local pair.

Three manual launches form the initial history. After that, both the
ordinary and the adaptive runs participate in real history feedback.
Report abstentions as well as applied changes. No process timing cache.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify


def measure(folder, steps=12, pairs=6, seed_start=51701, batch=64):
    folder.mkdir(parents=True, exist_ok=False)
    fixed = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", folder / "private",
             "--fixed-ranks", 0, 1]
    summary = dict(tolerance=.0002, steps=steps, batch=batch, cases=[])
    for i in range(3 + pairs):
        seed = seed_start + i
        work = folder / str(seed)
        work.mkdir()
        job = ["--batch", batch, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
               "--fixture", work / "input.pt"]
        run([*job, "--make-fixture"])
        order = ["collect"] if i < 3 else ["ordinary", "adaptive"]
        if i % 2:
            order.reverse()
        rows, ref = {}, None
        for name in order:
            path = work / (name + ".json")
            flags = ["--reuse-first-batch"] if name == "adaptive" else []
            wall = run([*job, *fixed, *flags, "--output", path])
            result = json.loads(path.read_bytes())
            ref = ref or result
            if [d.split(":")[0] for d in result["devices"]] not in (["mps", "cpu"], ["cuda", "cpu"]):
                raise ValueError("This comparison requires one local accelerator and a CPU")
            delta = verify(ref, result, summary["tolerance"])
            selection = result["device_selection"]
            first, *later = result["history"]
            if any("partition_hint" in step for step in later):
                raise ValueError("A historical split leaked beyond the initial update")
            hint = first.get("partition_hint")
            if name != "adaptive" and hint:
                raise ValueError("A control run applied a historical split")
            if hint and hint["applied"] and first["allocations"] != hint["allocations"]:
                raise ValueError("Applied partition disagrees with actual work")
            rows[name] = dict(devices=result["devices"], wall_s=wall, training_s=result["training_seconds"],
                              first_step_s=first["rank0_trainer_step_seconds"], times_s=first["times_s"],
                              allocations=first["allocations"], loss=result["validation"]["loss"], loss_delta=delta,
                              reason=selection.get("partition_reason"), hint=hint)
        case = dict(seed=seed, runs=rows, fixture=ref["fixture_identity"],
                    source_sha256=sha256(json.dumps(ref["source_sha256"], sort_keys=True).encode()).hexdigest())
        if i >= 3:
            case["relative_gap"] = {k: rows["adaptive"][k] / rows["ordinary"][k] - 1
                                    for k in ("first_step_s", "training_s", "wall_s")}
        summary["cases"].append(case)
        held_out = summary["cases"][3:]
        if held_out:
            summary["applied"] = sum(bool((c["runs"]["adaptive"]["hint"] or {}).get("applied")) for c in held_out)
            summary["median_gap"] = {k: median(c["relative_gap"][k] for c in held_out)
                                     for k in case["relative_gap"]}
        (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        print(seed, [(n, r["allocations"], round(r["first_step_s"], 3), r["reason"]) for n, r in rows.items()],
              flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=51701)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if min(args.pairs, args.steps, args.batch) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    measure(args.output, args.steps, args.pairs, args.seed, args.batch)
