"""Test learned calibration costs on held-out budgets with no timing cache.

First measure two 128-step jobs using explicit calibration. Alternate launch
order across fresh 512-step jobs. Charge the full cost of each completed
process and keep the cost of generating observations visible separately.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify


def measure(folder, accelerator, seeds=(51603, 51604)):
    folder.mkdir(parents=True, exist_ok=False)
    cap = 16 if accelerator == "mps" else 32
    auto = ["--mode", "cluster", "--device-policy", "auto"]
    evidence = ["--history-dir", folder / "history"]
    methods = dict(single=["--mode", "native", "--devices", accelerator, "--microbatches", cap],
                   joint=["--mode", "cluster", "--expect-devices", accelerator.split(":")[0] + ",cpu"],
                   cold=auto, learned=[*auto, *evidence], collect=[*auto, *evidence, "--calibrate"])
    summary = dict(accelerator=accelerator, tolerance=.0002, cases=[])
    for i, seed in enumerate((51601, 51602, *seeds)):
        collect = i < 2
        work = folder / str(seed)
        work.mkdir()
        steps = 128 if collect else 512
        job = ["--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
               "--fixture", work / "input.pt"]
        run([*job, "--make-fixture"])
        order = ["collect"] if collect else ["learned", "joint", "single", "cold"]
        if i % 2:
            order.reverse()
        rows, ref = {}, None
        for name in order:
            dest = work / (name + ".json")
            wall = run([*job, *methods[name], "--output", dest])
            result = json.loads(dest.read_bytes())
            ref = ref or result
            delta = verify(ref, result, summary["tolerance"])
            sel = result.get("device_selection", {})
            if name in ("collect", "cold") and sel.get("source") != "measured":
                raise ValueError("Expected fresh calibration")
            if name == "learned" and sel["plan"]["cost_source"] != "history":
                raise ValueError("No independent historical calibration evidence")
            rows[name] = dict(wall_s=wall, training_s=result["training_seconds"], loss=result["validation"]["loss"],
                              devices=result["devices"], loss_delta=delta,
                              selection_s=sel.get("calibration_seconds", 0.), source=sel.get("source"),
                              reason=sel.get("reason"), plan=sel.get("plan"), candidates=sel.get("candidates"))
            (work / "timings.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
        case = dict(seed=seed, steps=steps, fixture=ref["fixture_identity"], runs=rows,
                    source_sha256=sha256(json.dumps(ref["source_sha256"], sort_keys=True).encode()).hexdigest())
        if not collect:
            best = min(rows[m]["wall_s"] for m in ("single", "joint"))
            case["relative_gap"] = {m: rows[m]["wall_s"] / best - 1 for m in ("learned", "cold")}
        summary["cases"].append(case)
        (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        print(seed, [(m, r["source"], round(r["wall_s"], 3)) for m, r in rows.items()], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args()
    measure(args.output, args.accelerator)
