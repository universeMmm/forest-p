"""Collect paired real observations and check history reuse and invalidation.

For one accelerator (rank 0) plus CPU (rank 1). Each pair gets a fresh
fixture and process. The fourth seed is held out from manual evidence.
"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify


def compare(folder, steps):
    folder.mkdir(parents=True, exist_ok=False)
    observations = []
    for index, seed in enumerate(range(51401, 51405)):
        common = ["--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
                  "--fixture", folder / f"{seed}.pt"]
        run([*common, "--make-fixture"])
        modes = [("single", ["--fixed-ranks", 0]), ("joint", ["--fixed-ranks", 0, 1])]
        if index == 3:
            # Never provide control results before the held-out decision.
            modes = [("reuse", []), ("changed", ["--link-profile", "other"]), *modes]
        elif index % 2:
            modes.reverse()
        reference = None
        for name, flags in modes:
            output = folder / f"{seed}-{name}.json"
            wall = run([*common, "--mode", "cluster", "--device-policy", "auto", "--probe-budget-seconds", 0,
                        "--history-dir", folder / "private", *flags, "--output", output])
            result = json.loads(output.read_bytes())
            reference = reference or result
            delta = verify(reference, result, 2.e-4)
            info = result["device_selection"]
            if [d["device"].split(":")[0] for d in info["roster"]] not in (["mps", "cpu"], ["cuda", "cpu"]):
                raise ValueError("Use one accelerator and a CPU")
            history = info["history"]
            if name == "reuse" and sorted(o["runs"] for o in history["observations"]) != [3, 3]:
                raise ValueError("The two manual groups were not recorded correctly")
            if name == "changed" and (info["source"] != "budget" or history["observations"]):
                raise ValueError("Unexpected history on a changed link profile")
            observations.append(dict(seed=seed, mode=name, devices=result["devices"], source=info["source"],
                                     reason=history["reason"], wall_seconds=wall,
                                     loss=result["validation"]["loss"], difference=delta,
                                     evidence=history["observations"] if name == "reuse" else None))
    summary = dict(steps=steps, runs=observations, tolerance=2.e-4)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print([(r["mode"], r["source"], round(r["wall_seconds"], 3)) for r in observations[-4:]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    compare(args.output, args.steps)
