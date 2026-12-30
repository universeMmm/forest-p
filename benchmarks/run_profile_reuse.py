"""Collect two TinyDecoder calibrations and compare reuse on fresh seeds.

Each measured launch runs in a new interpreter. The timer includes selection,
training, validation, report writing and process exit. Fixture preparation and
copying the initial histories are outside that timer.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copytree
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.report import write_json_atomic


FULL = ("single", "joint", "cold", "budget", "reuse", "cache")
SHORT = ("single", "joint", "reuse")
CASES = ((52401, 128, ("collect",)), (52402, 128, ("collect",)),
         (52403, 512, FULL), (52404, 512, FULL[::-1]),
         (52405, 128, SHORT), (52406, 320, SHORT[::-1]))


def _summary(result, wall, method, accelerator, seed, steps, delta):
    samples = steps * 64
    workers, devices = result["workers"], result["devices"]
    counts = [w["samples"] for w in workers]
    tokens = [w["tokens"] for w in workers]
    training = result["training_seconds"]
    if not (0 < training <= wall < math.inf and result["seed"] == seed and result["steps"] == steps
            and result["batch"] == 64 and result["precision"] == "float32" and result["cpu_threads"] == 4
            and result["workload_config"]["layers"] == 4 and result["sequence_lengths"] == [128] * steps
            and result["samples"] == sum(counts) == samples and result["tokens"] == sum(tokens) == samples * 128
            and tokens == [n * 128 for n in counts] and devices == [w["device"] for w in workers]
            and result["validation"]["device"] == "cpu"):
        raise ValueError(f"{seed} {method} inconsistent workload, timing or worker accounting")
    selection = result.get("device_selection")
    if method in ("single", "joint"):
        expected = [accelerator] if method == "single" else [accelerator, "cpu"]
        if devices != expected or selection:
            raise ValueError(f"{seed} {method} wrong fixed devices")
    else:
        source = selection["source"]
        roster = [r["device"] for r in selection["roster"]]
        if roster != [accelerator, "cpu"] or devices != [roster[i] for i in selection["selected_ranks"]]:
            raise ValueError(f"{seed} {method} unexpected candidate devices")
        if method in ("collect", "cold") and source != "measured":
            raise ValueError(f"{seed} {method} expected a fresh calibration")
        if method == "collect" and seed == 52402 and not selection["cache_written"]:
            raise ValueError("Missing raw cache for second calibration")
        if method == "cache" and source != "cache":
            raise ValueError(f"{seed} expected a raw cache hit")
        if method in ("budget", "reuse") and (selection["plan"]["completed_candidates"]
                                              or source in ("cache", "measured")):
            raise ValueError(f"{seed} {method} expected zero probes and no raw cache")
    return dict(wall_s=wall, training_s=training, selection_s=(selection or {}).get("calibration_seconds", 0.),
                source=(selection or {}).get("source"), device_selection=selection, devices=devices,
                microbatches=result["microbatches"], cpu_threads_by_rank=result["cpu_threads_by_rank"],
                loss=result["validation"]["loss"], loss_delta=delta, validation=result["validation"],
                samples=samples, samples_by_worker=counts, tokens=result["tokens"], tokens_by_worker=tokens,
                tokens_per_second=result["tokens_per_second"], final_weights_sha256=result["final_weights_sha256"])


def measure(folder, accelerator):
    folder.mkdir(parents=True, exist_ok=False)
    history, cache = folder / "history", folder / "cache"
    auto = ["--mode", "cluster", "--device-policy", "auto"]
    zero = [*auto, "--probe-budget-seconds", 0]
    methods = dict(single=["--mode", "native", "--devices", accelerator,
                           "--microbatches", 16 if accelerator == "mps" else 32],
                   joint=["--mode", "cluster", "--expect-devices", accelerator.split(":")[0] + ",cpu"],
                   cold=auto, collect=[*auto, "--history-dir", history, "--calibrate"],
                   budget=[*zero, "--history-dir", folder / "budget"],
                   reuse=[*zero, "--history-dir", folder / "reuse", "--reuse-calibrations"])
    summary = dict(accelerator=accelerator, batch=64, cpu_threads=4, precision="float32",
                   tolerance=.0002, complete=False, cases=[])
    for index, (seed, steps, order) in enumerate(CASES):
        if index == 2:
            # The two completed collection processes have closed their stores.
            # Neither arm can see subsequent writes from the other arm.
            for arm in ("budget", "reuse"):
                copytree(history, folder / arm)
        work = folder / str(seed)
        work.mkdir()
        job = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
               "--fixture", work / "input.pt"]
        run([*job, "--make-fixture"])
        if "cache" in order:
            methods["cache"] = [*auto, "--selection-cache", copytree(cache, work / "cache")]
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        summary["cases"].append(case)
        reference = None
        for name in order:
            dest = work / (name + ".json")
            extra = ["--selection-cache", cache] if index == 1 else []
            wall = run([*job, *methods[name], *extra, "--output", dest])
            result = json.loads(dest.read_bytes())
            if reference is None:
                reference = result
                source = sha256(json.dumps(result["source_sha256"], sort_keys=True).encode()).hexdigest()
                case.update(fixture=result["fixture_identity"], source_sha256=source,
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, summary["tolerance"])
            row = _summary(result, wall, name, accelerator, seed, steps, delta)
            if any(abs(row["loss"] - other["loss"]) > summary["tolerance"] for other in case["runs"].values()):
                raise ValueError(f"{seed} {name} pairwise validation tolerance exceeded")
            case["runs"][name] = row
            summary["complete"] = index == len(CASES) - 1 and len(case["runs"]) == len(order)
            write_json_atomic(folder / "summary.json", summary, trailing_newline=True)
            print(seed, steps, name, row["source"], row["devices"], f'wall={wall:.3f}',
                  f'calibration={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for all reports and inputs")
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
