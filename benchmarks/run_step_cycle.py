"""Compare prefix and cycle probes with two orders of short and long batches.

Share only summary.json. Each job gets its own interpreter, and each reuse
arm gets an independent copy of one calibration from its matching cycle.
Fixture preparation, copying and verification are outside the job timer.
"""
import argparse
import math
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_cpu_load import TOLERANCE
from benchmarks.run_probe_budget import _feedback, _flags as _fixed_flags, _phases
from benchmarks.run_probe_history import BUDGET, COLLECT_BUDGET, _baseline, _cache_feedback, _prepare
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "tiny-step-cycle-v1"
CYCLE = (16,) * 7 + (128,) * 7
REVERSE = CYCLE[::-1]
ARMS = ("single", "cpu", "joint", "prefix", "cycle", "cache", "guard", "zero")
CASES = ((54300, 28, CYCLE, ("collect",)), (54310, 28, REVERSE, ("collect",)),
         (54301, 112, CYCLE, ARMS), (54302, 112, REVERSE, ARMS[::-1]))
FULL = ("collect", "prefix", "cycle")
AUTO = (*FULL, "cache", "guard", "zero")


def _flags(work, accelerator, method, steps, frozen):
    if method not in AUTO:
        return _fixed_flags(work, accelerator, method), None
    if method in FULL:
        private = work / method
        private.mkdir()
        for name in ("history", "cache"):
            (private / name).mkdir()
        flags = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", private / "history",
                 "--selection-cache", private / "cache", "--calibrate", "--guard-probe-budget",
                 "--probe-budget-seconds", COLLECT_BUDGET]
        if method == "prefix":
            flags.append("--prefix-probes")
        return flags, None
    flags, snapshot = _prepare(work, method, steps, *frozen)
    if method == "guard":
        flags.append("--calibrate")
    return flags, snapshot


def _allocations(workers, lengths):
    """Recover each global partition, including any empty worker intervals."""
    if not workers or any(len(w["microbatch_ranges"]) != len(lengths) for w in workers):
        raise ValueError("Missing worker or wrong microbatch history length")
    matrix = []
    for step in range(len(lengths)):
        cursor, allocation = 0, []
        for worker in workers:
            start = cursor
            for first, last in worker["microbatch_ranges"][step]:
                if type(first) is not int or type(last) is not int or first != cursor or last <= first:
                    raise ValueError("Incomplete or overlapping global microbatch ranges")
                cursor = last
            allocation.append(cursor - start)
        if cursor != 64:
            raise ValueError("Wrong global batch size")
        matrix.append(allocation)
    for rank, worker in enumerate(workers):
        samples = [row[rank] for row in matrix]
        tokens = sum(n * length for n, length in zip(samples, lengths, strict=True))
        if worker["samples"] != sum(samples) or worker["tokens"] != tokens:
            raise ValueError("Worker sample or token totals differ from observed microbatches")
    return matrix


def _summary(result, wall, method, accelerator, seed, steps, cycle, delta):
    workers, devices = result["workers"], result["devices"]
    lengths = [cycle[i % len(cycle)] for i in range(steps)]
    training = result["training_seconds"]
    if not (0 < training <= wall < math.inf and result["seed"] == seed and result["steps"] == steps
            and result["batch"] == 64 and result["precision"] == "float32" and result["cpu_threads"] == 4
            and result["workload_config"]["layers"] == 4 and result["sequence_lengths"] == lengths
            and result["samples"] == steps * 64 and result["tokens"] == 64 * sum(lengths)
            and devices == [w["device"] for w in workers] and result["validation"]["device"] == "cpu"
            and result["forest_p_operators_enabled_in_training"] is True):
        raise ValueError(f"{seed} {method} inconsistent workload, training settings or timing")
    matrix = _allocations(workers, lengths)
    decision = result.get("device_selection")
    if method in AUTO:
        roster = [r["device"] for r in decision["roster"]]
        if roster != [accelerator, "cpu"] or devices != [roster[i] for i in decision["selected_ranks"]]:
            raise ValueError("Unexpected candidate devices or selection")
        if method in FULL and (decision["source"] != "measured" or decision["plan"]["completed_candidates"] != 3):
            raise ValueError("Expected all three candidate measurements")
    else:
        expected = {"single": [accelerator], "cpu": ["cpu"], "joint": [accelerator, "cpu"]}
        if decision is not None or devices != expected[method]:
            raise ValueError("Unexpected fixed devices or selection")
    return dict(wall_s=wall, training_s=training, selection_s=(decision or {}).get("calibration_seconds", 0.),
                source=(decision or {}).get("source"), device_selection=decision, devices=devices,
                microbatches=result["microbatches"], cpu_threads_by_rank=result["cpu_threads_by_rank"],
                loss=result["validation"]["loss"], loss_delta=delta, validation=result["validation"],
                samples=result["samples"], samples_by_worker=[w["samples"] for w in workers], samples_per_step=matrix,
                tokens=result["tokens"], tokens_by_worker=[w["tokens"] for w in workers],
                tokens_per_second=result["tokens_per_second"], final_weights_sha256=result["final_weights_sha256"],
                forest_p_operators_enabled_in_training=True)


def measure(folder, accelerator):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, collect_budget_seconds=COLLECT_BUDGET,
                baselines=[], complete=False, cases=[])
    frozen = {}

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, cycle, order in CASES:
        work = folder / str(seed)
        work.mkdir()
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed, "--cpu-threads", 4,
                "--length-cycle", ",".join(map(str, cycle)), "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"])
        case = dict(seed=seed, steps=steps, cycle=list(cycle), order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method + ".json")
            flags, snapshot = _flags(work, accelerator, method, steps, frozen.get(cycle))
            command = [*args, *flags, "--trace-phases", "--output", dest]
            started = time.perf_counter()
            wall = run(command)
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            row = _summary(result, wall, method, accelerator, seed, steps, cycle, delta)
            case["runs"][method] = row
            try:
                row["phases_s"] = _phases(result["phase_clock"], started, wall, row["training_s"])
                if method in AUTO:
                    row["history_write"] = result["history_write"]
                    if snapshot is not None:
                        row["snapshot"] = snapshot
                    decision = row["device_selection"]
                    key = decision["history_key"]
                    if method not in ("collect", "prefix") and key != frozen[cycle][1]["device_selection"]["history_key"]:
                        raise ValueError("Cycle identity changed across training budgets")
                    if method == "cache":
                        _cache_feedback(row, work / method, frozen[cycle][1])
                    else:
                        _feedback(row, work / method, previous=int(snapshot is not None))
                    if method == "collect":
                        if any(other["device_selection"]["history_key"] == key for _, other, _ in frozen.values()):
                            raise ValueError("Opposite cycles shared a calibration key")
                        baseline = _baseline(work / method, row)
                        frozen[cycle] = work / method, row, baseline
                        data["baselines"].append(baseline)
                    elif method == "zero" and decision["plan"]["completed_candidates"]:
                        raise ValueError("Unexpected probe with zero seconds")
                if any(_baseline(private, source) != baseline for private, source, baseline in frozen.values()):
                    raise ValueError("Original calibration snapshot changed")
                if any(abs(r["loss"] - row["loss"]) > TOLERANCE for r in case["runs"].values()):
                    raise ValueError("Pairwise validation failed")
            finally:
                save()
            print(seed, steps, method, row["source"], row["devices"], f'wall={wall:.3f}',
                  f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
    data["complete"] = True
    save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
