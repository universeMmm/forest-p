"""Compare the live TinyDecoder learner, its exact replay and fixed operator dispatch on MPS."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_orchestration import paired_summary, run_arm
from benchmarks.train import checked_data


def policy_probes(run):
    if run["arm"] == "static":
        return 0
    workloads = run["policy"]["workloads"]
    if not workloads or any(type(w.get("challenger_steps")) is not int
                            or not 0 <= w["challenger_steps"] <= w["steps"] for w in workloads):
        raise ValueError("Current policy is missing a valid per-workload challenger step count")
    return sum(w["challenger_steps"] for w in workloads)


def matched_group(args, seed, index, output):
    live = run_arm(args, seed, "capture", output)
    runs = {"online": live}
    for arm in (("dynamic", "static") if index % 2 == 0 else ("static", "dynamic")):
        runs["replay" if arm == "dynamic" else "fixed"] = run_arm(args, seed, arm, output)
    trace = live["matched"]
    probes = len(trace["attribution"]["challenger_steps"])
    report_probes = policy_probes(live)
    if probes != report_probes:
        raise ValueError(f"Physical challenger steps and training report differ for seed {seed}")
    if trace["route_sha256"] != runs["replay"]["matched"]["route_sha256"]:
        raise ValueError(f"Exact online routes were not reproduced for seed {seed}")
    return runs


def ordinary_order(index, previous, previous_product=False):
    if previous_product:
        # Shift a Williams row over five arms and include each row's reverse.
        # In each successive pair of seeds every head-to-head swaps order.
        labels = ("fixed", "previous_online", "online", "previous_fixed", "previous")
        offset = (index // 2) % len(labels)
        row = tuple(labels[(arm + offset) % len(labels)] for arm in (0, 1, 4, 2, 3))
        return row[::-1] if index % 2 else row
    if previous:
        # Each arm occupies each position twice per six seeds. Reverse successive
        # pairs to balance which of fixed and current runs first across time.
        orders = list(permutations(("fixed", "online", "previous")))
        return orders[(0, 5, 1, 3, 4, 2)[index % 6]]
    return ("fixed", "online") if index % 2 == 0 else ("online", "fixed")


def ordinary_group(args, seed, index, output):
    runs = {}
    for label in ordinary_order(index, args.previous_pythonpath is not None, args.previous_product_pythonpath):
        options, directory = args, output
        if label == "previous":
            directory = output / "previous"
        elif label in ("previous_online", "previous_fixed"):
            options = argparse.Namespace(**vars(args))
            options.previous_pythonpath = args.previous_product_pythonpath
            directory = output / "previous-product"
        arm = "static" if label in ("fixed", "previous_fixed") else "dynamic"
        runs[label] = run_arm(options, seed, arm, directory, old_capture=directory != output)
    return runs


def source_snapshot(pythonpath):
    files = (pythonpath / "forest_p").glob("*.py")
    return {file.name: sha256(file.read_bytes()).hexdigest() for file in sorted(files)}


def kernel_changes(original, hybrid, current):
    """The hybrid must contain the old learner and all the current Metal kernels."""
    files = original.keys() | hybrid.keys() | current.keys()
    changed = sorted(name for name in files if original.get(name) != hybrid.get(name))
    if not changed or any(not name.startswith("_mps") for name in changed):
        raise ValueError("The hybrid must differ from the old product only in Metal kernel sources")
    for name in files:
        if (name not in {"_automatic_training.py", "_orchestration.py", "_drift.py", "_torch_ops.py"}
                and hybrid.get(name) != current.get(name)):
            raise ValueError(f"The hybrid and current product differ outside the controller: {name}")
    return changed


def summary(matched, ordinary, builds=None):
    contrasts = {}
    for baseline, candidate in (("fixed", "online"), ("replay", "online"), ("fixed", "replay")):
        contrasts[f"matched_{candidate}_over_{baseline}"] = paired_summary(matched, baseline, candidate)
    contrasts["ordinary_online_over_fixed"] = paired_summary(ordinary, "fixed", "online")
    if "previous" in ordinary[0]:
        contrasts["ordinary_online_over_previous"] = paired_summary(ordinary, "previous", "online",
                                                                    ordinary_builds=True)
    design = {}
    if builds is not None:
        kernels = kernel_changes(builds["original"], builds["hybrid"], builds["current"])
        for runs in ordinary:
            for arm, run in runs.items():
                expected = {"previous": "hybrid", "previous_online": "original",
                            "previous_fixed": "original"}.get(arm, "current")
                if run["package_source_sha256"] != builds[expected]:
                    raise ValueError(f"Unexpected package source for {arm}, seed {run['seed']}")
        for baseline, candidate in (("previous_fixed", "fixed"), ("previous_online", "previous"),
                                    ("previous_online", "online")):
            contrasts[f"ordinary_{candidate}_over_{baseline}"] = paired_summary(
                ordinary, baseline, candidate, kernel_files=kernels)
        contrasts["ordinary_previous_online_over_previous_fixed"] = paired_summary(
            ordinary, "previous_fixed", "previous_online")
        design = dict(kernel_files=kernels, package_source_sha256=builds,
                      orders=[list(runs) for runs in ordinary],
                      positions=[dict(Counter(arms)) for arms in zip(*ordinary)])
    counters = []
    for trace, normal in zip(matched, ordinary):
        audit = trace["online"]["matched"]
        probes = audit["attribution"]["challenger_steps"]
        for key in ("seed", "initial_weights_sha256", "actual_batches_sha256", "external_sync_steps",
                    "model_source_sha256", "package_source_sha256", "variable_batches"):
            if normal["online"][key] != trace["online"][key]:
                raise ValueError(f"Unmatched {key} between ordinary and instrumented training")
        counters.append(dict(seed=trace["online"]["seed"], matched_online_challenger_steps=probes,
                             matched_replay_mirrored_steps=len(probes), fixed_challenger_steps=0,
                             ordinary_online_challenger_steps=policy_probes(normal["online"]),
                             policy_events=audit["policy_events"], common_events=audit["common_events"],
                             calibration_barriers=audit["calibration_barriers"],
                             external_sync_steps=trace["online"]["external_sync_steps"],
                             timing_sha256=audit["timing_sha256"], route_sha256=audit["route_sha256"]))
        if builds is not None:
            counters[-1]["ordinary_challenger_steps_by_arm"] = {arm: policy_probes(run)
                                                                 for arm, run in normal.items()}
    return dict(comparisons=contrasts, counters=counters,
                **({"ordinary_design": design} if design else {}),
                quality_check_passed=all(record["quality_check_passed"] for record in contrasts.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new result directory")
    parser.add_argument("--steps", default=384, type=int)
    parser.add_argument("--tail-steps", default=64, type=int)
    parser.add_argument("--pairs", default=12, type=int)
    parser.add_argument("--seed", default=101, type=int)
    parser.add_argument("--previous-pythonpath", type=Path,
                        help="optional older package source for a third ordinary-training control")
    parser.add_argument("--previous-product-pythonpath", type=Path,
                        help="also run the old product fixed and online; --previous-pythonpath must then "
                             "contain the old controller with the current kernels")
    args = parser.parse_args()
    if args.pairs < 1 or args.steps < 8 or not 0 < args.tail_steps < args.steps:
        parser.error("require at least one seed, eight steps and 0 < tail-steps < steps")
    if args.previous_pythonpath and not (args.previous_pythonpath / "forest_p/__init__.py").is_file():
        parser.error("--previous-pythonpath must contain forest_p/__init__.py")
    builds = None
    if args.previous_product_pythonpath:
        if not args.previous_pythonpath or not (args.previous_product_pythonpath / "forest_p/__init__.py").is_file():
            parser.error("--previous-product-pythonpath requires both original and hybrid package sources")
        builds = {name: source_snapshot(path) for name, path in (
            ("original", args.previous_product_pythonpath), ("hybrid", args.previous_pythonpath),
            ("current", Path(__file__).resolve().parents[1] / "python"))}
        kernel_changes(builds["original"], builds["hybrid"], builds["current"])
    checked_data(args.data.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    trace_dir, normal_dir = args.output / "matched", args.output / "ordinary"
    trace_dir.mkdir()
    normal_dir.mkdir()
    if args.previous_pythonpath:
        (normal_dir / "previous").mkdir()
    if builds:
        (normal_dir / "previous-product").mkdir()
    args.device = "mps"
    args.variable_length = args.native_validation = args.verify_hooks = True
    ordinary = argparse.Namespace(**vars(args), matched_events=False, indexed_trace=False)
    traced = argparse.Namespace(**vars(args), matched_events=True, indexed_trace=True)

    warm_dir = args.output / "preheat"
    warm_dir.mkdir()
    warm = argparse.Namespace(**vars(ordinary))
    warm.steps = min(64, args.steps)
    warm.tail_steps = warm.steps // 2
    run_arm(warm, args.seed - 1, "dynamic", warm_dir)
    if builds:
        warm.previous_pythonpath = args.previous_product_pythonpath
        (warm_dir / "previous-product").mkdir()
        run_arm(warm, args.seed - 1, "dynamic", warm_dir / "previous-product", old_capture=True)
    matched_runs, normal_runs = [], []
    for index in range(args.pairs):
        seed = args.seed + index
        # Flip protocol order every two seeds, independently of replay order.
        # Each of the six ordinary orders runs first once and last once in 12 seeds.
        ordinary_first = index // 2 % 2 == 1
        if ordinary_first:
            normal_runs.append(ordinary_group(ordinary, seed, index, normal_dir))
        matched_runs.append(matched_group(traced, seed, index, trace_dir))
        if not ordinary_first:
            normal_runs.append(ordinary_group(ordinary, seed, index, normal_dir))
    result = summary(matched_runs, normal_runs, builds)
    body = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(body + "\n", encoding="utf-8")
    print(body)
    if not result["quality_check_passed"]:
        raise SystemExit("Paired validation loss difference exceeded the threshold")


if __name__ == "__main__":
    main()
