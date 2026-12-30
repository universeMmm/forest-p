"""Replay TinyDecoder calibration reuse from the compact study report, offline."""

import argparse
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.run_profile_reuse import CASES, FULL
from benchmarks.summarize_qwen_trials import _load
from forest_p._device_selection import AutoDevices, _probe_plan, _rescore_profiles, _score, _validated
from forest_p._selection_history import _batch


GROUPS = ((0,), (1,), (0, 1))
CONFIG = dict(name="tiny", layers=4, width=256, heads=4, ffn=1024, length=128)
TOLERANCE = 2.e-4


def _same(actual, expected, label):
    # Canonical JSON distinguishes true from 1, including inside rank lists.
    _require(_digest(actual) == _digest(expected), f"Unexpected {label}")


def _history(info, previous):
    """Only launches on this arm at the same budget can enter its observations."""
    groups = {}
    for row in previous:
        if row["source"] != "profiles":
            ranks = tuple(row["device_selection"]["selected_ranks"])
            groups.setdefault(ranks, []).append(row)
    observations = info["observations"]
    _same([item["ranks"] for item in observations], [list(g) for g in GROUPS if g in groups],
          "same-budget observations")
    for item in observations:
        ranks = tuple(item["ranks"])
        rows = groups[ranks]
        _integer(item["runs"], "history runs")
        _integer(item["failures"], "history failures", 0)
        _require(item["runs"] == len(rows) <= 2 and item["failures"] == 0, "Wrong history sample count")
        center, mad = item["median_seconds"], item["mad_seconds"]
        _number(center, "history median", positive=True)
        _number(mad, "history deviation")
        _require(len(rows) == 2 or mad == 0, "Single observation has nonzero deviation")
        # The store times training plus launch/cleanup, excluding selection.
        # With at most two observations, median and MAD recover the unordered times.
        times = [center] if len(rows) == 1 else [center - mad, center + mad]
        _require(any(all(r["training_s"] <= t + 1.e-9 and t <= r["wall_s"] - r["selection_s"] + 1.e-9
                         for t, r in zip(order, rows)) for order in permutations(times)),
                 "History time outside original launch")
        if len(rows) == 2:
            # The second calibration already recorded the first one's elapsed time.
            first, = rows[1]["device_selection"]["history"]["observations"]
            _require(any(math.isclose(first["median_seconds"], t, rel_tol=1.e-12) for t in times),
                     "Changed timing of the first calibration run")
        batch = _batch(item["first_batch"], len(ranks))
        _require(batch and batch == item["first_batch"] and "reference" not in batch
                 and sum(batch["allocations"]) == 64 and max(batch["times_s"]) <= rows[-1]["training_s"],
                 "Invalid first-batch evidence")
    _same(info, dict(invalidate=False, reason="insufficient_evidence" if previous else "no_history",
                     observations=observations, recommended_ranks=None), "history state")
    return observations


def _decision(row, method, seed, steps, accelerator, trials, prior, history_key):
    selection = row["device_selection"]
    if method in ("single", "joint"):
        _require(selection is None and row["source"] is None and row["selection_s"] == 0, "Fixed path selected")
        return [accelerator] if method == "single" else [accelerator, "cpu"]

    _require(row["selection_s"] > 0, "Missing selection time")
    limited = method in ("budget", "reuse")
    policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, probe_budget_seconds=0. if limited else None,
                         max_probe_fraction=None if method == "collect" else .25)
    plan = _probe_plan(policy, len(GROUPS))
    evidence = {}
    if method == "collect" or limited:
        observations = _history(selection["history"], prior)
        evidence = dict(history=selection["history"], history_key=history_key)
    if limited:
        decision = None
        if method == "reuse":
            decision, plan["profile_reuse"] = _rescore_profiles(policy, None, trials, observations)
        if decision is None:
            source = "budget"
            decision = dict(selected_ranks=[0], baseline_rank=None, candidates=[], reason=plan["skip_reason"],
                            steps=steps, probe_steps=plan["probe_steps"])
        else:
            source = "profiles"
    elif method == "cache":
        source = "cache"
        decision = _score(policy, trials[1][1]["candidates"])
    else:
        source = "measured"
        raw = [{k: c[k] for k in ("ranks", "setup_seconds", "step_seconds")} for c in selection["candidates"]]
        _validated(raw, GROUPS, policy.repeats)
        elapsed = sum(c["setup_seconds"] + sum(c["step_seconds"]) for c in raw)
        _require(elapsed <= row["selection_s"] + 1.e-8, "Candidate timings exceed fresh calibration")
        decision = _score(policy, raw)
        if method == "collect":
            trials.append((steps, dict(candidates=raw, seconds=row["selection_s"])))

    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    plan.update(candidate_count=3, completed_candidates=3 if source == "measured" else 0,
                pruned_candidates=0, overrun_seconds=0.)
    action = {"cache": "reuse", "profiles": "reuse", "budget": "direct", "measured": "probe"}[source]
    decision.update(**evidence, roster=roster, source=source, cache_written=seed == CASES[1][0],
                    plan=plan, action=action, calibration_seconds=row["selection_s"])
    _require(row["source"] == source, f"Wrong source for {method}")
    _same(selection, decision, f"{method} decision for seed {seed}")
    return [roster[i]["device"] for i in decision["selected_ranks"]]


def _metrics(row, steps, accelerator, reference, *, lengths=None, trajectory_delta=None):
    for field in ("training_s", "wall_s", "selection_s", "loss", "loss_delta", "tokens_per_second"):
        _number(row[field], field, positive=field not in ("selection_s", "loss_delta"))
    _require(row["training_s"] + row["selection_s"] <= row["wall_s"], "Invalid outer wall time")
    _hash(row["final_weights_sha256"], "final weights")
    devices = row["devices"]
    caps = {"cpu": 8, accelerator: 16 if accelerator == "mps" else 32}
    _same(row["microbatches"], [caps[d] for d in devices], "microbatch caps")
    _same(row["cpu_threads_by_rank"], [4] * len(devices), "CPU threads")
    counts = row["samples_by_worker"]
    _require(isinstance(counts, list) and len(counts) == len(devices), "Missing worker sample counts")
    for count in counts:
        _integer(count, "worker samples")
    _integer(row["tokens"], "tokens")
    _integer(row["samples"], "samples")
    _require(sum(counts) == row["samples"] == steps * 64, "Incorrect sample count")
    if lengths is None:
        tokens = [n * 128 for n in counts]
    else:
        matrix = row["samples_per_step"]
        _require(isinstance(matrix, list) and len(matrix) == steps == len(lengths), "Missing step allocations")
        for sizes in matrix:
            _require(isinstance(sizes, list) and len(sizes) == len(devices)
                     and all(type(n) is int and n >= 0 for n in sizes) and sum(sizes) == 64, "Invalid step allocation")
        columns = list(zip(*matrix, strict=True))
        _same(counts, [sum(column) for column in columns], "sample totals")
        tokens = [sum(n * length for n, length in zip(column, lengths, strict=True)) for column in columns]
    _require(row["tokens"] == sum(tokens), "Incorrect token count")
    _same(row["tokens_by_worker"], tokens, "worker tokens")
    _require(math.isclose(row["tokens_per_second"], row["tokens"] / row["training_s"], rel_tol=1.e-12),
             "Invalid measured throughput")
    _same(row["validation"], dict(loss=row["loss"], tokens=2048, device="cpu", cpu_threads=4, operators="native"),
          "validation configuration or loss")
    expected_delta = abs(reference - row["loss"]) if trajectory_delta is None else trajectory_delta
    _require(row["loss_delta"] == expected_delta, "Incorrect loss difference")


def _replay(data):
    _digest(data)  # Also reject non-finite values in directly supplied Python objects.
    accelerator = data["accelerator"]
    _integer(data["batch"], "batch")
    _integer(data["cpu_threads"], "CPU threads")
    _require(data["complete"] is True and accelerator in ("mps", "cuda:0")
             and data["batch"] == 64 and data["cpu_threads"] == 4 and data["precision"] == "float32"
             and data["tolerance"] == TOLERANCE, "Invalid or incomplete study")
    _require(isinstance(data["cases"], list) and len(data["cases"]) == len(CASES), "Expected all study groups")
    history_key = data["cases"][0]["runs"]["collect"]["device_selection"]["history_key"]
    _hash(history_key, "history key")
    cases, trials, previous = [], [], {}
    shared, training, weights = set(), set(), set()
    calibration = collection = all_calibration = 0.
    for case, (seed, steps, order) in zip(data["cases"], CASES, strict=True):
        runs = case["runs"]
        _integer(case["seed"], "seed")
        _integer(case["steps"], "steps")
        _require(case["seed"] == seed and case["steps"] == steps and case["order"] == list(order)
                 and list(runs) == list(order), "Incorrect launch order, seed, steps or missing runs")
        _same(case["workload_config"], CONFIG, "TinyDecoder configuration")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False, steps=steps),
              "optimizer")
        _hash(case["source_sha256"], "source")
        fixture = case["fixture"]
        for k in ("corpus", "train", "valid", "initial_weights"):
            _hash(fixture[k], k)
        shared.add((case["source_sha256"], fixture["corpus"], fixture["valid"]))
        training.add(fixture["train"])
        weights.add(fixture["initial_weights"])
        reference = runs[order[0]]["loss"]
        for name in order:
            row = runs[name]
            _metrics(row, steps, accelerator, reference)
            prior = previous.setdefault((name, steps), [])
            devices = _decision(row, name, seed, steps, accelerator, trials, prior, history_key)
            _same(row["devices"], devices, f"{name} devices")
            if name == "collect":
                collection += row["wall_s"]
                calibration += row["selection_s"]
                # Both copies begin with just the two collection launches.
                for arm in ("collect", "reuse", "budget"):
                    previous.setdefault((arm, steps), []).append(row)
            elif name in ("budget", "reuse"):
                prior.append(row)
            if row["source"] == "measured":
                all_calibration += row["selection_s"]
        losses = [row["loss"] for row in runs.values()]
        spread = max(losses) - min(losses)
        _require(spread <= TOLERANCE, f"Pairwise validation quality failed for seed {seed}")
        best = min(("single", "joint"), key=lambda m: runs[m]["wall_s"]) if "single" in runs else None
        results = {}
        for method, row in runs.items():
            gap = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1) if best else None
            results[method] = dict(wall_s=row["wall_s"], selection_s=row["selection_s"],
                                   devices=row["devices"], source=row["source"] or "fixed", gap_percent=gap)
            if method == "reuse":
                results[method]["profile_reason"] = row["device_selection"]["plan"]["profile_reuse"]["reason"]
        cases.append(dict(seed=seed, steps=steps, best_fixed=best, runs=results, validation_difference=spread))
    _require(len(shared) == 1 and len(training) == len(weights) == len(CASES),
             "Source, corpus or validation changed, or a fresh seed reused inputs")
    summary = {}
    for name in FULL:
        gaps = [c["runs"][name]["gap_percent"] for c in cases if c["steps"] == 512]
        summary[name] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps))
    return dict(cases=cases, summary_512=summary, calibration_s=calibration, collection_s=collection,
                all_calibration_s=all_calibration,
                max_validation_difference=max(c["validation_difference"] for c in cases))


def replay(data):
    """Reject malformed studies and recompute each decision from prior evidence only."""
    try:
        return _replay(data)
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid profile study ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("profiles-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
