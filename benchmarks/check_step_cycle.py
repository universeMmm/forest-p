"""Verify the two-order TinyDecoder cycle study, including every worker's token count."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_budget import _automatic, _phases, _selection, _summarize
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _choice(row, name, steps, accelerator, cycle, frozen, keys):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_step_cycle import AUTO, BUDGET, COLLECT_BUDGET, FULL
    from forest_p._device_selection import AutoDevices

    copied = name in ("guard", "cache", "zero")
    if copied:
        original, baseline = frozen[cycle]
        _same(row["snapshot"], dict(history_sha256=baseline["history_sha256"],
                                    cache_sha256=baseline["cache_sha256"] if name == "cache" else None),
              "copied evidence")
    else:
        _require("snapshot" not in row, "Unexpected prior evidence")
    if name not in AUTO:
        return _selection(row, name, steps, accelerator, set())
    _require(row["forest_p_operators_enabled_in_training"] is True, "Unexpected operator setting")
    budget = COLLECT_BUDGET if name in FULL else BUDGET if name == "guard" else 0.
    labels = () if name == "prefix" else cycle
    policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                         cache_dir="C", history_dir="H", guard_probe_budget=True, probe_budget_seconds=budget,
                         step_cycle=labels, max_probe_fraction=None if budget else .25)
    costs = [(original["stored"]["steps"], original["selection_s"])] if name == "guard" else []
    details = _automatic(row, name, policy, accelerator, keys.setdefault((cycle, bool(labels)), set()),
                         previous=int(copied), costs=costs, reused=original if name == "cache" else None)
    decision = row["device_selection"]
    if name in FULL:
        _require(row["source"] == "measured" and details["cache_written"], "Incomplete trial")
    if labels:
        # The protocol has seven of each length. Audit the concrete indices
        # independently of the planner used to replay the decision.
        _same(decision["plan"]["step_cycle"],
              dict(covered=True, distinct=2, indices=[0, 1, 2, 7, 8, 9],
                   classes=[0, 0, 0, 1, 1, 1], counts=[steps // 2] * 2), "probe steps")
    indices = [0, 1, 2, 7, 8, 9] if labels else list(range(6))
    if decision["candidates"]:
        details["sampled_indices"] = indices
        details["sampled_lengths"] = [cycle[i] for i in indices]
        details["projections_s"] = [c["projected_seconds"] for c in decision["candidates"]]
        details["projected_training_s"] = [
            c["projected_seconds"] - c["setup_seconds"] - c["root_cost_seconds"]
            for c in decision["candidates"]
        ]
    return details


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG, _metrics, _same
    from benchmarks.run_step_cycle import AUTO, BUDGET, CASES, COLLECT_BUDGET, PROTOCOL, TOLERANCE

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unexpected accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "baselines")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, collect_budget_seconds=COLLECT_BUDGET, complete=True),
          "protocol or incomplete study")
    _require(type(data["cases"]) is list and len(data["cases"]) == len(CASES)
             and type(data["baselines"]) is list and len(data["baselines"]) == 2, "Missing jobs or snapshots")
    frozen, keys = {}, {}
    shared, inputs, weights = set(), set(), set()
    acquisition, comparisons = [], []
    for case, (seed, steps, cycle, order) in zip(data["cases"], CASES, strict=True):
        runs, fixture = case["runs"], case["fixture"]
        _same([case["seed"], case["steps"], case["cycle"], case["order"], list(runs)],
              [seed, steps, list(cycle), list(order), list(order)], "job order, steps or cycle")
        _same(case["workload_config"], CONFIG, "model")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, steps=steps, fused=False, foreach=False), "optimizer")
        lengths = [cycle[i % len(cycle)] for i in range(steps)]
        _require(fixture["lengths"] == sha256(json.dumps(lengths).encode()).hexdigest(), "Wrong length manifest")
        for field in ("train", "valid", "initial_weights", "corpus"):
            _hash(fixture[field], field)
        _hash(case["source_sha256"], "source")
        shared.add((case["source_sha256"], fixture["corpus"], fixture["valid"]))
        weights.add(fixture["initial_weights"])
        inputs.add(fixture["train"])
        result = {}
        for name, row in runs.items():
            _metrics(row, steps, accelerator, runs[order[0]]["loss"], lengths=lengths)
            _phases(row)
            extra = _choice(row, name, steps, accelerator, cycle, frozen, keys)
            result[name] = dict(wall_s=row["wall_s"], selection_s=row["selection_s"], training_s=row["training_s"],
                                devices=row["devices"], source=row["source"] or "fixed", loss=row["loss"], **extra)
        if order == ("collect",):
            base = data["baselines"][len(frozen)]
            _hash(base["history_sha256"], "history snapshot")
            _same(base, dict(history_sha256=base["history_sha256"], **runs["collect"]["cache"]), "original snapshot")
            frozen[cycle] = runs["collect"], base
            acquisition.append(dict(seed=seed, steps=steps, **result["collect"]))
            continue
        losses = [row["loss"] for row in result.values()]
        gap = max(losses) - min(losses)
        _require(gap <= TOLERANCE, "Pairwise validation failed")
        controls = {tuple(row["devices"]): name for name, row in result.items() if name not in AUTO}
        best = min(controls.values(), key=lambda name: result[name]["wall_s"])
        for row in result.values():
            reference = controls[tuple(row["devices"])]
            row.update(fixed_match=reference, gap_percent=100 * (row["wall_s"] / result[best]["wall_s"] - 1))
        # Compare every candidate with the corresponding fixed training phase.
        # Device choice and time spent probing are evaluated separately above.
        for name in ("prefix", "cycle", "cache"):
            result[name]["training_error_percent"] = {
                ref: 100 * (estimate / result[ref]["training_s"] - 1)
                for ref, estimate in zip(("single", "cpu", "joint"), result[name]["projected_training_s"], strict=True)
            }
        comparisons.append(dict(seed=seed, steps=steps, cycle=list(cycle), tokens=sum(lengths) * 64,
                                best_fixed=best, validation_difference=gap, runs=result))
    _require(len(shared) == 1 and len(inputs) == len(weights) == len(CASES), "Changed source or reused fixture")
    _require(len({b["history_sha256"] for b in data["baselines"]}) == 2, "Same history for both cycles")
    _require(len(keys) == 4 and all(len(group) == 1 for group in keys.values())
             and len(set.union(*keys.values())) == 4, "Unisolated cycle or prefix evidence")
    errors = {}
    for name in ("prefix", "cycle", "cache"):
        values = [abs(v) for case in comparisons for v in case["runs"][name]["training_error_percent"].values()]
        errors[name] = dict(samples=len(values), median_absolute_percent=median(values), worst_absolute_percent=max(values))
    return dict(complete=True, accelerator=accelerator, acquisition=acquisition, comparisons=comparisons,
                projection_errors=errors,
                training_runs=sum(len(c["runs"]) for c in data["cases"]), summary=_summarize(comparisons),
                max_validation_difference=max(c["validation_difference"] for c in comparisons))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed cycle report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("step-cycle-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
