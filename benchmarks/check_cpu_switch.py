"""Replay the bounded TinyDecoder CPU switch study, including unsuccessful trials.

total_s sums training subprocess wall times. It excludes fixture creation,
external observations and competition setup. by_load groups four-arm comparisons
by the checked selector's observation, which can differ from external pressure.
"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _integer, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _replay(data):
    from benchmarks.check_cpu_load import _checked_case, _costs, _same, _summary
    from benchmarks.run_cpu_switch import CASES, COLLECT, PROTOCOL, TOLERANCE, _candidate
    from forest_p._device_selection import AutoDevices, _rescore_profiles

    accelerator, workers, status = data["accelerator"], data["workers"], data["status"]
    _integer(workers, "competition worker count")
    _hash(data["context"], "environment")
    _require(status in ("ready", "compared", "no_switch") and data["complete"] is (status != "ready"),
             "Incomplete CPU switch study")
    _require(data["protocol"] == PROTOCOL and accelerator in ("mps", "cuda:0")
             and data["precision"] == "float32" and data["tolerance"] == TOLERANCE, "Invalid study settings")
    _same([data["batch"], data["cpu_threads"]], [64, 4], "batch or CPU threads")
    cases = data["cases"]
    count = len(cases) - (len(CASES) if status == "compared" else 0)
    _require(type(cases) is list and 1 <= count <= len(COLLECT), "Missing or extra cases")
    frozen = dict(data, cases=cases[:count], complete=status == "no_switch",
                  status="no_switch" if status == "no_switch" else "ready")
    receipt = frozen.pop("collection_digest")
    _require(receipt == _digest(frozen), "Collection receipt changed")
    cpus, shared, inputs, weights = set(), set(), set(), set()
    attempts, comparisons, profiles = [], [], []
    chosen, cached = None, None
    for seed, case in zip(COLLECT[:count], cases[:count], strict=True):
        _require(chosen is None, "Collection must stop at the first eligible joint profile")
        results, cached, _ = _checked_case(case, seed, False, ("collect",), 128, accelerator, workers,
                                           cpus, None, shared, inputs, weights)
        row = case["runs"]["collect"]
        _hash(case["fixture_sha256"], "calibration input")
        if cached is None:
            _require(case["cache_sha256"] is None, "Unusable calibration wrote a cache")
        else:
            _hash(case["cache_sha256"], "calibration cache")
            profiles.append((128, dict(candidates=cached, seconds=row["selection_s"])))
        candidate = _candidate(row)
        _same(case["candidate"], candidate, "budget projections")
        if candidate["steps"] is not None:
            chosen = dict(seed=seed, steps=candidate["steps"])
        attempts.append(dict(seed=seed, training_s=row["training_s"], loss=row["loss"],
                             **candidate, **results["collect"]))
    _same(data["chosen"], chosen, "calibration or budget")
    _require(data["cache_sha256"] == cases[count - 1]["cache_sha256"], "Wrong final cache")
    _require((status == "no_switch") == (chosen is None) and (chosen is not None or count == len(COLLECT)),
             "Premature termination or missing joint profile")

    # Post-hoc diagnostic only. Each trial originally used its own directory.
    # Do not feed any held-out timings or observations into this comparison.
    agreement = None
    if chosen is not None:
        policy = AutoDevices(lambda: None, chosen["steps"], "tiny", repeats=5,
                             check_cpu_load=True, probe_budget_seconds=0.)
        _, agreement = _rescore_profiles(policy, None, profiles, [])
    summary, by_load = {}, {}
    if status == "compared":
        profile = _digest(dict(cpu_load="clear-v1", profiles=cached))
        for (seed, pressure, order), case in zip(CASES, cases[count:], strict=True):
            results, _, gap = _checked_case(case, seed, pressure, order, chosen["steps"], accelerator, workers,
                                             cpus, cached, shared, inputs, weights)
            for method, row in case["runs"].items():
                _require(row["cache_sha256"] == data["cache_sha256"] and row["profile_sha256"] == profile,
                         "Changed cache or calibration profile")
                results[method].update(loss=row["loss"], training_s=row["training_s"])
            state = results["checked"]["load"]["checked"]
            switched = results["cache"]["devices"] != results["checked"]["devices"]
            comparisons.append(dict(seed=seed, pressure=pressure, observed=state, switched=switched,
                                    best_fixed=_costs(case["runs"], results), validation_difference=gap, runs=results))
        summary = {name: _summary([c for c in comparisons if c["pressure"] == flag])
                   for name, flag in (("pressure", True), ("quiet", False))}
        by_load = {state: _summary([c for c in comparisons if c["observed"] == state])
                   for state in sorted({c["observed"] for c in comparisons})}
    _require(len(cpus) == 1 and workers <= min(6, next(iter(cpus)) * 3 // 5),
             "Inconsistent CPU inventory or too many competition workers")
    _require(len(shared) == 1 and len(inputs) == len(weights) == len(cases),
             "Inconsistent source or fixtures, or reused training inputs")
    runs = [row for case in cases for row in case["runs"].values()]
    return dict(status=status, chosen=chosen, complete=data["complete"], accelerator=accelerator, workers=workers,
                logical_cpus=next(iter(cpus)), training_runs=len(runs), calibration_attempts=count,
                calibration_s=sum(a["selection_s"] for a in attempts), collection_s=sum(a["wall_s"] for a in attempts),
                total_s=sum(row["wall_s"] for row in runs), attempts=attempts, comparisons=comparisons,
                busy_switches=sum(c["pressure"] and c["observed"] == "busy" and c["switched"] for c in comparisons),
                clear_joint_reuse=any(not c["pressure"] and c["observed"] == "clear" and not c["switched"]
                                      for c in comparisons),
                max_validation_difference=max((c["validation_difference"] for c in comparisons), default=None),
                posthoc_profile_agreement=agreement, summary=summary, by_load=by_load)


def replay(data):
    """Validate both the frozen calibration and all completed held-out launches without torch."""
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed CPU switch study ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("cpu-switch-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
