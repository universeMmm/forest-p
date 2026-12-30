"""Reconstruct the cost guard, cached choice, write receipts and timing differences offline."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_budget import _automatic, _cases, _selection, _summarize
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _replay(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_probe_history import AUTO, BUDGET, CASES, COLLECT_BUDGET, PROTOCOL, REVERSED, TOLERANCE, schedule
    from forest_p._device_selection import AutoDevices

    reverse = data["protocol"] == REVERSED
    baseline, accelerator = data["baseline"], data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _same({k: v for k, v in data.items() if k not in ("cases", "baseline")},
          dict(protocol=REVERSED if reverse else PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, collect_budget_seconds=COLLECT_BUDGET,
               complete=True), "protocol or incomplete study")
    _hash(baseline["history_sha256"], "history digest")
    collected = data["cases"][0]["runs"]["collect"]

    def select(row, method, steps, device, keys):
        copied = method in ("history", "zero", "cache")
        if copied:
            _same(row["snapshot"], dict(history_sha256=baseline["history_sha256"],
                                        cache_sha256=baseline["cache_sha256"] if method == "cache" else None),
                  "frozen copies")
        else:
            _require("snapshot" not in row, "Unexpected prior evidence")
        if method not in AUTO:
            return _selection(row, method, steps, device, keys)
        _require(row["forest_p_operators_enabled_in_training"] is True, "Wrong operator setting")
        budget = COLLECT_BUDGET if method == "collect" else 0. if method in ("cache", "zero") else BUDGET
        forced = method == "collect" or (steps == 128 and method in ("cold", "history"))
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                             cache_dir="C", history_dir="H", max_probe_fraction=None if forced else .25,
                             guard_probe_budget=True, probe_budget_seconds=budget)
        # The collection was independently verified first. No information
        # from this job or its rivals may enter its pre-launch forecast.
        costs = [(CASES[0][1], collected["selection_s"])] if method == "history" else []
        details = _automatic(row, method, policy, device, keys, previous=int(copied), costs=costs,
                             reused=collected if method == "cache" else None)
        if method == "collect":
            _require(details["cache_written"] and row["source"] == "measured", "Incomplete calibration")
            _same(baseline, dict(history_sha256=baseline["history_sha256"], **row["cache"]), "original cache")
        if method == "history":
            details["probe_history"] = row["device_selection"]["plan"]["probe_history"]
        return details

    comparisons = []
    for seed, steps, order, runs, difference in _cases(data, schedule(reverse), select):
        if order == ("collect",):
            acquisition = runs["collect"]
            continue
        best = min((k for k in order if k not in AUTO), key=lambda k: runs[k]["wall_s"])
        for row in runs.values():
            row["gap_percent"] = 100 * (row["wall_s"] / runs[best]["wall_s"] - 1)
        cold, warm = runs["cold"], runs["history"]
        comparisons.append(dict(seed=seed, steps=steps, best_fixed=best, runs=runs, validation_difference=difference,
                                wall_saved_s=cold["wall_s"] - warm["wall_s"],
                                selection_saved_s=cold["selection_s"] - warm["selection_s"]))
    totals = {m: sum(c["runs"][m]["wall_s"] for c in comparisons) for m in ("history", "cold", "zero", "cache")}
    return dict(complete=True, reverse=reverse, source_sha256=data["cases"][0]["source_sha256"],
                training_runs=1 + sum(len(c["runs"]) for c in comparisons),
                accelerator=accelerator, acquisition=acquisition, comparisons=comparisons,
                summary=_summarize(comparisons), held_out_wall_s=totals,
                net_saved_after_selection_s=totals["cold"] - totals["history"] - acquisition["selection_s"],
                net_saved_after_extra_job_s=totals["cold"] - totals["history"] - acquisition["wall_s"],
                max_validation_difference=max(c["validation_difference"] for c in comparisons))


PAIR = "tiny-probe-history-pair-v1"


def _paired(data):
    from benchmarks.check_profile_reuse import _same
    from benchmarks.run_probe_history import TOLERANCE

    _require(set(data) == {"protocol", "rounds"} and type(data["rounds"]) is list and len(data["rounds"]) == 2,
             "Expected two independent rounds")
    first, second = data["rounds"]
    rounds = [_replay(first), _replay(second)]
    _require([r["reverse"] for r in rounds] == [False, True], "Expected both orders")
    _same(first["accelerator"], second["accelerator"], "accelerator")
    for field in ("history_sha256", "cache_sha256"):
        _require(first["baseline"][field] != second["baseline"][field], "Reused calibration snapshot")
    gaps = []
    for left, right in zip(first["cases"], second["cases"], strict=True):
        _same(left["fixture"], right["fixture"], "input across orders")
        losses = [row["loss"] for case in (left, right) for row in case["runs"].values()]
        gaps.append(max(losses) - min(losses))
    _require(max(gaps) <= TOLERANCE, "Quality changed across rounds")
    comparisons = [case for r in rounds for case in r["comparisons"]]
    return dict(complete=True, training_runs=sum(r["training_runs"] for r in rounds), rounds=rounds,
                same_source=rounds[0]["source_sha256"] == rounds[1]["source_sha256"],
                accelerator=first["accelerator"], summary=_summarize(comparisons), max_validation_difference=max(gaps),
                wall_saved_s=sum(c["wall_saved_s"] for c in comparisons),
                selection_saved_s=sum(c["selection_saved_s"] for c in comparisons),
                net_saved_after_selection_s=sum(r["net_saved_after_selection_s"] for r in rounds),
                net_saved_after_extra_job_s=sum(r["net_saved_after_extra_job_s"] for r in rounds))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _paired(data) if data["protocol"] == PAIR else _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed probe history report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("probe-history-m5.json"))
    parser.add_argument("--reverse-input", type=Path, help="Compare with a second, reverse-order collection.")
    args = parser.parse_args(argv)
    try:
        data = _load(args.input)
        if args.reverse_input:
            data = dict(protocol=PAIR, rounds=[data, _load(args.reverse_input)])
        print(json.dumps(replay(data), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
