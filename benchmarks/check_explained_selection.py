"""Replay device scores, same-launch prediction errors and matched wall times offline."""
import argparse
from copy import deepcopy
import json
from math import fsum, inf, nextafter
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_direct_reuse import _replay
from benchmarks.check_probe_payback import _inputs
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _costs(scores, steps):
    """Fixed-length study only. Recompute components from cold and warm observations."""
    if not scores:
        return []
    rows = []
    for group in zip(*(s["candidates"] for s in scores), strict=True):
        times = [p["step_seconds"] for p in group]
        loop = [t[0] + (steps - 1) * median(t[1:]) for t in times]
        overhead = [p["setup_seconds"] for p in group]
        uncertainty = [(steps - 1) * median(abs(v - median(t[1:])) for v in t[1:]) for t in times]
        totals = [s + t[0] + (steps - 1) * median(t[1:]) for s, t in zip(overhead, times, strict=True)]
        rows.append(dict(ranks=group[0]["ranks"], setup_seconds=median(overhead), root_cost_seconds=0.,
                         projected_seconds=median(totals), training_seconds=median(loop),
                         uncertainty_seconds=median(uncertainty)))
    return rows


def _threshold(gain, cost):
    # Repeated savings have to strictly exceed the one-time selection charge.
    if gain <= 0:
        return None
    threshold = nextafter(cost, inf)
    n = min(int(threshold / gain) + 1, 2**31)
    if n > 1 and (n - 1) * gain > threshold:
        n -= 1
    if n * gain <= threshold:
        n += 1
    return n if n < 2**31 else None


def _verify_detail(row, name, earlier, detail):
    from benchmarks.run_direct_reuse import MANUAL, SPEC
    from forest_p._device_selection import _score

    decision = row["device_selection"]
    steps, stored, cost = row["steps"], row["stored"], row["selection_s"]
    _, _, _, policy, samples, controls = _inputs(row, name, steps, earlier, SPEC)
    if len(samples) < 2 or controls["invalidate"] or name not in ("profiles", "fresh"):
        samples = []
    votes = [_score(policy, sample["candidates"]) for _, sample in samples]
    prior = _costs(votes, steps)
    source, ranks = decision["source"], decision["selected_ranks"]
    candidates = (_costs([decision], steps) if source == "measured" else prior if source == "profiles" else [])
    loop, elapsed = row["training_s"], stored["elapsed_s"]
    other = elapsed - loop
    _require(other >= 0, "Training exceeds the formal launch interval")
    actual = dict(steps=steps, training_seconds=loop, elapsed_seconds=elapsed, other_seconds=other)
    status, error, comparison = "no_forecast", None, None
    if candidates:
        selected = next(p for p in candidates if p["ranks"] == ranks)
        base = next(p for p in candidates if p["ranks"] == [0])
        predicted = selected["projected_seconds"]
        _same(stored["predicted_s"], predicted, "selected estimate in history")
        gain = base["projected_seconds"] - predicted
        comparison = dict(projected_saving_seconds=gain, after_selection_seconds=gain - cost,
                          minimum_runs=_threshold(gain, cost))
        status = "components"
        error = dict(elapsed_seconds=elapsed - predicted, training_seconds=loop - selected["training_seconds"],
                     other_seconds=other - selected["setup_seconds"],
                     aggregation_seconds=selected["training_seconds"] + selected["setup_seconds"] - predicted)
        _require(abs(error["elapsed_seconds"] - fsum(v for k, v in error.items() if k != "elapsed_seconds")) < 1e-7,
                 "Timing errors do not reconcile")
    else:
        _require(stored["predicted_s"] is None, "Unscored route has a prediction")
    expected = dict(source=source, selected_ranks=ranks, reason=decision["reason"],
                    reuse_reason=decision["plan"].get("profile_reuse", {}).get("reason"),
                    fallback_ranks=None if name in MANUAL else [0], selection_seconds=cost,
                    projected_steps=steps, prior_count=len(votes), prior_candidates=prior,
                    prior_winners=[v["selected_ranks"] for v in votes], candidates=candidates,
                    vs_fallback=comparison, actual=actual, error=error, comparison_status=status)
    _same(detail, expected, "selection explanation")
    return expected


def _pair(name, runs, detail):
    """The observed control is another launch. It is never used to infer the selected job's error."""
    control, job = runs["zero"], runs[name]
    training = control["training_s"] - job["training_s"]
    other = (control["elapsed_s"] - control["training_s"]) - (job["elapsed_s"] - job["training_s"])
    extra_selection = job["selection_s"] - control["selection_s"]
    net = control["wall_s"] - job["wall_s"]
    outside = net - training - other + extra_selection
    return dict(training_saved_s=training, other_saved_s=other, outside_saved_s=outside,
                extra_selection_s=extra_selection, net_saved_s=net, vs_fallback=detail["vs_fallback"],
                error=detail["error"], source=detail["source"], selected=detail["selected_ranks"])


def _rebuild_study(data):
    from benchmarks import run_explained_selection as design
    clean = deepcopy(data)
    explanations = {}
    for case in clean["cases"]:
        for name, row in case["runs"].items():
            explanations[case["seed"], name] = row["device_selection"].pop("explanation")
    # Reuse the complete five-route checks for raw trials, allocation, scores,
    # feedback, frozen inputs, phase boundaries, loss and decision provenance.
    result = _replay(clean, design, preview=False)
    earlier = []
    checks = []
    for i, case in enumerate(clean["cases"]):
        details = {}
        for name, row in case["runs"].items():
            details[name] = _verify_detail(row, name, earlier, explanations[case["seed"], name])
            if i < 2:
                earlier.append(row)
            if details[name]["error"] is not None:
                checks.append(details[name]["error"])
        if i >= 2:
            group = result["comparisons"][i - 2]
            group["matched"] = {n: _pair(n, group["runs"], details[n]) for n in ("profiles", "fresh")}
            for n in group["matched"]:
                group["runs"][n]["prior_count"] = details[n]["prior_count"]
    result["errors"] = dict(scored_runs=len(checks),
                            median_abs_training_s=median(abs(e["training_seconds"]) for e in checks),
                            median_abs_other_s=median(abs(e["other_seconds"]) for e in checks))
    return result


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _rebuild_study(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError, StopIteration) as exc:
        raise ValueError(f"Malformed launch evidence ({exc})") from exc


def summary(result):
    names = ("pinned", "paired", "zero", "fresh", "profiles")
    lines = [f'{result["training_runs"]} runs verified, {result["reused"]} reuse requests accepted, no previews',
             "Wall seconds from startup through process exit",
             " seed  " + " ".join(f"{n:>9}" for n in names) + "   loss range    reuse"]
    for group in result["comparisons"]:
        runs = group["runs"]
        times = " ".join(f'{runs[n]["wall_s"]:9.3f}' for n in names)
        vote = runs["profiles"]["vote"]["reason"]
        lines.append(f'{group["seed"]}  {times}   {group["validation_difference"]:10.3g}    {vote}')
    for n in ("fresh", "profiles"):
        diff = fsum(c["matched"][n]["net_saved_s"] for c in result["comparisons"])
        line = result["accounting"]["manual_gap_percent"][n]
        lines.append(f'{n} vs zero saved {diff:+.3f} s, gap vs best fixed median {line["median"]:+.2f}% '
                     f'worst {line["worst"]:+.2f}%')
    errors = result["errors"]
    lines.append(f'Prior jobs cost {result["accounting"]["prior_wall_s"]:.3f} s separately')
    lines.append(f'{errors["scored_runs"]} same-launch forecasts, median absolute errors '
                 f'loop {errors["median_abs_training_s"]:.3f} s, other {errors["median_abs_other_s"]:.3f} s')
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("explained-selection-m5.json"))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    try:
        result = replay(_load(args.input))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(summary(result) if args.summary else json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
