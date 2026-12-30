"""Decompose forecast errors on archived TinyDecoder launches, with no training or dependencies.

Timing validation here covers the terms used by this analysis. Use the archives'
individual check_*.py commands for full protocol and training-receipt checks.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


STUDIES = {
    "direct-reuse": "direct-reuse-v1", "direct-short": "direct-short-v1",
    "robust-probe": "robust-probe-v1", "preview": "tiny-preview-v1",
    "repeat-training": "tiny-repeat-payback-v1", "probe-payback": "tiny-probe-payback-v1",
    "probe-windows": "tiny-probe-windows-v1", "launch-cost": "tiny-launch-cost-v1",
}
MIN_STEPS = 128
TOLERANCE = .0002


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(x):
    _require(type(x) in (float, int) and 0 <= x < 1e20, "Expected a nonnegative finite measurement")
    return x


def _equal(a, b, field):
    _require(math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-9), f"Inconsistent {field}")


def _actual(row, steps):
    stored, decision, clock = row["stored"], row["device_selection"], row["startup_s"]
    ranks = stored["ranks"]
    _require(stored["steps"] == decision["steps"] == steps == row.get("steps", steps)
             and row["samples"] == steps * 64 and row["tokens"] == row["samples"] * 128,
             "Unmatched training length")
    _require(stored["source"] == row["source"] == decision["source"]
             and ranks == decision["selected_ranks"] and ranks in ([0], [0, 1])
             and all(type(rank) is int for rank in ranks)
             and row["devices"] == ["mps", "cpu"][:len(ranks)], "Unmatched route")
    _require(row["validation"]["tokens"] == 2048 and row["validation"]["device"] == "cpu"
             and _number(row["loss"]) == _number(row["validation"]["loss"]), "Inconsistent validation")
    _equal(math.fsum(_number(x) for x in clock.values()), _number(row["wall_s"]), "total clock")
    _equal(clock["selection"], _number(row["selection_s"]), "selection clock")
    _equal(clock["selection"], _number(decision["calibration_seconds"]), "decision clock")
    _equal(clock["training"], _number(row["training_s"]), "loop clock")
    floor = math.fsum(clock[k] for k in ("initialization", "training", "before_validation", "validation"))
    elapsed = _number(stored["elapsed_s"])
    _require(floor - 1e-7 <= elapsed <= floor + clock["dispatch"] + clock["before_publication"] + 1e-7,
             "Elapsed time outside worker boundaries")
    return (clock["training"], elapsed - clock["training"],
            row["wall_s"] - elapsed - clock["selection"], clock["selection"])


def _forecast(row, ranks, steps):
    decision = row["device_selection"]
    profile, = [x for x in decision["candidates"] if x["ranks"] == ranks]
    first, *warm = [_number(t) for t in profile["step_seconds"]]
    _require(warm and _number(profile["root_cost_seconds"]) == 0, "Only fixed, local launches are covered")
    typical = median(warm)
    setup = _number(profile["setup_seconds"])
    _equal(typical, _number(profile["median_step_seconds"]), "median step")
    _equal(first + typical * (decision["steps"] - 1) + setup, _number(profile["projected_seconds"]), "projection")
    return first + typical * (steps - 1), setup


def _delta(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _observation(name, case, arm):
    n = case["steps"]
    row, zero = case["runs"][arm], case["runs"]["zero"]
    _require(zero["source"] == "budget" and zero["devices"] == ["mps"], "Missing zero-budget M5 control")
    reference, actual = _actual(zero, n), _actual(row, n)
    loss_gap = abs(zero["loss"] - row["loss"])
    _require(loss_gap <= TOLERANCE, "Validation losses outside tolerance")
    chosen = _forecast(row, row["stored"]["ranks"], n)
    _equal(sum(chosen), _number(row["stored"]["predicted_s"]), "recorded forecast")
    error = _delta(actual[:2], chosen)
    _equal(sum(error), row["stored"]["elapsed_s"] - row["stored"]["predicted_s"], "forecast error")
    expected = _delta(_forecast(row, [0], n), chosen)
    saving = _delta(reference, actual)
    _equal(sum(saving), zero["wall_s"] - row["wall_s"], "wall saving")
    same = zero["device_selection"]["history_key"] == row["device_selection"]["history_key"]
    return dict(study=name, seed=case["seed"], steps=n, arm=arm, source=row["source"], devices=row["devices"],
                same_history_key=same, validation_difference=loss_gap, loop_error_s=error[0],
                nonloop_error_s=error[1], elapsed_error_s=sum(error), predicted_loop_saving_s=expected[0],
                predicted_nonloop_saving_s=expected[1], projected_saving_s=sum(expected),
                loop_saving_s=saving[0], nonloop_saving_s=saving[1], other_saving_s=saving[2],
                selection_extra_s=-saving[3], before_selection_s=sum(saving[:3]), wall_saving_s=sum(saving))


def _manual(cases, case):
    """A diagnostic midpoint, never treated as an executed history vote."""
    n, jobs = case["steps"], case["runs"]
    single, pair = jobs["pinned"], jobs["paired"]
    _require(single["source"] == pair["source"] == "manual" and single["devices"] == ["mps"]
             and pair["devices"] == ["mps", "cpu"] and abs(single["loss"] - pair["loss"]) <= TOLERANCE,
             "Unmatched manual controls")
    observed = _delta(_actual(single, n), _actual(pair, n))
    _equal(sum(observed), single["wall_s"] - pair["wall_s"], "manual saving")

    def predict(row):
        _require(row["source"] == "measured" and row["device_selection"]["history_key"]
                 == jobs["fresh"]["device_selection"]["history_key"], "Unmatched calibration")
        return _delta(_forecast(row, [0], n), _forecast(row, [0, 1], n))

    early = [predict(cases[i]["runs"][arm]) for i, arm in enumerate(("collect", "confirm"))]
    midpoint = [median(xs) for xs in zip(*early, strict=True)]
    return dict(seed=case["seed"], steps=n, history_midpoint_s=sum(midpoint), history_loop_s=midpoint[0],
                history_setup_s=midpoint[1], fresh_s=sum(predict(jobs["fresh"])),
                reuse_source=jobs["profiles"]["source"],
                reuse_reason=jobs["profiles"]["device_selection"]["plan"]["profile_reuse"]["reason"],
                observed_loop_s=observed[0], observed_nonloop_s=observed[1], observed_wall_s=sum(observed))


def _read_study(name, data, excluded, manual):
    _require(data["complete"] is True and data["protocol"] == STUDIES[name] and data["accelerator"] == "mps"
             and data["tolerance"] == TOLERANCE and data["batch"] == 64 and data["precision"] == "float32"
             and data["cpu_threads"] == 4, "Unexpected protocol or incomplete archive")
    items = []
    for case in data["cases"]:
        _require(type(case["steps"]) is int and case["steps"] > 0 and type(case["seed"]) is int,
                 "Invalid step cap or seed")
        _require(case["order"] == list(case["runs"]), "Missing or reordered runs")
        if case["steps"] < MIN_STEPS:
            excluded["short"] += len(case["runs"])
            continue
        if name in ("direct-reuse", "direct-short"):
            manual.append(_manual(data["cases"], case))
        for arm, row in case["runs"].items():
            decision = row["device_selection"]
            _require(row["source"] == (None if decision is None else decision["source"]), "Inconsistent source")
            if row["source"] not in ("measured", "cache"):
                excluded["other_sources"] += 1
            elif row.get("steps", case["steps"]) < case["steps"] and row["stored"] is None:
                excluded["partial"] += 1
            else:
                items.append(_observation(name, case, arm))
    _require(items and len({(x["seed"], x["arm"]) for x in items}) == len(items), "Missing or duplicated cases")
    return items


def _stats(rows):
    if not rows:
        return dict(count=0, seeds=0)
    a = [r["loop_error_s"] for r in rows]
    b = [r["nonloop_error_s"] for r in rows]
    return dict(count=len(rows), seeds=len({r["seed"] for r in rows}),
                underestimated_loop=sum(t > 0 for t in a),
                larger_loop_error=sum(abs(t) > abs(u) for t, u in zip(a, b, strict=True)),
                median_abs_loop_error_s=median(map(abs, a)), median_abs_nonloop_error_s=median(map(abs, b)),
                median_loop_error_s=median(a), median_nonloop_error_s=median(b))


def _pairs(rows):
    if not rows:
        return dict(count=0, seeds=0)
    loop = [r["predicted_loop_saving_s"] - r["loop_saving_s"] for r in rows]
    nonloop = [r["predicted_nonloop_saving_s"] - r["nonloop_saving_s"] for r in rows]
    return dict(**_stats(rows), loop_wins=sum(r["loop_saving_s"] > 0 for r in rows),
                elapsed_wins=sum(r["loop_saving_s"] + r["nonloop_saving_s"] > 0 for r in rows),
                before_selection_wins=sum(r["before_selection_s"] > 0 for r in rows),
                net_wins=sum(r["wall_saving_s"] > 0 for r in rows),
                projected_above_selection_extra=sum(r["projected_saving_s"] > r["selection_extra_s"] for r in rows),
                overstated_loop_saving=sum(t > 0 for t in loop),
                median_abs_loop_saving_error_s=median(map(abs, loop)),
                median_abs_nonloop_saving_error_s=median(map(abs, nonloop)))


def _group(rows):
    result = dict(all=_stats(rows))
    for source in ("measured", "cache"):
        subset = [r for r in rows if r["source"] == source]
        result[source] = dict(all=_stats(subset), single=_stats([r for r in subset if len(r["devices"]) == 1]),
                              joint=_pairs([r for r in subset if len(r["devices"]) == 2]))
    return result


def replay():
    rows, manual, sources, excluded = [], [], {}, Counter()
    for name in STUDIES:
        path = Path(__file__).with_name(name + "-m5.json")
        raw = path.read_bytes()
        try:
            data = json.loads(raw)
            items = _read_study(name, data, excluded, manual)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        sources[path.name] = dict(sha256=sha256(raw).hexdigest(), protocol=data["protocol"], count=len(items))
        rows.extend(items)
    return dict(complete=True, protocol="tiny-selection-errors-v1", sources=sources,
                assumptions=[
                    "Historical M5 and CPU TinyDecoder launches only. FP32, batch 64, four CPU threads.",
                    f"Measured and cache selections with feedback, at least {MIN_STEPS} steps and loss gap <= {TOLERANCE}.",
                    "Errors are actual minus predicted. Nonloop is stored elapsed minus training and includes validation.",
                    "Savings are zero-budget M5 minus the selected job in the same case. Positive is faster.",
                    "Other includes imports and exit. Wall savings include incremental selection, not separate previews.",
                    "Arms share seeds and controls. Some change the shortlist or trial window. See matching_key separately.",
                    "The sample is conditional on actual choices. These observations are not independent or causal.",
                    "Manual controls use pinned M5 minus pinned joint. The midpoint is diagnostic, not a vote."],
                exclusions=dict(excluded), max_validation_difference=max(r["validation_difference"] for r in rows),
                stats=_group(rows), matching_key=_group([r for r in rows if r["same_history_key"]]),
                observations=rows, manual_controls=manual)


def summary(result):
    total = result["stats"]["all"]
    lines = [f"{total['count']} selected historical M5 launches, {total['seeds']} seeds with shared controls. "
             f"{result['matching_key']['all']['count']} match the control's history key.",
             f"Median absolute error in seconds: loop {total['median_abs_loop_error_s']:.4f}, "
             f"remaining worker time {total['median_abs_nonloop_error_s']:.4f}. "
             f"Maximum loss gap {result['max_validation_difference']:.3g}."]
    for source in ("measured", "cache"):
        joint = result["stats"][source]["joint"]
        if not joint["count"]:
            lines.append(f"{source} has no joint observations.")
            continue
        lines.append(f"{source} joint faster than zero-budget M5 before / after selection: "
                     f"{joint['before_selection_wins']} / {joint['net_wins']} of {joint['count']}.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Print a short summary instead of the JSON report")
    try:
        options = parser.parse_args()
        result = replay()
        print(summary(result) if options.summary else json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))
