"""Audit training drift without charging setup, validation or future steps to projections."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_payback import _observations
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _load_interval(row, workers, first, last):
    from benchmarks.check_cpu_load import _progress

    load = row["competition"]
    if not workers:
        _require(load is None, "Unexpected load in control")
        return None
    _same({k: v for k, v in load.items() if k not in ("launch_s", "finish_s", "start", "end")},
          dict(after_step=first, through_step=last, last_step=last, workers=workers), "load boundaries")
    checks = {v["step"]: v for v in row["quality"]["trajectory"]}
    _require(first in checks and last in checks and row["steps"] > last, "Missing load or recovery phase")
    for k, step in (("launch_s", first), ("finish_s", last)):
        _number(load[k], k, positive=True)
        _require(load[k] <= checks[step]["seconds"], "Transition exceeds validation barrier")
    # Snapshots are taken inside the two barriers, after synchronization
    # and before rank zero releases the next training interval.
    elapsed = checks[last]["elapsed_seconds"] - checks[first]["elapsed_seconds"]
    progress = _progress(load["start"], load["end"], elapsed - checks[last]["seconds"], workers)
    _require(load["end"]["elapsed_s"] <= 120 and load["start"]["elapsed_s"] <= load["launch_s"]
             and progress["elapsed_s"] <= elapsed + checks[first]["seconds"] + 1e-8, "Impossible load interval")
    return dict(**progress, launch_s=load["launch_s"], finish_s=load["finish_s"])


def _compute(row):
    values = row["compute_seconds"]
    if row["formal"]["schedule"] == "native":
        _same(values, [], "native compute times")
        return
    _require(type(values) is list and len(values) == row["steps"], "Missing compute steps")
    if "cpu" in row["devices"]:
        _require(all(0 < n < 64 for n in row["formal"]["cpu_samples"]), "Missing CPU or accelerator work")
    cumulative = [0.] * len(row["devices"])
    barriers = {p["step"]: p["elapsed_seconds"] - p["seconds"] for p in row["quality"]["trajectory"]}
    previous = 0.
    for step, times in enumerate(values):
        _require(type(times) is list and len(times) == len(row["devices"]), "Wrong compute width")
        for rank, elapsed in enumerate(times):
            _number(elapsed, "forward/backward time", positive=True)
            _require(elapsed <= row["rank_seconds"][rank][step] + 1.e-8, "Compute exceeds trainer time")
            cumulative[rank] += elapsed
        if step + 1 in barriers:
            # Forward/backward finishes before aggregation. A peer can still
            # be returning from trainer.step when validation begins.
            _require(max(cumulative) <= barriers[step + 1] - previous + 1.e-8, "Compute exceeds validation barrier")
            previous = barriers[step + 1]
            cumulative = [0.] * len(row["devices"])


def _segment(row, first, stop, seconds, profile):
    # first and stop index Python slices. Published steps are one-based.
    n = stop - first
    counts = row["formal"]["cpu_samples"]
    _number(seconds, "training interval", positive=True)
    stats = dict(first_step=first + 1, last_step=stop, training_s=seconds, mean_step_ms=1000 * seconds / n,
                 cpu_samples=sum(counts[first:stop]),
                 cpu_batches={str(k): v for k, v in sorted(Counter(counts[first:stop]).items())},
                 changes=sum(counts[i] != counts[i - 1] for i in range(max(1, first), stop)))
    if profile:
        # Candidate setup and root costs do not belong to a worker loop.
        # Apply the pre-run per-step model to the observed length only.
        cold = int(first == 0)
        predicted = (sum(profile["prices"][first:stop]) if "prices" in profile else
                     cold * profile["step_seconds"][0] + (n - cold) * profile["median_step_seconds"])
        stats.update(predicted_s=predicted, error_percent=100 * (predicted / seconds - 1))
    if row.get("compute_seconds"):
        # Ranks overlap. These are separate forward/backward clocks.
        work = row["compute_seconds"][first:stop]
        stats["mean_compute_ms"] = [1000 * sum(ts) / n for ts in zip(*work, strict=True)]
        if "cpu" in row["devices"]:
            index = row["devices"].index("cpu")
            stats["cpu_slowest_steps"] = sum(t[index] == max(t) for t in work)
    return stats


def intervals(row, boundaries=()):
    """Use actual validation fences and account for the final join separately."""
    decision = row.get("device_selection")
    profile = None
    if decision and decision["source"] == "measured":
        profile, = (p for p in decision["candidates"] if p["ranks"] == decision["selected_ranks"])
        if "prices" in row:
            profile = dict(profile, prices=row["prices"])
    steps = row["steps"]
    _require(all(0 < b < steps for b in boundaries), "No observations in a requested interval")
    ends = [*boundaries, steps]
    quality = row["quality"]
    checks = quality["trajectory"]
    _require(set(ends) <= {v["step"] for v in checks}, "Missing validation fence")
    start, elapsed, training = 0, 0., 0.
    segments = []
    for point in checks:
        training += point["elapsed_seconds"] - elapsed - point["seconds"]
        elapsed = point["elapsed_seconds"]
        if point["step"] in ends:
            segments.append(_segment(row, start, point["step"], training, profile))
            start, training = point["step"], 0.
    tail = quality["training_with_validation_seconds"] - elapsed
    _require(tail >= 0 and abs(sum(v["training_s"] for v in segments) + tail - row["training_s"]) < 1.e-8,
             "Training intervals do not reconcile")
    result = dict(intervals=segments, final_wait_s=tail)
    if profile:
        predicted = sum(v["predicted_s"] for v in segments)
        result.update(training_prediction_s=predicted, training_error_percent=100 * (predicted / row["training_s"] - 1),
                      planned_steps=decision["plan"].get("expected_steps", decision["steps"]),
                      candidate_projection_s=profile["projected_seconds"])
    return result


def _cycle_prices(lengths, schedule, chosen, planned, limit):
    """A step class is the ordinal of the first occurrence of this length."""
    with _offline_package(_PACKAGE):
        from forest_p._probe_schedule import project

    counts, samples = schedule["counts"], schedule["classes"]
    projected = schedule.get("projection_counts", counts)
    _require(schedule["covered"] is True and len(counts) == schedule["distinct"] == len(projected)
             and all(type(x) is int and x > 0 for x in counts) and sum(counts) == limit
             and all(type(x) is int and 0 <= x <= y for x, y in zip(projected, counts, strict=True))
             and sum(projected) == planned and len(samples) == len(chosen["step_seconds"])
             and all(type(k) is int and 0 <= k < len(counts) for k in samples), "Invalid cycle counts")
    total, _, parts = project(schedule, chosen["step_seconds"])
    _same(chosen["step_classes"], parts, "periodic projection")
    labels, seen = {}, Counter()
    classes = [labels.setdefault(n, len(labels)) for n in lengths]
    for k, index in zip(samples, schedule["indices"], strict=True):
        _require(type(index) is int and 0 <= index < limit and (index >= len(lengths) or classes[index] == k),
                 "Different sampled sequence length")
    prices = []
    for k in classes:
        seen[k] += 1
        _require(k < len(counts) and seen[k] <= counts[k], "Observed lengths exceed cycle counts")
        if parts[k]["steps"]:
            prices.append(parts[k]["first_seconds" if seen[k] == 1 else "typical_seconds"])
    return total, prices if len(prices) == len(lengths) else None


def inspect_report(raw):
    """Explain a single local TinyDecoder trace. This is not a paired quality audit."""
    from benchmarks.validate_quality import check_trajectory

    _require(raw["model"] == "TinyDecoder", "Expected a TinyDecoder report")
    quality = raw["quality_target"]
    _integer(quality["validate_every"], "validation frequency")
    _integer(quality["max_steps"], "training limit")
    _number(quality["target_loss"], "target loss")
    check_trajectory(raw, target=quality["target_loss"], every=quality["validate_every"], limit=quality["max_steps"])
    steps, devices = raw["steps"], raw["devices"]
    _require(type(devices) is list and devices and all(type(d) is str for d in devices), "Missing device list")
    counts = [sum(n for n, d in zip(step["allocations"], devices, strict=True) if d == "cpu")
              for step in raw["history"]]
    if "workers" in raw:
        totals = list(map(sum, zip(*(s["allocations"] for s in raw["history"]), strict=True)))
        _same([worker["samples"] for worker in raw["workers"]], totals, "actual sample totals")
    for step in raw["history"]:
        if "times_s" in step:
            for seconds, n in zip(step["times_s"], step["allocations"], strict=True):
                _number(seconds, "rank compute time", positive=n > 0)
    checks = quality["trajectory"]
    _require(abs(quality["validation_seconds"] - sum(c["seconds"] for c in checks)) <= 1.e-8,
             "Inconsistent validation time")
    decision = raw.get("device_selection")
    timing = "no_fresh_profile"
    prices = None
    if decision and decision["source"] == "measured":
        chosen, = (c for c in decision["candidates"] if c["ranks"] == decision["selected_ranks"])
        roster = {r["rank"]: r["device"] for r in decision["roster"]}
        _same([roster[r] for r in chosen["ranks"]], devices, "selected devices")
        values = chosen["step_seconds"]
        for v in values:
            _number(v, "probe duration", positive=True)
        planned = decision["plan"].get("expected_steps", decision["steps"])
        _integer(planned, "planned steps")
        _require(planned <= decision["steps"] == quality["max_steps"], "Inconsistent selection horizon")
        if "step_classes" in chosen:
            predicted, prices = _cycle_prices(raw["sequence_lengths"], decision["plan"]["step_cycle"],
                                               chosen, planned, decision["steps"])
            timing = "fresh_cycle" if prices else "no_projection_for_late_length"
            if prices is None:
                decision = None
        else:
            _require(len(values) >= 2 and median(values[1:]) == chosen["median_step_seconds"],
                     "Warm probe median does not match")
            predicted = values[0] + (planned - 1) * chosen["median_step_seconds"]
            timing = "fresh_constant_length" if len(set(raw["sequence_lengths"])) == 1 else "prefix_estimate"
        for key in ("setup_seconds", "root_cost_seconds", "projected_seconds"):
            _number(chosen[key], key)
        _require(math.isclose(chosen["projected_seconds"], chosen["setup_seconds"] +
                              chosen["root_cost_seconds"] + predicted, abs_tol=1.e-8, rel_tol=1.e-12),
                 "Inconsistent candidate projection")
    row = dict(steps=steps, devices=devices, formal=dict(cpu_samples=counts), quality=quality, training_s=raw["training_seconds"],
               device_selection=decision)
    if prices:
        row["prices"] = prices
    if "cpu" in devices and len(devices) == 2 and all("times_s" in v for v in raw["history"]):
        row["compute_seconds"] = [v["times_s"] for v in raw["history"]]
    result = intervals(row, [point["step"] for point in checks[:-1]])
    return dict(devices=devices, steps=steps, reached=quality["reached"], prediction_status=timing,
                training_s=row["training_s"], validation_s=quality["validation_seconds"], **result)


def previous(data):
    """Retrospective per-validation intervals for the earlier long jobs."""
    from benchmarks import check_expected_steps

    check_expected_steps.replay(data)
    results = []
    for case in data["cases"]:
        if case["group"] == "long" and len(case["runs"]) > 1:
            for name, row in case["runs"].items():
                stops = [p["step"] for p in row["quality"]["trajectory"][:-1]]
                results.append(dict(seed=case["seed"], arm=name, devices=row["devices"],
                                    training_s=row["training_s"], **intervals(row, stops)))
    return results


def _gaps(rows, key):
    best = min(("single", "joint"), key=lambda name: rows[name][key])
    return dict(best_fixed=best, gaps_percent={name: 100 * (r[key] / rows[best][key] - 1)
                                              for name, r in rows.items()},
                cold_saving_vs_zero_s=rows["zero"][key] - rows["cold"][key])


def _summarize(cases, field):
    result = {}
    for method in cases[0]["runs"]:
        gaps = [c[field]["gaps_percent"][method] for c in cases]
        result[method] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps))
    return result


def _costs(rows):
    # All real launches include work outside the timed update loop.
    # Compare complete runs first, then decompose the difference using
    # non-overlapping clocks. A small loop gain may not cover selection.
    direct, trial = rows["zero"], rows["cold"]
    loop_gain = direct["training_s"] - trial["training_s"]
    selection_cost = trial["selection_s"] - direct["selection_s"]
    total = direct["wall_s"] - trial["wall_s"]
    return dict(route_changed=trial["devices"] != direct["devices"], loop_saved_s=loop_gain,
                extra_selection_s=selection_cost, other_extra_s=loop_gain - selection_cost - total,
                wall_saved_s=total, fixed_joint_saved_s=rows["single"]["wall_s"] - rows["joint"]["wall_s"])


def _paired(cases, order):
    """Within a seed, compare each method and retain both actual device lists."""
    pairs = []
    for seed in sorted({c["seed"] for c in cases}):
        matched = {c["group"]: c["runs"] for c in cases if c["seed"] == seed}
        for name in order:
            a, b = [matched[k][name] for k in ("control", "shift")]
            deltas = [y["mean_step_ms"] - x["mean_step_ms"]
                      for x, y in zip(a["intervals"], b["intervals"], strict=True)]
            same = a["devices"] == b["devices"]
            pairs.append(dict(seed=seed, arm=name, control=a["devices"], shift=b["devices"],
                              same_devices=same, extra_wall_s=b["wall_s"] - a["wall_s"],
                              extra_ms_per_step=deltas, middle_minus_before_ms=deltas[1] - deltas[0] if same else None))
    return pairs


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG
    from benchmarks.run_training_shift import BUDGET, CASES, END, LIMIT, ORDER, PROTOCOL, SPEC, START, TOLERANCE

    device, workers = data["accelerator"], data["workers"]
    _require(device in ("mps", "cuda:0"), "Unknown accelerator")
    _integer(workers, "worker count")
    _require(workers <= 6, "Too many CPU workers")
    _same({k: x for k, x in data.items() if k not in ("preparation", "cases")},
          dict(complete=True, accelerator=device, protocol=PROTOCOL, batch=64, cpu_threads=4, workers=workers,
               tolerance=TOLERANCE, budget_seconds=BUDGET, precision="float32"), "study settings")
    prep = data["preparation"]
    receipt = prep["receipt"]
    _require(set(prep) == {"receipt", "wall_s"} and set(receipt) == {"files", "bytes", "seconds"},
             "Invalid preparation")
    for key in ("files", "bytes"):
        _integer(receipt[key], key)
    _number(receipt["seconds"], "compilation", positive=True)
    _number(prep["wall_s"], "startup", positive=True)
    _require(prep["wall_s"] >= receipt["seconds"], "Impossible preparation time")
    _require(type(data["cases"]) is list and len(data["cases"]) == len(CASES), "Incomplete training shift study")
    cases, fixtures, curves = [], {}, defaultdict(list)
    launches, sources, intervals_seen, histories, pressures = (set() for _ in range(5))
    for case, (seed, group, order) in zip(data["cases"], CASES, strict=True):
        _same([case["group"], case["seed"], case["steps"], case["order"], list(case["runs"])],
              [group, seed, LIMIT, list(order), list(order)], "training order")
        _same(case["workload_config"], CONFIG, "TinyDecoder configuration")
        _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False), "optimizer")
        fixture = case["fixture"]
        _require(set(fixture) == {"train", "valid", "corpus", "initial_weights"}, "Invalid fixture")
        for v in (*fixture.values(), case["source_sha256"]):
            _hash(v, "fixture or source")
        _same(fixtures.setdefault(seed, fixture), fixture, "paired inputs")
        sources.add((fixture["valid"], fixture["corpus"], case["source_sha256"]))
        keys = set()
        result = _observations(case, device, [], keys, spec=SPEC)
        _require(len(keys) == 1 and not histories.intersection(keys), "Wrong or reused history scope")
        histories.update(keys)
        rows = result["runs"]
        _require(rows["cold"]["source"] == "measured" and rows["cold"]["completed_candidates"] == 2
                 and rows["zero"]["source"] == "budget" and rows["zero"]["completed_candidates"] == 0,
                 "Missing full probe or zero-budget control")
        for name, row in case["runs"].items():
            _require(rows[name]["reached"] and row["steps"] > END, "Missing recovery or missed validation target")
            digest = row["report_sha256"]
            _hash(digest, "raw report")
            signature = _digest([row["quality"], row["phases_s"], row["startup_s"]])
            _require(signature not in intervals_seen and digest not in launches, "Reused training run")
            launches.add(digest)
            intervals_seen.add(signature)
            _compute(row)
            load = _load_interval(row, workers if group == "shift" else 0, START, END)
            if load:
                fingerprint = _digest(load)
                _require(fingerprint not in pressures, "Repeated competition trace")
                pressures.add(fingerprint)
            for p in row["quality"]["trajectory"]:
                curves[seed, p["step"]].append(p["loss"])
            rows[name].update(competition=load, **intervals(row, (START, END)))
        result.update(end_to_end=_gaps(rows, "wall_s"), time_to_target=_gaps(rows, "first_hit_s"),
                      costs=_costs(rows))
        cases.append(result)
    _require(len(sources) == 1 and all(len({v[k] for v in fixtures.values()}) == len(fixtures)
                                       for k in ("train", "initial_weights")), "Different sources or repeated seed")
    gap = max(max(v) - min(v) for v in curves.values())
    _require(gap <= TOLERANCE, "Cross-condition validation gap exceeds tolerance")
    metrics = ("end_to_end", "time_to_target")
    summaries = {group: {field: _summarize([c for c in cases if c["group"] == group], field) for field in metrics}
                 for group in ("control", "shift")}
    return dict(complete=True, accelerator=device, training_runs=len(launches), competition_runs=len(pressures),
                max_validation_difference=gap, all_targets_reached=True, preparation=prep, workers=workers,
                cases=cases, groups=summaries, pairs=_paired(cases, ORDER),
                **{field: _summarize(cases, field) for field in metrics})


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
        raise ValueError("Malformed training shift study") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--input", type=Path, help="A new run_training_shift.py summary")
    options.add_argument("--report", type=Path, help="Inspect a TinyDecoder --target-loss JSON file")
    options.add_argument("--previous", action="store_true", help="Replay the earlier long-job measurements")
    args = parser.parse_args(argv)
    try:
        if args.report:
            value = inspect_report(_load(args.report))
        elif args.previous:
            value = previous(_load(Path(__file__).with_name("expected-steps-m5.json")))
        else:
            value = replay(_load(args.input or Path(__file__).with_name("training-shift-m5.json")))
        print(json.dumps(value, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
