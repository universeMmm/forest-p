"""Replay three calibrations, paired controls and early stops during a load shift."""
import argparse
from collections import Counter, defaultdict
import json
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


def _reference(repeats, field):
    """Classify a phase only if both fresh probes beat or trail both direct runs."""
    direct, fresh = ([r[method][field] for r in repeats] for method in ("zero", "cold"))
    if max(fresh) < min(direct):
        return "probe_faster"
    if min(fresh) > max(direct):
        return "direct_faster"
    return "overlap"


def _outcome(row, reference):
    if row["source"] == "budget" and row["completed_candidates"]:
        return "partial"
    if reference == "overlap":
        return "inconclusive"
    if row["source"] == "measured":
        return "unprofitable_probe" if reference == "direct_faster" else "profitable_probe"
    return "missed_opportunity" if reference == "probe_faster" else "avoided_probe"


def _summary(rows, field):
    from benchmarks.run_history_shift import FIXED, ORDER, PHASES

    phases, results = {}, {}
    for index, phase in enumerate(PHASES):
        pair = rows[2 * index:2 * index + 2]
        ref = _reference(pair, field)
        winners = [min(FIXED, key=lambda m: r[m][field]) for r in pair]
        phases[phase] = dict(reference=ref, best_fixed=winners, timings={
            method: [r[method][field] for r in pair] for method in ORDER})
    for method in ORDER:
        times, diffs, gaps, outcomes = [], [], [], Counter()
        for i, r in enumerate(rows):
            duration = r[method][field]
            times.append(duration)
            diffs.append(duration - r["zero"][field])
            gaps.append(100 * (duration / min(r[k][field] for k in FIXED) - 1))
            if method in ("three", "three_median"):
                outcomes[_outcome(r[method], phases[PHASES[i // 2]]["reference"])] += 1
        deltas = [abs(a - b) for a, b in zip(times[::2], times[1::2], strict=True)]
        results[method] = dict(median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                               median_extra_vs_zero_s=median(diffs), repeat_spread_s=deltas,
                               outcomes=dict(outcomes))
    return dict(phases=phases, methods=results)


def _replay(data):
    from benchmarks.check_cpu_load import _competition
    from benchmarks.check_profile_reuse import CONFIG
    from benchmarks.run_history_shift import BUDGET, DESIGN, PROTOCOL, SEED, TOLERANCE, cases

    device, workers = data["accelerator"], data["workers"]
    _require(device in ("mps", "cuda:0"), "Unexpected accelerator")
    _integer(workers, "competition workers")
    _require(1 <= workers <= 6, "Incorrect worker count")
    _same({k: v for k, v in data.items() if k not in ("preparation", "cases")},
          dict(accelerator=device, protocol=PROTOCOL, workers=workers, batch=64, precision="float32",
               cpu_threads=4, budget_seconds=BUDGET, tolerance=TOLERANCE, complete=True), "study settings")
    prep = data["preparation"]
    rec = prep["receipt"]
    _require(set(prep) == {"receipt", "wall_s"} and set(rec) == {"seconds", "files", "bytes"}
             and all(type(rec[k]) is int and rec[k] > 0 for k in ("files", "bytes")), "Invalid import preparation")
    _number(prep["wall_s"], "preparation cost", positive=True)
    _number(rec["seconds"], "compilation cost", positive=True)
    _require(rec["seconds"] <= prep["wall_s"], "Impossible compilation time")
    expected = list(cases())
    _require(type(data["cases"]) is list and len(data["cases"]) == len(expected), "Incomplete study")
    prior, keys, cpus, jobs = [], set(), set(), []
    fixed, batches, checks = set(), {}, defaultdict(list)
    samples, pressure, sources = defaultdict(list), [], defaultdict(Counter)
    intervals, launches = set(), set()
    for item, (phase, limit, order) in zip(data["cases"], expected, strict=True):
        _same([item["group"], item["seed"], item["steps"], item["order"], list(item["runs"])],
              [phase, SEED, limit, list(order), list(order)], "seed, budget or order")
        _same(item["workload_config"], CONFIG, "TinyDecoder config")
        _same(item["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False), "optimizer")
        _hash(item["source_sha256"], "workload")
        fixture = item["fixture"]
        _require(set(fixture) == {"corpus", "initial_weights", "train", "valid"}, "Invalid fixture")
        for k, v in fixture.items():
            _hash(v, k)
        fixed.add(tuple(fixture[k] for k in ("corpus", "initial_weights", "valid")) + (item["source_sha256"],))
        _require(batches.setdefault(limit, fixture["train"]) == fixture["train"], "Held-out input changed")
        result = _observations(item, device, prior, keys, spec=DESIGN)
        for name, row in item["runs"].items():
            env = row["environment"]
            signature = _digest({k: v for k, v in row.items() if k != "environment"})
            _require(signature not in launches, "A launch was counted twice")
            launches.add(signature)
            fields = {"before", "after"}
            observed = _competition(dict(before=env["before"], after=env["after"], wall_s=row["wall_s"],
                                         competition_start=env.get("start"), competition_end=env.get("end")),
                                    phase == "competition", workers, cpus)
            if phase == "competition":
                fields.update(("start", "end"))
                interval = _digest([env["start"], env["end"]])
                _require(interval not in intervals, "Repeated CPU competition interval")
                intervals.add(interval)
                pressure.append(observed["average_cores"])
            _require(set(env) == fields, "Unexpected load block")
            for label in ("before", "after"):
                samples[phase].append(observed[label])
            for point in row["quality"]["trajectory"]:
                checks[point["step"]].append(point["loss"])
            seen = result["runs"][name]
            if phase == "calibration":
                _require(seen["steps"] == limit and seen["source"] == "measured", "Incomplete collection")
            else:
                _require(seen["reached"] and seen["first_hit_s"] > 0, "No verified time to target")
                if name in ("three", "three_median"):
                    _require(seen["available"] == 3 and seen["cost_source"] == "history"
                             and seen["cost_prior"]["runs"] == 3, "Not three eligible calibrations")
                if name == "cold":
                    _require(seen["source"] == "measured", "Fresh counterfactual needs a full measurement")
                sources[name][seen["source"]] += 1
        if phase != "calibration":
            jobs.append(result["runs"])
    _require(len(keys) == len(fixed) == len(cpus) == 1 and len(set(batches.values())) == 2,
             "Mixed workload, history, hardware or input")
    _require(len(prior) == len({p["history_sha256"] for p in prior})
             == len({p["stored"]["calibration_sha256"] for p in prior}) == 3, "Duplicate launch or snapshot")
    logical, = cpus
    _require(workers <= logical * 3 // 5, "Excess competition workers")
    difference = max(max(v) - min(v) for v in checks.values())
    _require(difference <= TOLERANCE, "Validation drift across repetitions")
    return dict(complete=True, accelerator=device, logical_cpus=logical, workers=workers,
                training_runs=sum(len(item["runs"]) for item in data["cases"]), calibration_runs=len(prior),
                target_runs=sum(map(len, jobs)), calibration_wall_s=[p["wall_s"] for p in prior],
                preparation=prep, target_loss=DESIGN.target, validate_every=DESIGN.every,
                hit_steps=dict(Counter(r["steps"] for rows in jobs for r in rows.values())),
                max_validation_difference=difference, observations={ph: dict(Counter(v)) for ph, v in samples.items()},
                competition_runs=len(pressure), median_competing_cores=median(pressure),
                sources={k: dict(v) for k, v in sources.items()},
                end_to_end=_summary(jobs, "wall_s"), time_to_target=_summary(jobs, "first_hit_s"),
                admission=[{name: {key: job[name][key] for key in ("source", "reason", "cost_prior", "offline_at_stop")}
                            for name in ("three", "three_median")} for job in jobs])


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            value = _replay(data)
        _digest(value)
        return value
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError("Malformed history shift report") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("history-shift-m5.json"))
    args = parser.parse_args(argv)
    try:
        value = replay(_load(args.input))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
