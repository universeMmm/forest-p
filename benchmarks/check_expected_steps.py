"""Replay admission on prior seeds before inspecting each held-out outcome."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_probe_payback import _observations
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _forecast(previous, limit, every):
    """Only previously audited reference runs can supply these fields."""
    observations = []
    for case in previous:
        ref = case["runs"]["single"]
        hit = ref["quality"]["first_hit_step"]
        if hit is None or hit % every:
            reason = "not_reached" if hit is None else "off_schedule"
            count = limit
        else:
            reason = "capped" if hit > limit else "hit"
            count = min(hit, limit)
        observations.append(dict(seed=case["seed"], max_steps=case["steps"], sha256=ref["report_sha256"],
                                 first_hit_step=hit, reason=reason, used_steps=count))
    expected = sorted(obs["used_steps"] for obs in observations)[len(observations) // 2]
    return dict(method="upper_median", count=len(previous), single_seed=len(previous) == 1,
                observations=observations, expected_steps=expected)


def _comparison(rows, field):
    from benchmarks.run_expected_steps import FIXED

    eligible = [k for k in FIXED if rows[k]["reached"]]
    best = min(eligible, key=lambda k: rows[k][field]) if eligible else None
    gaps = {k: (100 * (r[field] / rows[best][field] - 1) if best and r["reached"] else None)
            for k, r in rows.items()}
    direct, cold, forecast = (rows[k] for k in ("zero", "cold", "forecast"))
    def saving(row):
        if direct["reached"] and row["reached"]:
            return direct[field] - row[field]
    gain = saving(cold)
    # A faster clock on the same route does not demonstrate a useful probe.
    if gain is None or gain == 0 or (gain > 0 and cold["devices"] == direct["devices"]):
        reference = "inconclusive"
    else:
        reference = "probe_faster" if gain > 0 else "direct_faster"
    action = "probed" if forecast["source"] == "measured" else "skipped"
    if not forecast["reached"] or reference == "inconclusive" or (
            action == "skipped" and forecast["completed_candidates"]):
        outcome = "inconclusive"
    elif reference == "probe_faster":
        outcome = "admitted_opportunity" if action == "probed" else "missed_opportunity"
    else:
        outcome = "unprofitable_probe" if action == "probed" else "avoided_probe"
    return dict(best_fixed=best, gaps_percent=gaps, cold_saving_s=gain, forecast_saving_s=saving(forecast),
                action=action, paired_reference=reference, admission=outcome)


def _summary(cases, metric):
    from benchmarks.run_expected_steps import ORDER
    result = {}
    for name in ORDER:
        gaps = [case[metric]["gaps_percent"][name] for case in cases]
        values = [x for x in gaps if x is not None]
        result[name] = dict(eligible=len(values), median_gap_percent=median(values) if values else None,
                            worst_gap_percent=max(values, default=None))
    return dict(methods=result, admission=dict(Counter(case[metric]["admission"] for case in cases)))


def _group(cases, collection):
    """Keep paired results separate from the cost of gathering new priors."""
    result = {}
    for metric in ("end_to_end", "time_to_target"):
        rollup = _summary(cases, metric)
        labels = {case[metric]["paired_reference"] for case in cases}
        rollup["paired_direction"] = next(iter(labels)) if len(labels) == 1 else "inconclusive"
        result[metric] = rollup
    net = [case["end_to_end"]["forecast_saving_s"] for case in cases]
    result["forecast_saving_vs_zero_s"] = sum(net) if None not in net else None
    result["after_collection_s"] = sum(net) - collection if None not in net else None
    return result


def _replay(data):
    from benchmarks.check_profile_reuse import CONFIG
    from benchmarks.run_expected_steps import BUDGET, DESIGNS, ORDER, PROTOCOL, TOLERANCE, design

    device = data["accelerator"]
    _require(device in ("mps", "cuda:0"), "Unknown accelerator")
    _same({k: x for k, x in data.items() if k not in ("preparation", "cases")},
          dict(complete=True, accelerator=device, protocol=PROTOCOL, batch=64, cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, precision="float32"), "study settings")
    prep = data["preparation"]
    receipt = prep["receipt"]
    _require(set(prep) == {"receipt", "wall_s"} and set(receipt) == {"files", "bytes", "seconds"}
             and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("files", "bytes")),
             "Invalid bytecode receipt")
    _number(receipt["seconds"], "compilation", positive=True)
    _number(prep["wall_s"], "startup", positive=True)
    _require(prep["wall_s"] >= receipt["seconds"], "Impossible preparation time")
    count = sum(len(priors) + len(tests) for *_, priors, tests in DESIGNS)
    _require(type(data["cases"]) is list and len(data["cases"]) == count, "Missing or duplicate case")
    sources, inputs, weights, launches, signatures, histories = (set() for _ in range(6))
    cursor = 0
    cases, priors = [], {}
    for group, target, every, limit, prior_seeds, held_out in DESIGNS:
        previous = []
        spec = design(target, every)
        for seed in prior_seeds + held_out:
            case = data["cases"][cursor]
            cursor += 1
            collecting = seed in prior_seeds
            order = ("single",) if collecting else ORDER if seed == held_out[0] else ORDER[::-1]
            _same([case["group"], case["seed"], case["steps"], case["order"], list(case["runs"])],
                  [group, seed, limit, list(order), list(order)], "workload, held-out split or order")
            _same(case["workload_config"], CONFIG, "TinyDecoder configuration")
            _same(case["optimizer"], dict(name="AdamW", lr=.0003, foreach=False, fused=False), "optimizer")
            fixture = case["fixture"]
            _require(set(fixture) == {"train", "valid", "corpus", "initial_weights"}, "Invalid fixture")
            for v in (*fixture.values(), case["source_sha256"]):
                _hash(v, "input or code")
            sources.add((fixture["valid"], fixture["corpus"], case["source_sha256"]))
            inputs.add(fixture["train"])
            weights.add(fixture["initial_weights"])
            _require(len(sources) == 1 and len(inputs) == len(weights) == cursor, "Different code or repeated fixture")
            expected = None if collecting else _forecast(previous, limit, every)
            for name, row in case["runs"].items():
                _same(row["quality_prior"], expected if name == "forecast" else None, "prior seed evidence")
                digest = row["report_sha256"]
                _hash(digest, "report digest")
                signature = _digest([row[k] for k in ("phases_s", "startup_s", "quality")])
                _require(digest not in launches and signature not in signatures, "Repeated training run")
                signatures.add(signature)
                launches.add(digest)
            keys = set()
            forecasts = {} if collecting else {"forecast": expected["expected_steps"]}
            result = _observations(case, device, [], keys, spec=spec, forecasts=forecasts)
            if collecting:
                previous.append(case)
                continue
            _require(len(keys) == 1 and not histories.intersection(keys), "Inconsistent timing history scope")
            histories.update(keys)
            rows = result["runs"]
            _require(rows["cold"]["source"] == "measured" and rows["cold"]["completed_candidates"] == 2
                     and rows["zero"]["source"] == "budget" and rows["zero"]["completed_candidates"] == 0,
                     "Missing full probe or zero-budget control")
            result["forecast"] = expected
            result["actual_minus_expected_steps"] = rows["forecast"]["steps"] - expected["expected_steps"]
            for name in ("cold", "forecast"):
                decision = case["runs"][name]["device_selection"]
                chosen = next((c for c in decision["candidates"] if c["ranks"] == decision["selected_ranks"]), None)
                rows[name]["projected_seconds"] = chosen["projected_seconds"] if chosen else None
            result["end_to_end"] = _comparison(rows, "wall_s")
            result["time_to_target"] = _comparison(rows, "first_hit_s")
            cases.append(result)
        priors[group] = dict(seeds=list(prior_seeds), total_wall_s=sum(p["runs"]["single"]["wall_s"] for p in previous),
                             steps=[p["runs"]["single"]["steps"] for p in previous])
    return dict(complete=True, accelerator=device, training_runs=len(launches), prior_runs=cursor - len(cases),
                held_out_runs=sum(len(case["runs"]) for case in cases), preparation=prep, priors=priors,
                max_validation_difference=max(case["validation_difference"] for case in cases),
                all_targets_reached=all(row["quality"]["reached"] for case in data["cases"]
                                        for row in case["runs"].values()),
                cases=cases, end_to_end=_summary(cases, "end_to_end"), time_to_target=_summary(cases, "time_to_target"),
                groups={name: _group([c for c in cases if c["group"] == name], costs["total_wall_s"])
                        for name, costs in priors.items()})


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
        raise ValueError("Malformed expected-step study") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("expected-steps-m5.json"))
    args = parser.parse_args(argv)
    try:
        value = replay(_load(args.input))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
