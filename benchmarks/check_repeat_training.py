"""Verify sequential launches and compare cumulative costs of matched training jobs offline."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_preview import _decision, _forecast
from benchmarks.check_probe_budget import _feedback, _rebuild
from benchmarks.check_probe_payback import _observations
from benchmarks.check_probe_windows import _same, _trial
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


class _Chain:
    """Reconstruct each route with only that policy's previously committed rows."""

    def __init__(self, accelerator, prior, *, steps=None, jobs=None, arms=None):
        from benchmarks.run_repeat_training import AUTO, CASES, STEPS

        self.steps = STEPS if steps is None else steps
        self.jobs = len(CASES) if jobs is None else jobs
        self.accelerator = accelerator
        self.previous = {name: list(prior) if name != "zero" else [] for name in (arms or AUTO)}
        self.cache_writes = {}

    def check(self, row, name, keys):
        from benchmarks.run_repeat_training import BUDGET
        from benchmarks.run_cpu_switch import _profiles
        from forest_p import _selection_history as history
        from forest_p._device_selection import AutoDevices

        previous = self.previous[name]
        count = len(previous)
        groups = {history._ranks(g): list(g) for g in ((0,), (0, 1))}
        writer = self.cache_writes.get(name)
        cached = previous[writer] if writer is not None else None
        _same(row["snapshot"], dict(rows=count, history_sha256=previous[-1]["history_sha256"] if count else None,
                                    cache_sha256=cached["cache"]["cache_sha256"] if cached else None),
              "pre-launch history and cache")
        rows = []
        for index, earlier in enumerate(previous):
            stored = earlier["stored"]
            trial = None
            if earlier["source"] == "measured":
                trial = dict(seconds=earlier["selection_s"], candidates=_profiles(earlier["device_selection"]))
            rows.append((history._ranks(stored["ranks"]), stored["source"], stored["elapsed_s"], stored["predicted_s"],
                         None, stored["steps"], json.dumps(trial) if trial else None,
                         json.dumps(stored["first_batch"]), index + 1))
        # Cache writes precede the corresponding commit. Repeated reads
        # never move that write beyond a later failure or drift barrier.
        controls = (history._decision(groups, rows[::-1], .05, steps=self.steps,
                                      cached_winner=cached["device_selection"]["selected_ranks"] if cached else None,
                                      cached_at=writer + .5 if cached else None)
                    if rows else dict(invalidate=False, reason="no_history", observations=[], recommended_ranks=None))
        _require(controls["recommended_ranks"] is None, "Unexpected history winner in a short series")
        errors = {} if name == "robust" else None
        samples = history._calibration_samples(rows, groups, 5, None, None, errors=errors, error_steps=self.steps)
        blocked = controls["invalidate"] or controls.get("discard_cache")
        reuse = None if blocked else cached
        costs = [] if reuse or controls["invalidate"] else [(length, trial["seconds"]) for length, trial in samples]
        policy = AutoDevices(lambda: None, self.steps, "tiny", root_node=0, accelerator_primary=True,
                             expected_runs=self.jobs - self.index, repeats=5, inline_single=True,
                             cache_dir="C", history_dir="H", probe_payback=name if name != "zero" else "optimistic",
                             guard_probe_budget=True, probe_budget_seconds=0. if name == "zero" else BUDGET)
        decision, raw = _rebuild(row, name, policy, self.accelerator, keys, controls=controls,
                                 samples=samples, reused=reuse, costs=costs, errors=errors)
        _require(row["forest_p_operators_enabled_in_training"] is True, "Unexpected training operators")
        _hash(row["history_sha256"], "committed history")
        _require(row["history_sha256"] != row["snapshot"]["history_sha256"], "History did not advance")
        timing = decision["plan"].get("probe_timing", [])
        traces = row["trial_traces"]
        _require(type(traces) is list and len(timing) == len(traces), "Invalid trial count")
        for record, trace in zip(timing, traces, strict=True):
            _trial(record, trace, decision["roster"], 5, 1)
        # A vetoed file can stay on disk when no replacement probe is affordable.
        _feedback(row, decision, raw, count, cached)
        if decision["cache_written"]:
            self.cache_writes[name] = count
        previous.append(row)
        return dict(invalidated=bool(blocked), reason=decision["reason"], reference_jobs=count)


def _case(case, seed, limit, order, *, config=None):
    from benchmarks.check_profile_reuse import CONFIG

    _same([case["group"], case["seed"], case["steps"], case["order"], list(case["runs"])],
          ["fixed", seed, limit, list(order), list(order)], "case, seed or launch order")
    _same(case["workload_config"], CONFIG if config is None else config, "model")
    _same(case["optimizer"], dict(name="AdamW", lr=.0003, fused=False, foreach=False), "optimizer")
    _hash(case["source_sha256"], "workload source")
    fixture = case["fixture"]
    _require(set(fixture) == {"train", "valid", "initial_weights", "corpus"}, "Unknown fixture")
    for key, value in fixture.items():
        _hash(value, key)
    for row in case["runs"].values():
        _hash(row["report_sha256"], "raw report")
        _require(row["quality_prior"] is None, "Unexpected step forecast")


def _prior(data, keys):
    from benchmarks.run_preview import SPEC

    previous = []
    pair = data["prior"]
    _require(type(pair) is list and len(pair) == 2, "Two pre-study calibrations required")
    origin = data["origin"]
    _require(origin in ("previous", "new"), "Unknown calibration origin")
    if origin == "previous":
        _require(data["preparation"] is None, "Duplicate preparation cost")
        seeds = (55101, 55102)
    else:
        seeds = (55201, 55202)
        prep = data["preparation"]
        receipt = prep["receipt"]
        _number(prep["wall_s"], "preparation", positive=True)
        _number(receipt["seconds"], "compilation", positive=True)
        _require(prep["wall_s"] >= receipt["seconds"] and all(type(receipt[k]) is int and receipt[k] > 0
                 for k in ("files", "bytes")), "Invalid preparation")
    for seed, name, case in zip(seeds, SPEC.collect, pair, strict=True):
        _case(case, seed, 64, (name,))
        _observations(case, data["accelerator"], previous, keys, spec=SPEC)
        row = case["runs"][name]
        if origin == "previous":
            _require(len(row["previews"]) == 1, "Missing original preview")
            _forecast(row, name, previous, row["previews"][0], 1)
        else:
            _require("previews" not in row, "Unexpected original preview")
    return previous


def _inputs(cases, candidate, reference, *, prior_cost=0.):
    from benchmarks.run_repeat_training import TOLERANCE

    def series(name):
        output = []
        for case in cases:
            row = case["runs"][name]
            output.append(dict(job_id=str(case["seed"]), wall_seconds=row["wall_s"],
                               steps=row["steps"], validation_loss=row["loss"], source=row["source"] or "manual",
                               selection_seconds=row["selection_s"]))
        return output

    return dict(baseline=series(reference), candidate=series(candidate), tolerance=TOLERANCE,
                candidate_setup_seconds=prior_cost)


def _accounting(data, previous):
    from benchmarks.run_repeat_training import AUTO
    from forest_p.payback import compare_runs, Run

    def compare(name, reference, cost=0.):
        args = _inputs(data["cases"], name, reference, prior_cost=cost)
        for field in ("baseline", "candidate"):
            args[field] = [Run(**row) for row in args[field]]
        return compare_runs(**args)

    candidates = ("single", "joint", *AUTO)
    costs = {name: math.fsum(c["runs"][name]["wall_s"] for c in data["cases"]) for name in candidates}
    best = min(("single", "joint"), key=costs.get)
    prior_cost = math.fsum(r["wall_s"] for r in previous)
    return dict(total_seconds=costs, best_manual=best, prior_seconds=prior_cost,
                against_best_manual={name: compare(name, best) for name in AUTO},
                against_zero={name: compare(name, "zero") for name in ("eligible", "optimistic")},
                eligible_vs_default=compare("eligible", "optimistic"),
                including_prior_vs_zero={name: compare(name, "zero", prior_cost) for name in ("eligible", "optimistic")})


def _replay(data):
    from benchmarks.run_repeat_training import AUTO, BUDGET, CASES, PROTOCOL, STEPS, TOLERANCE

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _require(isinstance(data["trainer_version"], str) and data["trainer_version"].strip(), "Missing trainer version")
    _same({k: v for k, v in data.items() if k not in ("origin", "trainer_version", "prior", "cases",
                                                      "preparation", "preflight")},
          dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "series protocol")
    _require(type(data["cases"]) is list and len(data["cases"]) == len(CASES), "Incomplete series")
    keys = set()
    previous = _prior(data, keys)
    preflight = data["preflight"]
    check = _decision(data["cases"][0]["runs"]["eligible"], "two_eligible", previous,
                      preflight["report"], len(CASES), preflight["wall_s"])
    # This preflight precedes a real four-job series. It is a forecast, not
    # one of the jobs or a guarantee that its predicted benefit will occur.
    check.pop("hypothetical")
    chains = _Chain(accelerator, previous)
    groups = []
    for index, (case, (seed, order)) in enumerate(zip(data["cases"], CASES, strict=True)):
        _case(case, seed, STEPS, order)
        chains.index = index
        result = _observations(case, accelerator, [], keys, sequence=chains)
        fields = ("wall_s", "training_s", "selection_s", "source", "loss", "devices", "invalidated", "reason")
        summary = {name: {k: value[k] for k in fields if k in value} for name, value in result["runs"].items()}
        best = min(("single", "joint"), key=lambda name: summary[name]["wall_s"])
        for name in AUTO:
            summary[name]["gap_vs_fastest_manual_percent"] = 100 * (
                summary[name]["wall_s"] / summary[best]["wall_s"] - 1)
        groups.append(dict(seed=seed, validation_difference=result["validation_difference"], runs=summary,
                           fastest_manual=best))
    all_cases = data["prior"] + data["cases"]
    _require(len(keys) == 1 and len({(c["source_sha256"], c["fixture"]["corpus"], c["fixture"]["valid"])
                                    for c in all_cases}) == 1, "Different hosts, sources or validation data")
    for field in ("train", "initial_weights"):
        _require(len({c["fixture"][field] for c in all_cases}) == len(all_cases), "Duplicate fixture")
    ids = [r["report_sha256"] for c in all_cases for r in c["runs"].values()]
    _require(len(ids) == len(set(ids)), "Duplicate raw report")
    _require(all(len(chains.previous[k]) == len(CASES) + (0 if k == "zero" else 2) for k in AUTO),
             "Broken history chain")
    gaps = {}
    for name in AUTO:
        observed = [group["runs"][name]["gap_vs_fastest_manual_percent"] for group in groups]
        gaps[name] = dict(median=median(observed), worst=max(observed))
    return dict(complete=True, training_runs=len(ids) - 2, trainer_version=data["trainer_version"],
                comparison_groups=len(groups), comparisons=groups, forecast=check,
                per_seed_manual_gap_percent=gaps,
                accounting=_accounting(data, previous))


def replay(data):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            result = _replay(data)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed repeat training report ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("repeat-training-m5.json"))
    parser.add_argument("--export", choices=("eligible", "optimistic"),
                        help="After verification print inputs for python -m forest_p.payback, compared with zero budget")
    args = parser.parse_args(argv)
    try:
        data = _load(args.input)
        result = replay(data)
        if args.export:
            with _offline_package(_PACKAGE):
                result = _inputs(data["cases"], args.export, "zero")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
