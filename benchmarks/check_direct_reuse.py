"""Reconstruct dynamic manual, zero-budget, remeasurement and direct-reuse launches offline."""
import argparse
from dataclasses import replace
import json
from math import fsum
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_launch_cost import _pinned
from benchmarks.check_probe_budget import _feedback, _rebuild
from benchmarks.check_probe_payback import _inputs, _observations
from benchmarks.check_probe_windows import _same, _trial
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.check_repeat_training import _case, _inputs as _payback_inputs
from benchmarks.check_robust_probe import _margin
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


def _preview(row, policy, decision, trials):
    """Check the no-write inventory and rebuild the preview from the two earlier reports."""
    from forest_p._device_selection import _score
    from forest_p._selection_preview import summarize

    _require(type(row["previews"]) is list and len(row["previews"]) == 1, "Expected one reuse preview")
    record, = row["previews"]
    _same(sorted(record), ["after", "before", "report", "runs", "wall_s"], "preview fields")
    _same(record["runs"], 1, "preview run budget")
    _hash(record["before"], "preview inputs")
    _require(record["before"] == record["after"], "Preview mutated the working directory")
    _number(record["wall_s"], "preview wall time", positive=True)
    report = record["report"]
    _number(report["preview_seconds"], "preview time", positive=True)
    _require(report["preview_seconds"] <= record["wall_s"], "Step preview exceeds process time")
    scores = [_score(policy, trial["candidates"]) for _, trial in trials]
    expected = summarize(policy, decision, ((0,), (0, 1)), (0,), perf_counter(), scores=scores)
    expected["preview_seconds"] = report["preview_seconds"]
    _same(report, expected, "pre-launch profile evidence")
    _require(report["estimate"]["profile_count"] == len(trials), "Wrong number of independent profiles")


def _reuse(row, policy, accelerator, keys, samples, controls, *, preview=True):
    from forest_p._device_selection import _probe_plan, _reuse_profiles
    from forest_p._selection_history import _independent_profiles

    policy = replace(policy, reuse_calibrations=True, probe_budget_seconds=0.)
    key = row["device_selection"]["history_key"]
    _hash(key, "reuse history key")
    keys.add(key)
    trials = _independent_profiles(samples)
    plan = _probe_plan(policy, 2)
    expected = _reuse_profiles(policy, None, ((0,), (0, 1)), key, controls, plan, trials=trials)
    used = expected is not None
    if not used:
        expected = dict(selected_ranks=[0], baseline_rank=None, candidates=[], steps=policy.steps,
                        reason=plan["skip_reason"], probe_steps=plan["probe_steps"])
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    plan.update(completed_candidates=0, candidate_count=2, pruned_candidates=1, overrun_seconds=0.)
    expected.update(roster=roster, source="profiles" if used else "budget", action="reuse" if used else "direct",
                    cache_written=False, plan=plan, history_key=key, history=controls, calibration_seconds=row["selection_s"])
    _same(row["device_selection"], expected, "direct reuse decision")
    _same([row["source"], row["devices"]], [expected["source"], [roster[r]["device"] for r in expected["selected_ranks"]]],
          "direct reuse workers")
    if preview:
        _preview(row, policy, expected, [] if controls["invalidate"] else trials)
    return expected


class _Frozen:
    """Only the two collector reports may supply prior evidence. Manual jobs use their own shortlist."""

    def __init__(self, accelerator, prior, steps, *, preview=True):
        self.accelerator = accelerator
        self.prior = prior
        self.steps = steps
        self.manual_keys = set()
        self.preview = preview

    def check(self, row, name, keys):
        from benchmarks.run_direct_reuse import MANUAL, SPEC

        n, snapshot, _, policy, samples, controls = _inputs(row, name, self.steps, self.prior, SPEC)
        _number(row["selection_s"], "selection", positive=True)
        _hash(row["history_sha256"], "committed history")
        if snapshot:
            _require(row["history_sha256"] != snapshot["history_sha256"], "History did not advance")
        _require((self.preview and name == "profiles") == ("previews" in row), "Unexpected or missing preview")
        if name in MANUAL:
            policy = replace(policy, fixed_ranks=MANUAL[name], accelerator_primary=False, probe_budget_seconds=0.)
            _pinned(row, policy, self.accelerator, self.manual_keys)
            _same(row["trial_traces"], [], "manual trial traces")
            return {}
        if name == "profiles":
            decision = _reuse(row, policy, self.accelerator, keys, samples, controls, preview=self.preview)
            profiles = []
        else:
            costs = []
            if name == "fresh":
                policy = replace(policy, max_probe_fraction=None)
                if not controls["invalidate"]:
                    costs = [(length, trial["seconds"]) for length, trial in samples]
            decision, profiles = _rebuild(row, name, policy, self.accelerator, keys, costs=costs,
                                          samples=samples, controls=controls)
            _require(decision["source"] == ("measured" if name == "fresh" else "budget"),
                     "Expected a complete fresh trial or zero-budget control")
        timing = decision["plan"].get("probe_timing", [])
        traces = row["trial_traces"]
        _require(type(traces) is list and len(traces) == len(timing), "Mismatched trial traces")
        for item, trace in zip(timing, traces, strict=True):
            _trial(item, trace, decision["roster"], 5, 1)
        _feedback(row, decision, profiles, n, None)
        return {}


def _comparison(case, verified):
    runs = {}
    for name, row in case["runs"].items():
        info = verified["runs"][name]
        item = {k: info[k] for k in ("loss", "wall_s", "training_s", "selection_s", "source", "devices")}
        plan, stored, phases = row["device_selection"]["plan"], row["stored"], row["phases_s"]
        estimate = stored["predicted_s"]
        item.update(startup_s=phases["before_training"] - row["selection_s"], validation_s=phases["validation"],
                    finish_s=fsum(phases[k] for k in ("before_validation", "before_publication", "publication_and_exit")),
                    elapsed_s=stored["elapsed_s"], prediction_s=estimate,
                    prediction_error_s=None if estimate is None else stored["elapsed_s"] - estimate)
        if name == "profiles":
            if "previews" in row:
                item.update(preview_s=row["previews"][0]["wall_s"],
                            evidence_count=row["previews"][0]["report"]["estimate"]["profile_count"])
            else:
                item["preview_s"] = 0.
            item["vote"] = plan["profile_reuse"]
        elif name == "fresh":
            item.update(scoring=_margin(row["device_selection"]))
        runs[name] = item
    best = min(("pinned", "paired"), key=lambda k: runs[k]["wall_s"])
    for name in ("zero", "fresh", "profiles"):
        runs[name]["gap_percent"] = 100 * (runs[name]["wall_s"] / runs[best]["wall_s"] - 1)
    return dict(seed=case["seed"], steps=case["steps"], best_manual=best,
                manual_joint_saving_s=runs["pinned"]["wall_s"] - runs["paired"]["wall_s"],
                validation_difference=verified["validation_difference"], runs=runs)


def _accounting(cases, comparisons, prior):
    from benchmarks.run_direct_reuse import ORDER
    from forest_p.payback import Run, compare_runs

    def compare(ref, *, extra=0., previews=False):
        args = _payback_inputs(cases, "profiles", ref, prior_cost=extra)
        if previews:
            # Optional CLI previews are paid when each launch is requested.
            # Only pre-collection belongs in the first job's setup charge.
            for record, group in zip(args["candidate"], comparisons, strict=True):
                record["wall_seconds"] += group["runs"]["profiles"]["preview_s"]
        for key in ("baseline", "candidate"):
            args[key] = [Run(**entry) for entry in args[key]]
        return compare_runs(**args)

    totals = {arm: fsum(c["runs"][arm]["wall_s"] for c in cases) for arm in ORDER}
    prior_cost = fsum(r["wall_s"] for r in prior)
    preview_cost = fsum(c["runs"]["profiles"]["preview_s"] for c in comparisons)
    gaps = {}
    for name in ("zero", "fresh", "profiles"):
        values = [c["runs"][name]["gap_percent"] for c in comparisons]
        gaps[name] = dict(median=median(values), worst=max(values))
    costs = {name: {field: fsum(c["runs"][name][field] for c in comparisons)
                    for field in ("startup_s", "selection_s", "training_s", "validation_s", "finish_s")}
             for name in ORDER}
    for name in ORDER:
        _require(abs(fsum(costs[name].values()) - totals[name]) <= 1.e-7, "Phase costs do not sum to wall time")
    return dict(total_s=totals, phases_s=costs, manual_gap_percent=gaps, prior_wall_s=prior_cost,
                preview_s=preview_cost, against_fresh=compare("fresh"), against_zero=compare("zero"),
                including_prior_vs_zero=compare("zero", extra=prior_cost),
                including_preview_vs_zero=compare("zero", previews=True),
                including_both_vs_zero=compare("zero", extra=prior_cost, previews=True))


def _replay(data, design, *, preview=True):
    from benchmarks.run_direct_reuse import BUDGET, SPEC, TOLERANCE
    from benchmarks.run_cpu_switch import _profiles
    from forest_p._device_selection import AutoDevices, _score

    accelerator = data["accelerator"]
    _require(accelerator in ("mps", "cuda:0"), "Unknown accelerator")
    _require(type(data["trainer_version"]) is str and data["trainer_version"].strip(), "Missing trainer version")
    _same({k: v for k, v in data.items() if k not in ("preparation", "trainer_version", "cases")},
          dict(protocol=design.PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
               tolerance=TOLERANCE, budget_seconds=BUDGET, complete=True), "study protocol")
    prep = data["preparation"]
    _number(prep["wall_s"], "preparation", positive=True)
    _number(prep["receipt"]["seconds"], "compilation", positive=True)
    _require(prep["wall_s"] >= prep["receipt"]["seconds"] and
             all(type(prep["receipt"][k]) is int and prep["receipt"][k] > 0 for k in ("bytes", "files")),
             "Invalid preparation receipt")
    cases = data["cases"]
    _require(type(cases) is list and len(cases) == len(design.CASES), "Incomplete experiment")
    prior, keys, comparisons = [], set(), []
    routes = _Frozen(accelerator, prior, design.STEPS, preview=preview)
    for i, (case, (seed, steps, order)) in enumerate(zip(cases, design.CASES, strict=True)):
        _case(case, seed, steps, order)
        if i < 2:
            _require("previews" not in case["runs"][order[0]], "Unexpected collection preview")
            _observations(case, accelerator, prior, keys, spec=SPEC)
        else:
            verified = _observations(case, accelerator, prior, keys, sequence=routes)
            comparisons.append(_comparison(case, verified))

    _require(len(keys) == len(routes.manual_keys) == 1 and keys.isdisjoint(routes.manual_keys),
             "The automatic and manual shortlists must have distinct stable histories")
    _require(len({r["history_sha256"] for r in prior}) == len({r["stored"]["calibration_sha256"] for r in prior}) == 2,
             "Repeated calibration evidence")
    _require(len({c["source_sha256"] for c in cases}) == 1, "Changed trainer source")
    for field in ("valid", "corpus", "train", "initial_weights"):
        count = 1 if field in ("valid", "corpus") else len(cases)
        _require(len({c["fixture"][field] for c in cases}) == count, f"Invalid fixture diversity for {field}")
    rows = [r for case in cases for r in case["runs"].values()]
    _require(len({r["report_sha256"] for r in rows}) == len(rows), "Duplicated report")
    for row in rows:
        # All arms run with deferred publication. Formal feedback starts
        # after selection, before worker entry, and ends before publication.
        phases = row["startup_s"]
        lower = fsum(phases[k] for k in ("initialization", "training", "before_validation", "validation"))
        upper = lower + phases["dispatch"] + phases["before_publication"]
        _require(lower - 1.e-7 <= row["stored"]["elapsed_s"] <= upper + 1.e-7,
                 "Formal feedback time outside the dispatch and publication boundaries")
    policy = AutoDevices(lambda: None, design.STEPS, "tiny", root_node=0, accelerator_primary=True, repeats=5,
                         inline_single=True)
    forecast = []
    for case, row in zip(cases[:2], prior, strict=True):
        score = _score(policy, _profiles(row["device_selection"]))
        forecast.append(dict(seed=case["seed"], selected=score["selected_ranks"], **_margin(score)))
    return dict(complete=True, trainer_version=data["trainer_version"], protocol=design.PROTOCOL,
                training_runs=len(rows), comparison_groups=len(comparisons), previews=len(comparisons) if preview else 0,
                reused=sum(c["runs"]["profiles"]["source"] == "profiles" for c in comparisons),
                preparation_s=prep["wall_s"], forecast=forecast, comparisons=comparisons,
                accounting=_accounting(cases[2:], comparisons, prior))


def replay(data, *, short=False):
    try:
        _digest(data)
        with _offline_package(_PACKAGE):
            if short:
                from benchmarks import run_direct_short as design
            else:
                from benchmarks import run_direct_reuse as design
            result = _replay(data, design)
        _digest(result)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed direct-reuse study ({exc})") from exc


def _summary(result):
    lines = [f"{result['training_runs']} runs verified, {result['reused']} of {result['comparison_groups']} "
             "reuse requests accepted", "Wall seconds including selection, excluding separate previews and prior collection",
             " seed  steps    pinned    paired      zero     fresh     reuse   loss range   reuse decision"]
    for c in result["comparisons"]:
        row = c["runs"]
        times = "".join(f"{row[k]['wall_s']:10.3f}" for k in ("pinned", "paired", "zero", "fresh", "profiles"))
        lines.append(f"{c['seed']:5d} {c['steps']:6d}{times} {c['validation_difference']:12.3g}   "
                     f"{row['profiles']['vote']['reason']}")
    info = result["accounting"]
    lines.append(f"Separate previews {info['preview_s']:.3f} s, prior collection {info['prior_wall_s']:.3f} s")
    for label, key in (("fresh", "against_fresh"), ("zero", "against_zero"),
                       ("zero after charging collection", "including_prior_vs_zero"),
                       ("zero after charging previews", "including_preview_vs_zero")):
        lines.append(f"Reuse policy savings vs {label}: {info[key]['total_saving_seconds']:+.3f} s")
    return "\n".join(lines)


def main(argv=None, *, short=False):
    parser = argparse.ArgumentParser(description=__doc__)
    name = "direct-short-m5.json" if short else "direct-reuse-m5.json"
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name(name))
    parser.add_argument("--summary", action="store_true", help="Print verified times and the actual reuse decision")
    args = parser.parse_args(argv)
    try:
        data = replay(_load(args.input), short=short)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(_summary(data) if args.summary else json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
