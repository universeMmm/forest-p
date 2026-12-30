"""Price a single probe from earlier launches, then score it on paired M5 runs.

Uses only the standard library and local policy code. No worker, training,
history database or model is started by this replay.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import robust_archive
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _number, _require


# Choose one paid arm in advance, including when another paid arm was faster.
# dev32 also has two wide jobs where neither automatic arm bought a probe.
STUDIES = (*robust_archive.STUDIES,
           ("robust-probe", ("collect", "confirm"), "robust", True, 2),
           ("direct-reuse", ("collect", "confirm"), "fresh", True, 2),
           ("direct-short", ("collect", "confirm"), "fresh", True, 2),
           ("explained-selection", ("collect", "confirm"), "fresh", True, 4))
POLICIES = ("robust", "observed")


def _inputs(prior, steps, primary):
    """Recreate the snapshot in commit order. Never use the holdout's actual stopping step."""
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.run_cpu_switch import _profiles
    from forest_p import _selection_history as history

    candidates = ((0,), (0, 1)) if primary else ((0,), (1,), (0, 1))
    groups = {history._ranks(g): list(g) for g in candidates}
    pairs, records, rows = [], [], []
    for seed, arm, row in prior:
        stored = row["stored"]
        k = stored["steps"]
        _require(row["source"] == stored["source"] == "measured" and 1 < k <= 64 < steps
                 and "reference" not in (stored["first_batch"] or {}), "Invalid short job")
        trial = dict(seconds=row["selection_s"], candidates=_profiles(row["device_selection"]))
        pairs.append((stored, trial))
        # Old databases lack a loop column. These archives independently
        # recorded training_s on the job, excluding in-loop validation.
        training = row.get("training_s")
        record = dict(seed=seed, arm=arm, steps=k, ranks=stored["ranks"], wall_s=row["wall_s"],
                      selection_s=row["selection_s"], training_s=training,
                      calibration_sha256=stored["calibration_sha256"])
        if training is not None:
            _number(training, "training clock", positive=True)
            validation = (row.get("quality") or {}).get("validation_seconds", 0.)
            _require(training <= stored["elapsed_s"] and isclose(
                training + validation, row["startup_s"]["training"], abs_tol=1e-7), "Inconsistent short-job clock")
            chosen, = [p for p in trial["candidates"] if p["ranks"] == stored["ranks"]]
            cold, *warm = chosen["step_seconds"]
            residual = training - (cold + (k - 1) * median(warm))
            record.update(loop_error_s=residual, projected_loop_error_s=residual * (steps - 1) / (k - 1))
        records.append(record)
        rows.append((history._ranks(stored["ranks"]), "measured", stored["elapsed_s"], stored["predicted_s"],
                     None, k, json.dumps(trial), None, None, training))
    samples = history._calibration_samples(rows, groups, 5, None, None, observed=True)
    _require(len(samples) == len(records) >= 2 and not _history(pairs, groups, steps=steps)["invalidate"]
             and len({r["calibration_sha256"] for r in records}) == len(records),
             "Missing, duplicate or incompatible short calibrations")
    return candidates, samples, records


def _plans(prior, steps, primary):
    from forest_p._device_selection import AutoDevices, _apply_cost_history, _guard_start, _probe_plan

    groups, samples, records = _inputs(prior, steps, primary)
    plans = {}
    for mode in POLICIES:
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                             accelerator_primary=primary, cache_dir="C", history_dir="H",
                             guard_probe_budget=True, probe_budget_seconds=60., probe_payback=mode)
        plan = _probe_plan(policy, len(groups))
        _apply_cost_history(policy, None, None, groups, (0,), plan, snapshot=samples, payback_samples=samples)
        _guard_start(plan, [(n, t["seconds"]) for n, t in samples])
        cost, gain = plan["probe_cost_seconds"], plan["saving_per_run_seconds"]
        # The step-count gate can skip a job before either amount is priced.
        net = gain - cost if gain is not None and cost is not None else None
        credits = plan["cost_prior"][mode + "_savings"] if "cost_prior" in plan else []
        plans[mode] = dict(probe=plan["skip_reason"] is None, reason=plan["skip_reason"], cost_s=cost,
                           saving_per_run_s=gain, net_s=net, candidates=credits)
    return dict(steps=steps, prior=records, plans=plans)


def _cases(data, spec):
    name, collect, paid_arm, primary, expected = spec
    cohort = data["trainer_version"].split(".")[-1] if "trainer_version" in data else "early"
    fixed = ("pinned", "paired") if cohort in ("dev33", "dev34") else ("single", "joint")
    priors = defaultdict(list)
    cases, excluded = [], []
    for i, case in enumerate(data["cases"]):
        rows = case["runs"]
        if case["steps"] <= 64:
            for arm in case["order"]:
                if arm in collect:
                    row = rows[arm]
                    priors[row["device_selection"]["history_key"]].append((case["seed"], arm, row))
            continue
        zero, paid = rows["zero"], rows[paid_arm]
        key = zero["device_selection"]["history_key"]
        _require(paid["device_selection"]["history_key"] == key and zero["source"] == "budget"
                 and zero["devices"] == ["mps"], "Mismatched paid or zero reference")
        forecast = _plans(priors[key], case["steps"], primary)
        entry = dict(source=name, cohort=cohort, trainer_version=data.get("trainer_version"), case=i,
                     seed=case["seed"], phase=case.get("group"), history_key=key, paid_arm=paid_arm, **forecast)
        if name == "robust-probe" and paid["source"] == rows["optimistic"]["source"] == "budget":
            excluded.append(dict(**entry, reason="no_paid_probe"))
            continue
        _require(paid["source"] == "measured", "No measured probe")
        single, joint = (rows[k] for k in fixed)
        matched = (zero, paid, single, joint)
        losses = [r["loss"] for r in matched]
        loss_gap = max(losses) - min(losses)
        _require(single["devices"] == ["mps"] and joint["devices"] == ["mps", "cpu"]
                 and loss_gap <= data["tolerance"] and all(
                     not r.get("quality") or r["quality"]["reached"] for r in matched), "Unmatched fixed controls")
        best = min(single["wall_s"], joint["wall_s"])
        gain = zero["wall_s"] - paid["wall_s"]
        cases.append(dict(**entry, paid_steps=paid.get("steps", case["steps"]), paid_devices=paid["devices"],
                          paid_s=paid["wall_s"], zero_s=zero["wall_s"], paid_selection_s=paid["selection_s"],
                          zero_selection_s=zero["selection_s"],
                          paid_saving_s=gain, opportunity=gain > 0, loss_gap=loss_gap, fixed_single_s=single["wall_s"],
                          fixed_joint_s=joint["wall_s"], fastest_fixed_s=best))
    _require(len(cases) == expected and len(excluded) == (2 if name == "robust-probe" else 0),
             "Unexpected holdout count")
    return cases, excluded


def _collection(entries):
    # Repeated seeds and multiple held-out launches can all see one snapshot.
    unique = {}
    for entry in entries:
        for row in entry["prior"]:
            key = row["calibration_sha256"]
            _require(unique.setdefault(key, row) == row, "Conflicting short calibration")
    records = list(unique.values())
    support = Counter(tuple(r["ranks"]) for r in records if r["training_s"] is not None)
    return dict(records=len(records), loop_support=[dict(ranks=list(g), runs=n) for g, n in sorted(support.items())],
                wall_s=fsum(r["wall_s"] for r in records), selection_s=fsum(r["selection_s"] for r in records))


def _summary(entries, mode, cost):
    skipped = [r for r in entries if not r["plans"][mode]["probe"]]
    missed = [r for r in skipped if r["opportunity"]]
    avoided = [r for r in skipped if r["paid_saving_s"] < 0]
    times = [r["paid_s"] if r["plans"][mode]["probe"] else r["zero_s"] for r in entries]
    gaps = [100 * (t / r["fastest_fixed_s"] - 1) for t, r in zip(times, entries, strict=True)]
    vs_zero = fsum(r["paid_saving_s"] for r in entries if r["plans"][mode]["probe"])
    vs_paid = -fsum(r["paid_saving_s"] for r in skipped)
    return dict(probes=len(entries) - len(skipped), skipped=len(skipped), missed=len(missed), avoided=len(avoided),
                missed_s=fsum(r["paid_saving_s"] for r in missed), avoided_s=-fsum(r["paid_saving_s"] for r in avoided),
                estimated_total_s=fsum(times), estimated_saving_vs_zero_s=vs_zero,
                estimated_saving_vs_always_probe_s=vs_paid, including_collection_vs_zero_s=vs_zero - cost,
                including_collection_vs_always_probe_s=vs_paid - cost,
                gap_vs_fastest_fixed_percent=dict(median=median(gaps), worst=max(gaps)))


def _totals(cases):
    collection = _collection(cases)
    return dict(holdouts=len(cases), opportunities=sum(r["opportunity"] for r in cases),
                fixed_joint_faster=sum(r["fixed_joint_s"] < r["fixed_single_s"] for r in cases),
                collection=collection, policies={m: _summary(cases, m, collection["wall_s"]) for m in POLICIES})


def replay():
    sources, cases, exclusions = {}, [], []
    with _offline_package(_PACKAGE):
        for spec in STUDIES:
            data, _ = robust_archive._verified(spec[0], sources)
            held, skipped = _cases(data, spec)
            cases.extend(held)
            exclusions.extend(skipped)
    cohorts = {c: _totals([r for r in cases if r["cohort"] == c]) for c in dict.fromkeys(r["cohort"] for r in cases)}
    return dict(complete=True, protocol="observed-archive-v1", sources=sources, cases=cases, exclusions=exclusions,
                **_totals(cases), cohorts=cohorts, excluded_collection=_collection(exclusions), assumptions=[
                    "Offline estimates on earlier M5 builds. Archive training_s supplies the formal loop missing "
                    "from old history tables. No timestamps, expiry, new measurements or live load changes.",
                    "Only earlier, matching short launches inform each one-run decision. All observed short loops "
                    "are M5 only. Joint loop penalties with two-sided evidence remain untested here.",
                    "One paid launch versus zero per case. dev32 uses the paid robust arm with prior history. "
                    "Other studies use fresh probes. No repeated series, cache hits or extra preview time.",
                    "An admitted probe takes the archived paid wall time, a skip takes zero. Signed gaps use the "
                    "faster matched fixed M5 or M5+CPU. Cases share history and some share seeds.",
                    "Collection charges full short-job walls once if acquired solely for this policy. Selection is "
                    "already included. Unmatched source jobs and their collectors are shown separately."])


def summary(result):
    costs = result["collection"]
    lines = [f'{result["holdouts"]} matched M5 holdouts, probing saved time in {result["opportunities"]}, '
             f'{len(result["exclusions"])} more excluded without a paid reference.',
             f'Offline replay, M5-only loop evidence from {costs["records"]} short jobs costing '
             f'{costs["wall_s"]:.3f} s including {costs["selection_s"]:.3f} s selection.',
             "The dev32 paid reference uses the archived robust arm. All other paid references are fresh."]
    for mode, stats in result["policies"].items():
        gap = stats["gap_vs_fastest_fixed_percent"]
        lines.append(f'{mode}  {stats["probes"]} probes  {stats["skipped"]} skips  {stats["missed"]} missed  '
                     f'saving vs zero {stats["estimated_saving_vs_zero_s"]:+.3f} s  '
                     f'with collection {stats["including_collection_vs_zero_s"]:+.3f} s  '
                     f'median / worst gap vs fastest fixed {gap["median"]:.3f}% / {gap["worst"]:.3f}%')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Print a short text summary")
    options = parser.parse_args()
    report = replay()
    print(summary(report) if options.summary else json.dumps(report, indent=2, allow_nan=False))
