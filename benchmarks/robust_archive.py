"""Replay probe admission on archived jobs, without starting workers or importing PyTorch."""
from collections import defaultdict
from hashlib import sha256
from importlib import import_module
import json
from math import fsum
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _require
from benchmarks.summarize_qwen_trials import _load


# Source, earlier calibration arms, fresh holdout, accelerator-primary, holdout count.
# Only baseline has the same candidate set as zero in probe-windows.
STUDIES = (
    ("launch-cost", ("collect",), "fresh", False, 2),
    ("probe-windows", ("baseline",), "baseline", False, 2),
    ("probe-payback", ("collect", "confirm"), "cold", True, 4),
    ("history-shift", ("collect", "confirm", "third"), "cold", True, 6),
    ("preview", ("collect", "confirm"), "cold", True, 2),
)
POLICIES = ("optimistic", "eligible", "robust")


def _verified(name, sources):
    path = Path(__file__).with_name(name + "-m5.json")
    data = _load(path)
    audit = import_module("benchmarks.check_" + name.replace("-", "_"))
    result = audit.replay(data)
    _require(result["complete"] is True and data["accelerator"] == "mps", "Incomplete source comparison")
    sources[path.name] = sha256(path.read_bytes()).hexdigest()
    return data, result


def _plans(prior, steps, primary, runs):
    """Inputs are completed short calibrations only, even for early-stopping jobs."""
    from benchmarks.check_calibration_agreement import _history
    from benchmarks.run_cpu_switch import _profiles
    from forest_p import _selection_history as history
    from forest_p._device_selection import AutoDevices, _apply_cost_history, _guard_start, _probe_plan

    candidates = ((0,), (0, 1)) if primary else ((0,), (1,), (0, 1))
    groups = {history._ranks(c): list(c) for c in candidates}
    pairs, rows = [], []
    for seed, row in prior:
        stored = row["stored"]
        _require(row["source"] == "measured" and stored["steps"] <= 64 < steps, "Invalid prior")
        trial = dict(seconds=row["selection_s"], candidates=_profiles(row["device_selection"]))
        pairs.append((stored, trial))
        rows.append((history._ranks(stored["ranks"]), "measured", stored["elapsed_s"], stored["predicted_s"],
                     None, stored["steps"], json.dumps(trial)))
    samples = history._calibration_samples(rows, groups, 5, None, None)
    _require(len(samples) == len(prior) >= 2 and not _history(pairs, groups, steps=steps)["invalidate"],
             "Incompatible, missing or invalidated calibrations")
    plans = {}
    for mode in POLICIES:
        policy = AutoDevices(lambda: None, steps, "tiny", repeats=5, root_node=0, inline_single=True,
                             accelerator_primary=primary, cache_dir="C", history_dir="H", expected_runs=runs,
                             guard_probe_budget=True, probe_budget_seconds=60., probe_payback=mode)
        plan = _probe_plan(policy, len(candidates))
        _apply_cost_history(policy, None, None, candidates, (0,), plan, snapshot=samples, payback_samples=samples)
        _guard_start(plan, [(n, record["seconds"]) for n, record in samples])
        cost, saving = plan["probe_cost_seconds"], plan["saving_per_run_seconds"]
        net = saving * plan["effective_runs"] - cost if cost is not None and saving is not None else None
        plans[mode] = dict(probe=plan["skip_reason"] is None, reason=plan["skip_reason"], cost_s=cost,
                           saving_per_run_s=saving, net_s=net)
    # A short job can hit the update-count limit before pricing starts.
    # A missing estimate is different from measuring no savings.
    if "cost_prior" in plan:
        joint, = (item for item in plan["cost_prior"]["robust_savings"] if item["ranks"] == [0, 1])
    else:
        _require(plan["skip_reason"] is not None, "Missing historical cost estimate")
        joint = dict(wins=None, reason=plan["skip_reason"])
    return dict(prior_seeds=[seed for seed, _ in prior], steps=steps, expected_runs=runs,
                joint_wins=joint["wins"], joint_evidence=joint["reason"], plans=plans)


def _cases(data, spec):
    name, collect, fresh, primary, count = spec
    priors = defaultdict(list)
    entries = []
    for index, case in enumerate(data["cases"]):
        # Some collections reuse a seed with a different validation schedule.
        # Match only the exact workload key, never just a seed or step count.
        if case["steps"] <= 64:
            for arm in collect:
                row = case["runs"].get(arm)
                if row:
                    priors[row["device_selection"]["history_key"]].append((case["seed"], row))
            continue
        rows = case["runs"]
        zero, cold = rows["zero"], rows[fresh]
        key = zero["device_selection"]["history_key"]
        _require(cold["device_selection"]["history_key"] == key, "Mismatched probe reference")
        estimates = _plans(priors[key], case["steps"], primary, 1)
        _require(zero["source"] == "budget" and zero["devices"] == ["mps"] and cold["source"] == "measured",
                 "Missing direct or measured comparison")
        _require(all(not r.get("quality") or r["quality"]["reached"] for r in (zero, cold, rows["joint"], rows["single"])),
                 "Missed target")
        gain = zero["wall_s"] - cold["wall_s"]
        opportunity = (gain > 0 and cold["devices"] != zero["devices"])
        _require(opportunity or gain < 0, "Tie or faster run on unchanged devices is inconclusive")
        entries.append(dict(source=name, case=index, seed=case["seed"], phase=case.get("group"),
                            cold_arm=fresh, cold_devices=cold["devices"], cold_steps=cold.get("steps", case["steps"]),
                            cold_s=cold["wall_s"], zero_s=zero["wall_s"], cold_saving_s=gain,
                            opportunity=opportunity, fixed_joint_saving_s=rows["single"]["wall_s"] - rows["joint"]["wall_s"],
                            **estimates))
    _require(len(entries) == count, "Missing held-out cases")
    return entries


def _summary(entries, mode):
    skipped = [e for e in entries if not e["plans"][mode]["probe"]]
    missed = [e for e in skipped if e["opportunity"]]
    avoided = [e for e in skipped if not e["opportunity"]]
    avoided_s = -fsum(e["cold_saving_s"] for e in avoided)
    missed_s = fsum(e["cold_saving_s"] for e in missed)
    gaps = [100 * (e["cold_s"] / e["zero_s"] - 1) if e["plans"][mode]["probe"] else 0. for e in entries]
    return dict(probes=len(entries) - len(skipped), skipped=len(skipped), avoided=len(avoided), missed=len(missed),
                avoided_s=avoided_s, missed_s=missed_s, estimated_saving_vs_always_probe_s=avoided_s - missed_s,
                estimated_saving_vs_zero_s=fsum(e["cold_saving_s"] for e in entries if e["plans"][mode]["probe"]),
                gap_vs_zero_percent=dict(median=median(gaps), worst=max(gaps)))


def replay():
    """Verify all sources and return hypothetical routes and observed paired costs."""
    sources, entries = {}, []
    with _offline_package(_PACKAGE):
        for spec in STUDIES:
            data, _ = _verified(spec[0], sources)
            entries.extend(_cases(data, spec))
        repeat, verified = _verified("repeat-training", sources)
        _require(repeat["prior"] == data["cases"][:2], "Four-run series uses different calibration inputs")
        prior = [(c["seed"], next(iter(c["runs"].values()))) for c in repeat["prior"]]
        four = _plans(prior, repeat["cases"][0]["steps"], True, len(repeat["cases"]))
        four["observed_saving_vs_zero_s"] = {
            k: v["total_saving_seconds"] for k, v in verified["accounting"]["against_zero"].items()}
    return dict(complete=True, protocol="robust-archive-v1", sources=sources, holdouts=len(entries),
                opportunities=sum(e["opportunity"] for e in entries),
                fixed_joint_faster=sum(e["fixed_joint_saving_s"] > 0 for e in entries),
                policies={mode: _summary(entries, mode) for mode in POLICIES}, cases=entries, four_runs=four,
                scope="Offline estimates only. A probe uses the observed cold time and a skip uses the zero-budget "
                      "time. Excludes history collection and changes in load, startup and future cache contents. "
                      "The four-run comparison prices first admission only and is excluded from the holdout totals.")


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
