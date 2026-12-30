"""Verify a repeat on the actual dev32 environment, including its historical preview discrepancy."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_calibration_agreement import _history, _trials
from benchmarks.check_probe_windows import _same
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


TRAINER = "1997cc7435cacadcdbe802b7a35e39b7a2cfa27ee3bfbadb235f66b4351bc986"


def _decision(row, name, key, previous):
    from forest_p import _selection_history as history
    from forest_p._device_selection import AutoDevices, _probe_plan, _reuse_profiles
    from forest_p._selection_preview import summarize

    reuse = name == "profiles"
    policy = AutoDevices(lambda: None, 640, "tiny", repeats=5, root_node=0, accelerator_primary=True,
                         inline_single=True, cache_dir="C", history_dir="H", guard_probe_budget=True,
                         reuse_calibrations=reuse, probe_budget_seconds=0.)
    groups = ((0,), (0, 1))
    ids = {history._ranks(g): list(g) for g in groups}
    controls = _history(previous if reuse else [], ids, steps=640)
    plan = _probe_plan(policy, len(groups))
    if reuse:
        decision = _reuse_profiles(policy, None, groups, key, controls, plan, trials=_trials(previous, ids))
        _require(decision is not None and decision["selected_ranks"] == [0, 1], "Missing original joint vote")
    else:
        decision = dict(selected_ranks=[0], baseline_rank=None, candidates=[], reason=plan["skip_reason"],
                        steps=640, probe_steps=plan["probe_steps"])
    plan.update(completed_candidates=0, candidate_count=2, pruned_candidates=1, overrun_seconds=0.)
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate(("mps", "cpu"))]
    selection = row["decision"]["calibration_seconds"]
    _number(selection, "selection", positive=True)
    decision.update(roster=roster, source="profiles" if reuse else "budget", history=controls, history_key=key,
                    action="reuse" if reuse else "direct", cache_written=False, plan=plan, calibration_seconds=selection)
    _same(row["decision"], decision, "dev32 selection")
    _same(row["devices"], [roster[i]["device"] for i in decision["selected_ranks"]], "chosen workers")
    if reuse:
        # dev32 fetched the profiles in the voting function only. The
        # estimate incorrectly reported no samples. Preserve this observable
        # discrepancy in the historical record, never in the current gate.
        expected = summarize(policy, decision, groups, (0,), perf_counter(), scores=[])
        preview = row["preview"]
        _number(preview["wall_s"], "preview wall", positive=True)
        seconds = preview["report"]["preview_seconds"]
        _number(seconds, "preview", positive=True)
        _require(seconds <= preview["wall_s"], "Invalid preview duration")
        expected["preview_seconds"] = seconds
        _same(preview["report"], expected, "dev32 preview")
        _require(expected["estimate"]["profile_count"] == 0 and plan["profile_reuse"]["runs"] == 2,
                 "Incorrect historical evidence counts")
    else:
        _require(row["preview"] is None, "Unexpected zero-budget preview")
    return selection


def _replay(data, original):
    from benchmarks.run_cpu_switch import _profiles

    _same([data["complete"], data["protocol"], data["trainer_version"], data["accelerator"], data["tolerance"],
           data["trainer_sha256"]], [True, "paired-prior-v1", "0.5.0.dev32", "mps", .0002, TRAINER], "original runtime")
    original_cases = original["cases"]
    prior = [next(iter(case["runs"].values())) for case in original_cases[:2]]
    previous = [(r["stored"], dict(seconds=r["selection_s"], candidates=_profiles(r["device_selection"]))) for r in prior]
    key = prior[-1]["device_selection"]["history_key"]
    _same([data["history_key"], data["history_sha256"]], [key, prior[-1]["history_sha256"]], "original history")
    cases = data["comparisons"]
    _require(type(cases) is list and len(cases) == 2, "Incomplete dev32 comparisons")
    reports, pairs = set(), []
    for c, ref, order in zip(cases, original_cases[2:4], (["profiles", "zero"], ["zero", "profiles"]), strict=True):
        _same([c["seed"], c["steps"], c["fixture"], c["order"], list(c["runs"])],
              [ref["seed"], 640, ref["fixture"], order, order], "paired job")
        for name, row in c["runs"].items():
            _hash(row["report_sha256"], "training receipt")
            reports.add(row["report_sha256"])
            for field in ("wall_s", "training_s", "loss"):
                _number(row[field], field, positive=True)
            selection = _decision(row, name, key, previous)
            _require(selection + row["training_s"] <= row["wall_s"], "Invalid launch duration")
            delta = abs(row["loss"] - ref["runs"]["zero"]["loss"])
            _require(row["versus_original_loss"] == delta <= data["tolerance"], "Loss changed from original")
        joint, zero = c["runs"]["profiles"], c["runs"]["zero"]
        delta = abs(joint["loss"] - zero["loss"])
        _require(c["validation_difference"] == delta <= data["tolerance"], "Unmatched validation")
        saving = zero["wall_s"] - joint["wall_s"]
        _same(c["saving_s"], saving, "paired savings")
        pairs.append(dict(seed=c["seed"], steps=c["steps"], validation_difference=delta, saving_s=saving,
                          zero_s=zero["wall_s"], profiles_s=joint["wall_s"], preview_s=joint["preview"]["wall_s"]))
    _require(len(reports) == 4, "Reused a training receipt")
    saving = math.fsum(r["saving_s"] for r in pairs)
    net = saving - math.fsum(r["preview_s"] for r in pairs)
    _same([data["saving_s"], data["with_previews_saving_s"]], [saving, net], "end-to-end savings")
    return dict(complete=True, trainer_version=data["trainer_version"], training_runs=len(reports),
                comparison_groups=len(pairs), reused=len(pairs), comparisons=pairs, saving_s=saving,
                with_previews_saving_s=net, observed_profile_count=0, actual_vote_count=2)


def replay(data):
    from benchmarks import check_robust_probe

    try:
        _digest(data)
        path = Path(__file__).with_name("robust-probe-m5.json")
        _require(sha256(path.read_bytes()).hexdigest() == data["archive_sha256"], "Changed historical archive")
        original = _load(path)
        _require(check_robust_probe.replay(original)["trainer_version"] == "0.5.0.dev32", "Changed trainer version")
        with _offline_package(_PACKAGE):
            return _replay(data, original)
    except (KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
        raise ValueError(f"Malformed paired history run ({exc})") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("prior-reuse-m5.json"))
    args = parser.parse_args()
    try:
        result = replay(_load(args.input))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
