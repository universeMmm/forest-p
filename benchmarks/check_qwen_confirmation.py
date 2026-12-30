"""Inspect the complete concurrent assignment in each archived Qwen reuse plan.

This is an offline interval check. Fixed controls never enter the decision.
Their executor times cannot predict the outcome of another training run.
"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_reuse import replay as verify_reuse
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.summarize_qwen_trials import _load


def _group(group, plan):
    from forest_p._experiment_history import _changed
    from forest_p.experiments import batch_confirmation

    reuse = group["runs"]["reuse"]
    batch, = (r for r in reuse["coverage"] if r.get("whole_batch"))
    advice = batch_confirmation(plan, batch["assignments"])

    # Compare only after obtaining the advice. A control has a separate
    # history, even if it happened to run before the automatic request.
    fixed = group["runs"]["parallel"]
    compatible = None
    if advice is not None:
        compatible = not _changed(fixed["execution_s"], advice["sample_seconds"])
    earlier = group["order"].index("parallel") < group["order"].index("reuse")
    control = dict(label=fixed["label"], before_reuse=earlier,
                   execution_seconds=fixed["execution_s"], wall_seconds=fixed["seconds"],
                   history_status=fixed["status"], load_before=fixed["before"], load_after=fixed["after"],
                   within_interval=compatible)
    return dict(seeds=group["seeds"], label=reuse["label"], selected=plan["selected"],
                planning_load=reuse["planning_load"], executed=reuse["placement"],
                coverage=batch, confirmation=advice, fixed_parallel=control)


def replay(data):
    """Verify the original protocol, quality gates and plans before reading any interval."""
    verified = verify_reuse(data)
    plans = {row["label"]: row["plan"] for row in data["records"] if row["arm"] == "reuse"}
    with _offline_package(_PACKAGE):
        groups = [_group(group, plans[group["runs"]["reuse"]["label"]]) for group in verified["groups"]]
    pending = [g for g in groups if g["confirmation"] is not None]
    return dict(scope="Offline interval check only. Fixed controls never enter the decision. "
                      "No additional training or prediction of rerun performance.",
                protocol=data["protocol"], training_runs=verified["training_runs"],
                comparisons=verified["comparisons"], resume=verified.get("resume"),
                requests=len(groups), pending=len(pending),
                could_beat_selected=sum(g["confirmation"]["can_beat_selected"] is True for g in pending),
                fixed_within_interval=sum(g["fixed_parallel"]["within_interval"] for g in pending),
                groups=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-reuse-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
