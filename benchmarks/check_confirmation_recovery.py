"""Rebuild two recorded confirmation sequences including the early stop.

This archive reports execution times, not SQL identities or plan ages. Apply
the current policy to each prefix assuming a single unexpired window. The
controlled stall is excluded from all performance comparisons.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_confirmation import _same, _tasks
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.compare_qwen_cluster import _number, _require
from benchmarks.probe_confirmation import EXPECTED
from benchmarks.qwen_cluster import _digest
from benchmarks.run_confirmation import configuration, STEPS, TOLERANCE
from benchmarks.summarize_qwen_trials import _load


def _sequence(states, reports, injected, metrics):
    from forest_p.experiments import ExperimentHistory, batch_confirmation
    from forest_p._experiment_history import _observed, _retirement
    from forest_p._experiment_coverage import outcomes

    key, rows = "0"*64, []

    class Offline(ExperimentHistory):
        def _key(self):
            return key

        def _recent(self, key, before, *, capture):
            return ("hit" if rows else "miss"), rows

    engine = Offline(".", "replay", "mps")
    _, pair, options, _ = configuration("mps", key)
    reasons = EXPECTED if injected else ("missing_overlap", "insufficient_samples", *("timing_changed",)*3, None)
    _require(len(states) == len(reasons) and len(reports) == len(states)-1, "Wrong number of observations")
    delay = 0.
    for index, (reason, state) in enumerate(zip(reasons, states, strict=True)):
        plan = engine.plan(options, reuse_batches=[pair])
        advice = batch_confirmation(plan, pair)
        row, = [r for r in plan["history"]["coverage"] if r.get("whole_batch")]
        _same(state, dict(selected=plan["selected"], coverage=row, advice=advice), "reconstructed state")
        _same(row["reason"], reason, "observed transition")
        if index == len(reports):
            break
        report = reports[index]
        automatic = injected and index == 2
        _require(("confirmation" in report) == (advice is not None), "Unexpected confirmation")
        _same(report.get("confirmation"), advice, "confirmation")
        _number(report["makespan_seconds"], "batch duration", positive=True)
        _tasks(dict(report=report, role="auto" if automatic else "scheduled", plan=plan), "mps", "parallel", metrics)
        for task in report["tasks"]:
            attempt, = task["attempts"]
            result = attempt["result"]
            expected = automatic and task["task"] == "short"
            _require(("injected_seconds" in result) == expected, "Delay outside designated callback")
            if expected:
                delay = result["injected_seconds"]
                _number(delay, "injected delay")
                _require(3. <= delay <= attempt["elapsed_seconds"], "Unobserved delay")
        batch = [list(STEPS)]
        _same(report["history"], dict(status="recorded", batches=1,
              outcomes=outcomes(report, batch, "recorded", None)), "recording outcome")
        entry = _observed(key, report, batch)
        _require(not _retirement(entry, None, [0])(rows), "Unexpected single-job retirement")
        rows[:0] = entry
    return dict(execution_seconds=[r["makespan_seconds"] for r in reports], transitions=list(reasons),
                confirmations=sum("confirmation" in r for r in reports), injected_seconds=delay)


def _replay(data):
    _digest(data)
    _same(data["protocol"], "copy-recovery-observations-v1", "protocol")
    stopped, extra, probe = (data[k] for k in ("interrupted", "continuation", "injected"))
    for trial, passed in ((stopped, False), (probe, True)):
        _same([trial[k] for k in ("protocol", "device", "passed")],
              ["copy-confirmation-delay-v1", "mps", passed], "trial identity")
    _require(stopped["error"] == "ValueError" and "error" not in probe
             and len(stopped["reports"]) == 2 and len(stopped["states"]) == 3,
             "Missing original stop or unsuccessful injection")
    _same(stopped["states"][-1], extra["states"][0], "continued state")
    natural, controlled = defaultdict(list), defaultdict(list)
    a = _sequence(stopped["states"] + extra["states"][1:], stopped["reports"] + extra["reports"], False, natural)
    b = _sequence(probe["states"], probe["reports"], True, controlled)
    def spread(values):
        return max(max(v)-min(v) for v in values)
    _same(stopped["max_difference"], spread([v[:2] for v in natural.values()]), "initial metric spread")
    _same(probe["max_difference"], spread(controlled.values()), "probe metric spread")
    worst = spread([natural[k]+controlled[k] for k in natural])
    _require(worst <= TOLERANCE, "Inconsistent Transformer metrics")
    return dict(natural=a, controlled=b, initial_stopped_after=2, training_runs=20, max_difference=worst)


def replay(data):
    try:
        with _offline_package(_PACKAGE):
            return _replay(data)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Invalid recovery archive ({type(exc).__name__})") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).with_name("confirmation-recovery-m5.json"))
    args = p.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
