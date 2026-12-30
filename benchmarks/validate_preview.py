"""Exercise device previews, variable-length calibration, early stopping and resume on one accelerator + CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _state(work):
    return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest() if p.is_file() else None)
            for p in [work, *work.rglob("*")]}


def check(data, work):
    previews = 0

    def invoke(args, *, preview=False):
        nonlocal previews
        before = _state(work) if preview else None
        command = [sys.executable, "-B", *map(str, args)]
        if preview:
            command.append("--preview-devices")
        result = json.loads(subprocess.check_output(command, cwd=ROOT))
        if preview:
            _require(before == _state(work), "Preview modified job files")
            _require(result["preview"] is True and result["cache_written"] is False, "Expected a preview")
            previews += 1
        return result

    def train(args, name):
        dest = work / (name + ".json")
        invoke([*args, "--output", dest])
        return json.loads(dest.read_bytes())

    decoder = ["benchmarks/hybrid_decoder_scaling.py", "--mode", "cluster", "--device-policy", "auto",
               "--accelerator-primary", "--cpu-threads", 2, "--batch", 32, "--validate-every", 4,
               "--seed", 55151, "--data", data, "--length-cycle", "64,128,32", "--probe-payback", "eligible"]
    base = [*decoder, "--target-loss", 0, "--history-dir", work / "history"]
    cache = ["--selection-cache", work / "timings"]
    collect = [*base, *cache, "--steps", 12, "--calibrate"]
    initial = invoke(collect, preview=True)
    _require(initial["groups"] == [[0], [0, 1]] and initial["roster"][1]["device"] == "cpu",
             "This check requires exactly one accelerator and one CPU worker")
    _require(initial["source"] == "pending" and initial["selected_ranks"] is None, "Unexpected initial decision")
    trained = train(collect, "trained")
    chosen = trained["device_selection"]
    _require(chosen["source"] == "measured" and trained["history_write"]["full_calibration"],
             "Missing complete calibration")
    long_job = [*base, "--steps", 512, "--expected-steps", 256, "--expected-runs", 3]
    forecast = invoke([*long_job, "--selection-cache", work / "new-cache"], preview=True)
    _require(forecast["history_key"] == chosen["history_key"], "Incompatible history across step limits")
    estimate = forecast["estimate"]
    _require(estimate["source"] == "history" and estimate["profile_count"] == 1 and
             estimate["steps"] == 256 and estimate["max_steps"] == 512 and estimate["effective_runs"] == 3
             and len(estimate["candidates"]) == 2, "Invalid pricing of the new step budget")
    cached = invoke([*long_job, *cache], preview=True)
    _require(cached["source"] == "cache" and cached["estimate"]["profile_source"] == "cache",
             "Preview missed a compatible cache")
    reprice = invoke(long_job, preview=True)
    _require(reprice["estimate"]["effective_runs"] == 1, "Cannot recover probe costs without a cache")
    early = [*decoder, "--target-loss", 5, "--steps", 64, "--expected-steps", 8, "--probe-budget-seconds", 0,
             "--history-dir", work / "early-history"]
    planned = invoke(early, preview=True)
    _require(planned["estimate"]["steps"] == 8 and planned["selected_ranks"] == [0], "Unexpected early route")
    stopped = train(early, "stopped")
    _require(stopped["steps"] == 4 and stopped["quality_target"]["reached"], "Missed early target")
    _require(stopped["history_write"]["reason"] == "partial_training" and
             stopped["device_selection"]["selected_ranks"] == planned["selected_ranks"],
             "Inconsistent early training feedback")
    example = ["examples/train_transformer.py", "--cluster", "--history-dir", work / "example",
               "--probe-payback", "eligible", "--cache-dir", work / "example-cache"]
    cold = invoke([*example, "--steps", 384, "--expected-runs", 3], preview=True)
    _require(cold["source"] == "pending" and cold["estimate"]["probe_cost_seconds"] is None,
             "Expected to have no timings before the first launch")
    job = [*example, "--checkpoint-dir", work / "copy", "--probe-budget-seconds", 0]
    first = invoke([*job, "--steps", 2])
    restart = [*job, "--steps", 5, "--resume"]
    resume = invoke(restart, preview=True)
    _require(resume["source"] == "checkpoint" and resume["checkpoint_cursor_hint"] == 2,
             "Preview missed a committed checkpoint")
    continued = invoke(restart)
    _require(continued["selection"] == "checkpoint" and continued["resumed_from_step"] == 2
             and continued["devices"] == first["devices"], "Preview disagrees with actual resume")
    return dict(passed=True, unchanged_preview_inventories=previews,
                cycle=dict(lengths=[64, 128, 32], training_steps=trained["steps"], devices=trained["devices"],
                           cache=cached["source"], forecast=estimate, no_cache_runs=reprice["estimate"]["effective_runs"]),
                early_stop=dict(limit=64, expected=8, actual=stopped["steps"], loss=stopped["validation"]["loss"],
                                reason=stopped["history_write"]["reason"]),
                transformer=dict(no_history=cold["source"], resume_source=resume["source"], devices=continued["devices"],
                                 resumed_from=continued["resumed_from_step"], to_step=5))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local Tiny Shakespeare text")
    args = parser.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="forest-preview-") as folder:
            result = check(args.data.resolve(strict=True), Path(folder))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
