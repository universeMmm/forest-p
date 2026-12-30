"""Compare an existing process's preview_devices call with a fresh Transformer CLI.

python -B benchmarks/validate_preview_overhead.py --repeats 5

Each pair previews the same 384-step copy job with four planned runs and
no timing evidence. No model, training worker or calibration is needed.
API preparation includes imports and policy construction, but excludes the
parent interpreter startup. CLI wall time includes process startup through
exit. The OS and Python bytecode caches are left alone between calls.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.validate_preview import _require, _state


STEPS, EXPECTED_RUNS = 384, 4


def _prepare(work):
    from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate
    from forest_p.cluster import AutoDevices, preview_devices
    from forest_p.training import Checkpoints, TrainingJob

    history, cache, output = (str(work / name) for name in ("history", "cache", "checkpoints"))
    job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate, steps=STEPS,
                      batch_size=BATCH_SIZE, microbatch_size=2, seed=120, dynamic=False,
                      checkpoints=Checkpoints(output, "transformer-copy-v1", interval=2))
    policy = AutoDevices(job.probe, steps=STEPS, workload="copy-v1-fp32-sgd-b7-m2-dynamic-False",
                         cache_dir=cache, history_dir=history, expected_runs=EXPECTED_RUNS,
                         probe_payback="eligible")
    # The runtime fingerprint includes bytecode settings. Keep -B in sync.
    command = [sys.executable, *(["-B"] if sys.flags.dont_write_bytecode else []),
               str(ROOT / "examples/train_transformer.py"), "--cluster", "--preview-devices",
               "--steps", str(STEPS), "--expected-runs", str(EXPECTED_RUNS), "--probe-payback", "eligible",
               "--history-dir", history, "--cache-dir", cache, "--checkpoint-dir", output]
    return lambda: preview_devices(policy), command


def _validate(report, wall):
    _require(isinstance(report, dict) and report.get("preview") is True and report.get("cache_written") is False,
             "Expected a read-only preview")
    plan, estimate = report["plan"], report["estimate"]
    _require(report["source"] in ("pending", "only_device", "budget") and
             plan["completed_candidates"] == 0 and not plan.get("probe_timing") and
             report["candidates"] == [] and not report.keys() & {"history_write", "optimizer_steps", "loss"},
             "Unexpected calibration or training result")
    pending = report["source"] == "pending"
    _require(estimate["would_probe"] is pending and (report["selected_ranks"] is None) == pending and
             plan["probe_payback"] == "eligible" and estimate["profile_count"] == 0 and
             estimate["steps"] == STEPS and estimate["effective_runs"] == EXPECTED_RUNS,
             "Unexpected policy, evidence or selection")
    elapsed = report["preview_seconds"]
    _require(type(elapsed) in (int, float) and 0 <= elapsed <= wall < math.inf and wall > 0,
             "Invalid preview timing")
    # This policy has no timed budget checks or load samples. Only the
    # decision clock may differ, including across interpreter boundaries.
    payload = {k: v for k, v in report.items() if k != "preview_seconds"}
    return json.dumps(payload, allow_nan=False, sort_keys=True)


def measure(work, repeats=5):
    _require(type(repeats) is int and repeats >= 2, "At least two pairs are needed for a warm call")
    for name in ("history", "cache", "checkpoints"):
        (work / name).mkdir()
    original = _state(work)
    start = perf_counter()
    api, command = _prepare(work)
    setup = perf_counter() - start
    samples, reference = [], None
    for index in range(repeats):
        # Alternate order after measuring the first API call.
        for mode in (("cli", "api") if index % 2 else ("api", "cli")):
            start = perf_counter()
            raw = api() if mode == "api" else subprocess.check_output(command)
            wall = perf_counter() - start
            _require(_state(work) == original, f"{mode} changed the preview workspace")
            report = raw if mode == "api" else json.loads(raw)
            plan = _validate(report, wall)
            if reference is None:
                reference = plan
            _require(reference == plan, f"{mode} preview {index + 1} changed the plan or runtime signature")
            samples.append(dict(mode=mode, ordinal=index + 1, wall_s=wall, decision_s=report["preview_seconds"]))
    calls = [r["wall_s"] for r in samples if r["mode"] == "api"]
    launches = [r["wall_s"] for r in samples if r["mode"] == "cli"]
    return dict(passed=True, protocol="transformer-preview-overhead-v1", repeats=repeats,
                unchanged_preview_inventories=len(samples), report=json.loads(reference), samples=samples,
                api_setup_s=setup, api_first_s=calls[0], api_warm_median_s=median(calls[1:]),
                cli_first_s=launches[0], cli_median_s=median(launches), cli_later_median_s=median(launches[1:]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="Pairs of API and fresh CLI previews (minimum 2).")
    args = parser.parse_args(argv)
    try:
        with TemporaryDirectory(prefix="forest-preview-overhead-") as folder:
            result = measure(Path(folder), args.repeats)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
