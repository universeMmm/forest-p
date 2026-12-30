"""Exercise a real expired timing file and charge the second calibration on one accelerator and CPU.

Each of the eight Transformer trainings has its own process. Only the four
candidate jobs share timing files. A shorter TTL on the third candidate
makes the existing cache stale without modifying its timestamps.
"""
from dataclasses import asdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_p.payback import Run, compare_runs


SEEDS = (55301, 55302, 55303, 55304)
STEPS = 8
TTL = (3600., 3600., .001, 3600.)
EXPECTED = ("measured", "cache", "measured", "cache")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _child(index, cache):
    from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate, worker
    from forest_p.cluster import AutoDevices, launch
    from forest_p.training import TrainingJob

    job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate,
                      seed=SEEDS[index], steps=STEPS, batch_size=BATCH_SIZE, microbatch_size=2, dynamic=True)
    policy = AutoDevices(job.probe, STEPS, "repeat-ttl-copy-v1", accelerator_primary=True, inline_single=True,
                         cache_dir=cache, max_age_seconds=TTL[index] if cache else 3600.,
                         max_probe_fraction=None if cache else .25, probe_budget_seconds=60. if cache else 0.)
    with TemporaryDirectory(prefix="forest-copy-") as folder:
        path = Path(folder) / "metrics.json"
        membership = launch(worker, prefix="repeat-copy", args=(job, path), device_selection=policy)
        metrics = json.loads(path.read_bytes())
    decision = membership.selection
    _require([r["device"] for r in decision["roster"]][1:] == ["cpu"], "One accelerator and CPU required")
    return dict(devices=metrics["devices"], steps=metrics["steps"], loss=metrics["validation"],
                source=decision["source"], selected=decision["selected_ranks"], cache_written=decision["cache_written"],
                selection_s=decision["calibration_seconds"], completed=decision["plan"]["completed_candidates"])


def _read_cache(folder):
    paths = list(folder.glob("*.json"))
    if not paths:
        return None
    path, = paths
    raw = path.read_bytes()
    return dict(key=path.stem, sha256=sha256(raw).hexdigest(), stamp=json.loads(raw)["time"])


def _verify(index, result, previous, current, age):
    refresh = EXPECTED[index] == "measured"
    _require(result["source"] == EXPECTED[index] and result["cache_written"] is refresh
             and result["completed"] == (2 if refresh else 0), "Unexpected calibration or reuse")
    _require(current is not None, "Missing cache")
    if index == 0:
        _require(previous is None and age is None, "First candidate must start cold")
    else:
        _require(previous["key"] == current["key"] and age >= 0, "Changed workload key or clock")
        _require((age > TTL[index]) == refresh, "Cache age did not cross the requested TTL")
        _require((previous["sha256"] != current["sha256"]) == refresh, "Unexpected cache change")


def measure(folder):
    results = {"baseline": [], "candidate": []}
    details = []
    for i, seed in enumerate(SEEDS):
        for name in (("candidate", "baseline") if i % 2 else ("baseline", "candidate")):
            compare = name == "candidate"
            previous = _read_cache(folder)
            age = time.time() - previous["stamp"] if previous else None
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--job", str(i)]
            if compare:
                command.extend(["--cache", str(folder)])
            start = time.perf_counter()
            raw = subprocess.check_output(command)
            elapsed = time.perf_counter() - start
            result = json.loads(raw)
            current = _read_cache(folder)
            _require(result["steps"] == STEPS, "Incomplete run")
            if compare:
                _verify(i, result, previous, current, age)
            else:
                _require(result["source"] == "budget" and result["completed"] == 0
                         and result["selected"] == [0] and previous == current, "Changed baseline")
            results[name].append(Run(str(seed), elapsed, result["loss"], result["steps"],
                                     source=result["source"], selection_seconds=result["selection_s"]))
            details.append(dict(seed=seed, route=name, devices=result["devices"], cache_written=result["cache_written"],
                                age_s=age if compare else None, max_age_s=TTL[i] if compare else None))
    accounting = compare_runs(**results)
    return dict(passed=True, jobs=len(details), protocol="transformer-cache-ttl-v1", details=details,
                inputs={name: [asdict(row) for row in rows] for name, rows in results.items()}, accounting=accounting)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, choices=range(len(SEEDS)), help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.job is not None:
            result = _child(args.job, args.cache)
        else:
            with TemporaryDirectory(prefix="forest-payback-") as folder:
                result = measure(Path(folder))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
