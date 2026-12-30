"""Time matched jobs with 0, 1 and 2 prior calibrations and a held-out cache.

Each automatic run gets a private copy of the corresponding pre-run files.
Only summary.json is for sharing. No clock origins or local paths are needed
for offline replay. Complete an entire protocol on the same two devices.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from shutil import copytree
from typing import NamedTuple
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_calibration_agreement import _cache, _stored
from benchmarks.run_cpu_load import _digest as _file_hash
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_launch_cost import _startup
from benchmarks.run_load_agreement import _count
from benchmarks.run_probe_budget import TOLERANCE, _flags as _fixed, _phases
from benchmarks.run_probe_windows import _formal, _trial_traces
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_quality import check_trajectory, compare
from forest_p import _selection_history as history


PROTOCOL = "tiny-probe-payback-v1"
BUDGET = 60.
TARGET, EVERY = 2.15, 64
FIXED = ("torch", "single", "cpu", "joint")
# Alternate which policy is measured first. Reverse everything on the next seed.
ORDER = (*FIXED, "cold", "one", "one_median", "zero", "two_median", "two", "cache")
PRIOR = dict(collect=0, confirm=1, cold=0, zero=0, one=1, one_median=1, two=2, two_median=2, cache=2)
# Fixed-length probes transfer between seeds. Targeted probes deliberately
# include the seed and check schedule in their workload key.
CASES = (
    ("fixed", 54701, 64, ("collect",)),
    ("fixed", 54702, 64, ("confirm",)),
    ("fixed", 54711, 384, ORDER),
    ("fixed", 54712, 384, ORDER[::-1]),
    ("goal_a", 54721, 64, ("collect", "confirm")),
    ("goal_a", 54721, 512, ORDER[::-1]),
    ("goal_b", 54722, 64, ("collect", "confirm")),
    ("goal_b", 54722, 512, ORDER),
)


class ProbeDesign(NamedTuple):
    target: float
    every: int
    counts: dict
    collect: tuple


def design():
    return ProbeDesign(TARGET, EVERY, PRIOR, ("collect", "confirm"))


def _prepare(work, name, accelerator, prior, spec):
    if name in FIXED:
        label = "torch-" + accelerator if name == "torch" else name
        return _fixed(work, accelerator, label), None, None
    private = work / name
    private.mkdir()
    directory, cache = private / "history", private / "cache"
    n = spec.counts[name]
    snapshot = None
    if n:
        original, row = prior[n - 1]
        key = row["device_selection"]["history_key"]
        copytree(original / "history", directory)
        digest = _file_hash(directory / history._FILE)
        if digest != row["history_sha256"] or _stored(directory, n, key) != row["stored"]:
            raise ValueError("Changed calibration history")
        snapshot = dict(rows=n, history_sha256=digest, cache_sha256=None)
    else:
        directory.mkdir()
    if name == "cache":
        copytree(original / "cache", cache)
        copied = _cache(cache, key, _profiles(row["device_selection"]))
        if copied != row["cache"]:
            raise ValueError("Changed holdout cache")
        snapshot["cache_sha256"] = copied["cache_sha256"]
    else:
        cache.mkdir()
    flags = ["--mode", "cluster", "--device-policy", "auto", "--accelerator-primary",
             "--probe-repeats", 5, "--history-dir", directory, "--selection-cache", cache,
             "--trace-probe-steps", private / "trace", "--guard-probe-budget",
             "--probe-budget-seconds", 0. if name in ("cache", "zero") else BUDGET]
    if name in spec.collect:
        flags.append("--calibrate")
    if name.endswith(("_median", "_eligible")):
        flags += ["--probe-payback", name.rsplit("_", 1)[-1]]
    return flags, private, snapshot


def _feedback(row, raw, name, private, snapshot, prior, spec, *,
              sources=("measured", "cache", "budget")):
    decision = row["device_selection"]
    key = decision["history_key"]
    directory, cache = private / "history", private / "cache"
    source = row["source"]
    if source not in sources or (source == "cache") != (name == "cache"):
        raise ValueError("Unexpected probe decision")
    if prior and key != prior[0][1]["device_selection"]["history_key"]:
        raise ValueError("Incompatible workload, device or environment")
    measured = source == "measured"
    partial = raw["steps"] != decision["steps"]
    n = spec.counts[name]
    row.update(snapshot=snapshot, history_write=raw["history_write"], history_count=_count(directory),
               cache_count=len(list(cache.glob("*.json"))), trial_traces=_trial_traces(private, decision))
    if row["history_count"] != n + int(not partial) or row["cache_count"] != int(measured or source == "cache"):
        raise ValueError("Unexpected feedback count")
    if decision["cache_written"] is not measured:
        raise ValueError("Unexpected cache write")
    row["cache"] = _cache(cache, key, _profiles(decision)) if measured or source == "cache" else None
    if source == "cache" and row["cache"] != prior[-1][1]["cache"]:
        raise ValueError("Cache hit changed timing data")
    row["history_sha256"] = _file_hash(directory / history._FILE) if row["history_count"] else None
    if partial:
        row["stored"] = None
        if (raw["history_write"] != dict(status="skipped", reason="partial_training", full_calibration=False,
                                         completed_steps=raw["steps"])
                or n and row["history_sha256"] != snapshot["history_sha256"]):
            raise ValueError("Early stopping changed calibration history")
    else:
        stored = row["stored"] = _stored(directory, n + 1, key)
        trial = dict(seconds=row["selection_s"], candidates=_profiles(decision)) if measured else None
        if (raw["history_write"] != dict(status="recorded", reason="committed", full_calibration=measured)
                or stored["source"] != source or stored["steps"] != raw["steps"]
                or stored["ranks"] != decision["selected_ranks"]
                or stored["calibration_sha256"] != (_digest(trial) if trial else None)):
            raise ValueError("Unexpected stored training feedback")
    if name in spec.collect:
        if partial or not measured:
            raise ValueError("Incomplete calibration collection")
        prior.append((private, row))


def _case(folder, case, accelerator, prior, save, env, *, spec=None, observe=None, quality_inputs=None,
          extra_flags=(), capture=None, before=None, sequence=None, workload="tiny"):
    spec = spec or design()
    seed, steps = case["seed"], case["steps"]
    work = folder / f"{seed}-{steps}"
    work.mkdir()
    args = ["--workload", workload, "--batch", 64, "--steps", steps, "--seed", seed,
            "--cpu-threads", 4, "--fixture", work / "input.pt"]
    run([*args, "--make-fixture"], env=env)
    target = case["group"] != "fixed"
    if target:
        args += ["--target-loss", spec.target, "--validate-every", spec.every]
    reference = None
    for name in case["order"]:
        dest = work / (name + ".json")
        if sequence is not None and name not in FIXED:
            flags, private, snapshot = sequence.prepare(work, name)
        else:
            flags, private, snapshot = _prepare(work, name, accelerator, prior, spec)
        if quality_inputs is not None:
            for path in quality_inputs.get(name, ()):
                flags += ["--prior-quality", path]
        command = [*args, *flags, *extra_flags, "--trace-phases", "--trace-startup", "--output", dest]
        preview = before(command, env, private, name) if before is not None and private is not None else None
        side = {}
        with observe(side) if observe else nullcontext():
            start = time.perf_counter()
            run(command, env=env)
            wall = time.perf_counter() - start
        raw = _load(dest)
        curve = check_trajectory(raw, target=spec.target, every=spec.every, limit=steps) if target else None
        if reference is None:
            reference, initial = raw, curve
            case.update(fixture=raw["fixture_identity"], source_sha256=_digest(raw["source_sha256"]),
                        workload_config=raw["workload_config"],
                        optimizer={k: v for k, v in raw["optimizer"].items() if k != "steps"})
        delta = compare(reference, raw, (initial, curve)) if target else verify(reference, raw, TOLERANCE)
        label = "single" if name in ("cpu", "torch") else name
        row = _summary(raw, wall, label, "cpu" if name == "cpu" else accelerator, seed, raw["steps"], delta)
        if preview is not None:
            row["previews"] = preview
        if quality_inputs is not None:
            row.update(report_sha256=_file_hash(dest), quality_prior=raw.get("quality_prior"))
        if side:
            row["environment"] = side
        case["runs"][name] = row
        try:
            quality = raw.get("quality_target")
            loop = quality["training_with_validation_seconds"] if target else raw["training_seconds"]
            row.update(steps=raw["steps"], optimizer_steps=raw["optimizer"]["steps"], quality=quality,
                       forest_p_operators_enabled_in_training=raw["forest_p_operators_enabled_in_training"],
                       phases_s=_phases(raw["phase_clock"], start, wall, loop),
                       startup_s=_startup(start, wall, _load(Path(str(dest) + ".startup.json")),
                                          raw["phase_clock"], row["selection_s"]),
                       formal=_formal(raw, name),
                       rank_seconds=[w["trainer_step_seconds"] for w in raw["workers"]]
                       if raw["schedule"] != "native" else [])
            if private is not None:
                if sequence is None:
                    _feedback(row, raw, name, private, snapshot, prior, spec)
                else:
                    sequence.record(row, raw, name, private, snapshot)
            if capture is not None:
                capture(row, raw, dest)
            if delta > TOLERANCE:
                raise ValueError("Validation trajectory disagrees with control")
        finally:
            save()
        print(seed, steps, name, row["source"], row["devices"], f'wall={wall:.3f}',
              f'select={row["selection_s"]:.3f}', f'completed={row["steps"]}', f'loss={row["loss"]:.8f}', flush=True)


def _prepare_imports(folder):
    if sys.pycache_prefix is not None or "PYTHONPYCACHEPREFIX" in os.environ:
        raise ValueError("Start without a custom bytecode prefix")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    prefix = (folder / "imports").absolute()
    start = time.perf_counter()
    receipt = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "forest_p_prepare",
                                                   "--output", str(prefix)]))
    preparation = dict(receipt=receipt, wall_s=time.perf_counter() - start)
    files = list(prefix.rglob("*.pyc"))
    if len(files) != receipt["files"] or sum(f.stat().st_size for f in files) != receipt["bytes"]:
        raise ValueError("Prepared bytecode does not match its receipt")
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(prefix))
    return env, preparation


def measure(folder, accelerator):
    env, preparation = _prepare_imports(folder)
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, cases=[], complete=False)
    snapshots = {}

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for group, seed, steps, order in CASES:
        case = dict(group=group, seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        _case(folder, case, accelerator, snapshots.setdefault(group, []), save, env)
    data["complete"] = True
    save()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    measure(options.output, options.accelerator)
