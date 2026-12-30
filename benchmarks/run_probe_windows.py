"""Measure probe length, synchronization frequency and accelerator-led candidates separately.

Each holdout uses an independent copy of one short calibration. Only the
numeric summary is intended for sharing. The output directory is private.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_launch_cost import _startup
from benchmarks.run_probe_budget import TOLERANCE, _feedback, _flags as _fixed, _phases
from benchmarks.run_probe_history import _baseline, _cache_feedback, _prepare
from benchmarks.run_profile_reuse import _summary
from benchmarks.run_step_cycle import _allocations
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "tiny-probe-windows-v1"
BUDGET = 60.
# (accelerator leader required, number of actual warm updates, sync interval)
SETTINGS = dict(baseline=(False, 5, 1), primary=(True, 5, 1),
                extended=(True, 15, 1), window=(True, 15, 3))
FIXED = ("torch", "single", "cpu", "joint", "static")
SHORT = (*FIXED, "zero", *SETTINGS)
LONG = (*SHORT, "cache_baseline", "cache_primary", "cache_window")
CASES = ((54601, 64, SHORT), (54602, 64, SHORT[::-1]),
         (54611, 768, LONG), (54612, 768, LONG[::-1]))


def _options(work, name, steps, accelerator, frozen):
    if name in FIXED:
        label = {"torch": "torch-" + accelerator, "static": "joint"}.get(name, name)
        flags = _fixed(work, accelerator, label)
        return flags + (["--schedule", "fixed"] if name == "static" else []), None, None
    profile = name.removeprefix("cache_")
    if name.startswith("cache_"):
        # _prepare writes an exact history/cache copy into a fresh cache subdirectory.
        group = work / name
        group.mkdir()
        flags, snapshot = _prepare(group, "cache", steps, *frozen[profile])
        private = group / "cache"
    else:
        private = work / name
        private.mkdir()
        for path in ("history", "cache"):
            (private / path).mkdir()
        flags = ["--mode", "cluster", "--device-policy", "auto", "--selection-cache", private / "cache",
                 "--history-dir", private / "history", "--guard-probe-budget", "--probe-budget-seconds",
                 0. if name == "zero" else BUDGET]
        if steps == 64 and name != "zero":
            flags.append("--calibrate")
        snapshot = None
    primary, repeats, width = SETTINGS.get(profile, SETTINGS["baseline"])
    if primary:
        flags.append("--accelerator-primary")
    return [*flags, "--probe-repeats", repeats, "--probe-window-steps", width,
            "--trace-probe-steps", private / "trace"], private, snapshot


def _formal(raw, name):
    matrix = _allocations(raw["workers"], raw["sequence_lengths"])
    for i, (event, allocation) in enumerate(zip(raw["history"], matrix, strict=True), 1):
        if event["step"] != i or event["allocations"] != allocation:
            raise ValueError("Inconsistent formal allocations or steps")
    schedule = "native" if name in ("single", "cpu", "torch") else "fixed" if name == "static" else "dynamic"
    if raw["schedule"] != schedule:
        raise ValueError("Different formal schedule")
    return dict(schedule=schedule, cpu_samples=[sum(n for n, device in zip(row, raw["devices"], strict=True)
                                                   if device == "cpu") for row in matrix],
                trainer_seconds=[e["rank0_trainer_step_seconds"] for e in raw["history"]] if schedule != "native" else [],
                challenger_steps=[e["step"] for e in raw["history"] if e.get("route_challengers")])


def _trial_traces(private, decision):
    root = private / "trace"
    names = ["-".join(map(str, c["ranks"])) + ".json" for c in decision["plan"].get("probe_timing", ())]
    if not root.is_dir() or sorted(names) != sorted(f.name for f in root.iterdir()):
        raise ValueError("Incomplete candidate traces")
    return [_load(root / n) for n in names]


def measure(folder, accelerator):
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
        raise ValueError("Preparation does not match bytecode directory")
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(prefix))
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, budget_seconds=BUDGET, preparation=preparation, cases=[], complete=False)
    frozen = {}

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    save()
    for seed, steps, order in CASES:
        work = folder / str(seed)
        work.mkdir()
        prior = frozen.setdefault(seed if steps == 64 else seed - 10, {})
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"], env=env)
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for name in order:
            dest = work / (name + ".json")
            flags, private, snapshot = _options(work, name, steps, accelerator, prior)
            command = [*args, *flags, "--trace-phases", "--trace-startup", "--output", dest]
            start = time.perf_counter()
            run(command, env=env)
            wall = time.perf_counter() - start
            raw = _load(dest)
            if reference is None:
                reference = raw
                case.update(fixture=raw["fixture_identity"], source_sha256=_digest(raw["source_sha256"]),
                            workload_config=raw["workload_config"], optimizer=raw["optimizer"])
            delta = verify(reference, raw, TOLERANCE)
            label = {"torch": "single", "cpu": "single", "static": "joint"}.get(name, name)
            row = _summary(raw, wall, label, "cpu" if name == "cpu" else accelerator, seed, steps, delta)
            case["runs"][name] = row
            try:
                row["forest_p_operators_enabled_in_training"] = raw["forest_p_operators_enabled_in_training"]
                row["phases_s"] = _phases(raw["phase_clock"], start, wall, row["training_s"])
                row["startup_s"] = _startup(start, wall, _load(Path(str(dest) + ".startup.json")),
                                            raw["phase_clock"], row["selection_s"])
                row["formal"] = _formal(raw, name)
                if private is not None:
                    row["history_write"] = raw["history_write"]
                    row["trial_traces"] = _trial_traces(private, row["device_selection"])
                    if snapshot is not None:
                        row["snapshot"] = snapshot
                        _cache_feedback(row, private, prior[name.removeprefix("cache_")][1])
                    else:
                        _feedback(row, private)
                        if name in SETTINGS:
                            if row["source"] != "measured":
                                raise ValueError("Expected complete calibration")
                            if steps == 64:
                                row["baseline"] = _baseline(private, row)
                                prior[name] = private, row, row["baseline"]
                if any(abs(r["loss"] - row["loss"]) > TOLERANCE for r in case["runs"].values()):
                    raise ValueError("Pairwise validation failed")
            finally:
                save()
            print(seed, steps, name, row["source"], row["devices"], f'wall={wall:.3f}',
                  f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
    data["complete"] = True
    save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
