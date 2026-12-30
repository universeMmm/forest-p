"""Time one TinyDecoder workload with native, inline and spawned execution.

Run in the matching source tree after installing forest-p. Supply the checked
Tiny Shakespeare corpus via --data. Each timed job uses its own interpreter.
The independent --check command only needs Python and the saved JSON report.
"""
import argparse
from importlib.metadata import version
import json
from math import fsum, isclose
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import verify
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from benchmarks.train import CORPUS_SHA, checked_data


PROTOCOL = "tiny-decoder-single-launch-v1"
ARMS = ("cpu", "mps", "inline", "spawn")
SEEDS = (55761, 55762)
STEPS, BATCH, THREADS = 64, 16, 4
TOLERANCE = 2.e-4
CONFIG = dict(name="tiny", layers=4, width=256, heads=4, ffn=1024, length=128)
OPTIMIZER = dict(name="AdamW", lr=3.e-4, fused=False, foreach=False, steps=STEPS)
CLOCKS = ("script_start", "imports_end", "launch_start", "worker_start", "training_start", "training_end",
          "validation_start", "validation_end", "publication_start", "launcher_end")
PHASES = ("interpreter", "imports", "configuration", "dispatch", "initialization", "training",
          "before_validation", "validation", "before_publication", "publication", "exit")


def _phases(row):
    """Use elapsed times on one host, charging each import and selection once."""
    clocks = row["clock_s"]
    _require(set(clocks) == {*CLOCKS, "worker_script_start", "worker_imports_end"}, "Missing clock readings")
    for value in clocks.values():
        _number(value, "clock")
    marks = [0., *(clocks[name] for name in CLOCKS), row["wall_s"]]
    pieces = {name: b - a for name, a, b in zip(PHASES, marks[:-1], marks[1:], strict=True)}
    selection = row["selection_s"]
    _number(selection, "selection")
    first, last = clocks["worker_script_start"], clocks["worker_imports_end"]
    if row["same_process"]:
        _require((first, last) == (clocks["script_start"], clocks["imports_end"]), "Duplicate launcher imports")
        child_imports = 0.
    else:
        _require(clocks["launch_start"] + selection <= first < last <= clocks["worker_start"],
                 "Child imports outside the dispatch interval")
        child_imports = last - first
    pieces["dispatch"] -= selection + child_imports
    pieces.update(worker_imports=child_imports, selection=selection)
    for name, duration in pieces.items():
        _number(duration, name, positive=name in ("training", "imports", "validation"))
    _require(isclose(pieces["training"], row["training_s"], abs_tol=1.e-8)
             and isclose(fsum(pieces.values()), row["wall_s"], abs_tol=1.e-8), "Inconsistent elapsed time")
    return pieces


def _check_run(row, name, case):
    auto = name in ("inline", "spawn")
    device = "mps" if auto else name
    _require(row["devices"] == [device] and row["same_process"] is (name != "spawn")
             and row["mode"] == ("cluster" if auto else "native"), "Incorrect execution path")
    _require(row["source"] == ("budget" if auto else None) and (row["selection_s"] > 0) == auto
             and row["selected_ranks"] == ([0] if auto else None) and row["completed_candidates"] == 0
             and row["budget_s"] == (0 if auto else None), "Expected zero probes and no cache")
    _require(row["seed"] == case["seed"] and row["input_sha256"] == _digest(case["fixture"])
             and row["source_sha256"] == case["source_sha256"], "Different inputs or source")
    _hash(row["final_weights_sha256"], "weights")
    _require(row["final_weights_sha256"] != case["fixture"]["initial_weights"], "Weights did not change")
    _require(row["samples"] == BATCH * STEPS and row["tokens"] == BATCH * STEPS * CONFIG["length"]
             and row["optimizer"] == OPTIMIZER and row["cpu_threads"] == THREADS
             and row["microbatch"] == (8 if device == "cpu" else 16), "Different workload")
    _number(row["loss"], "validation loss", positive=True)
    _number(row["wall_s"], "wall time", positive=True)
    _number(row["training_s"], "training time", positive=True)
    _require(row["startup_s"] == _phases(row), "Inconsistent phase totals")


def _report(cases, trainer_version):
    _require(type(trainer_version) is str and trainer_version, "Missing installation version")
    for i, (case, seed) in enumerate(zip(cases, SEEDS, strict=True)):
        _require(case["seed"] == seed and case["order"] == list(ARMS if i == 0 else ARMS[::-1])
                 and set(case["runs"]) == set(ARMS), "Incomplete or misordered round")
        _number(case["fixture_s"], "fixture generation", positive=True)
        _hash(case["source_sha256"], "source")
        fixture = case["fixture"]
        _require(set(fixture) == {"train", "valid", "corpus", "initial_weights"}
                 and fixture["corpus"] == CORPUS_SHA, "Wrong fixture")
        for key, digest in fixture.items():
            _hash(digest, key)
        for name, row in case["runs"].items():
            _check_run(row, name, case)
        losses = [r["loss"] for r in case["runs"].values()]
        _require(case["validation_gap"] == max(losses) - min(losses) <= TOLERANCE, "Different validation quality")
    a, b = cases
    _require(a["source_sha256"] == b["source_sha256"] and a["fixture"]["valid"] == b["fixture"]["valid"]
             and all(a["fixture"][key] != b["fixture"][key] for key in ("train", "initial_weights")),
             "Expected two independent inputs, one validation set and one implementation")
    summary = {}
    for arm in ARMS:
        rows = [case["runs"][arm] for case in cases]
        times = [r["wall_s"] for r in rows]
        best = [min(c["runs"][k]["wall_s"] for k in ("cpu", "mps")) for c in cases]
        gaps = [100 * (t / baseline - 1) for t, baseline in zip(times, best, strict=True)]
        totals = {k: fsum(r["startup_s"][k] for r in rows) for k in rows[0]["startup_s"]}
        summary[arm] = dict(wall_s=times, total_s=fsum(times), phases_s=totals,
                            median_gap_pct=median(gaps), worst_gap_pct=max(gaps))
    return dict(protocol=PROTOCOL, trainer_version=trainer_version, passed=True, seeds=list(SEEDS), arms=list(ARMS),
                steps=STEPS, batch=BATCH, workload=CONFIG, precision="float32", tolerance=TOLERANCE,
                preparation_s=fsum(c["fixture_s"] for c in cases), cases=cases, summary=summary,
                validation_gap=max(c["validation_gap"] for c in cases))


def check(data):
    _require(_report(data["cases"], data["trainer_version"]) == data, "Incorrect comparison totals")
    return data


def _row(result, parent, start, wall):
    worker, = result["workers"]
    info = result["worker_process"]
    clocks = {**parent, **result["phase_clock"], "worker_script_start": info["script_start"],
              "worker_imports_end": info["imports_end"]}
    selection = result.get("device_selection", {})
    plan = selection.get("plan", {})
    if selection:
        _require([r["device"] for r in selection["roster"]] == ["mps", "cpu"]
                 and selection["cache_written"] is False and plan["skip_reason"] == "seconds_budget_exceeded",
                 "Expected MPS and CPU with zero probe budget")
    _require(result["model"] == "TinyDecoder" and result["workload_config"] == CONFIG
             and result["sequence_lengths"] == [CONFIG["length"]] * STEPS and result["steps"] == STEPS
             and result["precision"] == "float32" and result["forest_p_operators_enabled_in_training"] is True
             and result["validation"]["device"] == "cpu" and result["validation"]["tokens"] == 2048
             and result["validation"]["cpu_threads"] == THREADS and result["batch"] == BATCH
             and len(result["history"]) == STEPS and all(s["step"] == i and s["allocations"] == [BATCH]
                                                         for i, s in enumerate(result["history"], 1))
             and result["samples"] == worker["samples"] and result["tokens"] == worker["tokens"]
             and result["devices"] == [worker["device"]] and result["microbatches"] == [worker["microbatch_size"]]
             and result["cpu_threads_by_rank"] == [worker["cpu_threads"]], "Unexpected worker accounting")
    row = dict(mode=result["mode"], seed=result["seed"], devices=result["devices"], same_process=info["same_process"],
               source=selection.get("source"), selected_ranks=selection.get("selected_ranks"),
               completed_candidates=plan.get("completed_candidates", 0), budget_s=plan.get("budget_seconds"),
               selection_s=selection.get("calibration_seconds", 0.), loss=result["validation"]["loss"],
               wall_s=wall, training_s=result["training_seconds"], clock_s={k: v - start for k, v in clocks.items()},
               cpu_threads=worker["cpu_threads"], microbatch=worker["microbatch_size"], samples=result["samples"],
               tokens=result["tokens"], optimizer=result["optimizer"], source_sha256=_digest(result["source_sha256"]),
               input_sha256=_digest(result["fixture_identity"]), final_weights_sha256=result["final_weights_sha256"])
    row["startup_s"] = _phases(row)
    return row


def _launch(args):
    script = Path(__file__).with_name("hybrid_decoder_scaling.py")
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-B", str(script), *map(str, args)]
    start = perf_counter()
    subprocess.run(command, env=env, check=True, stdout=subprocess.DEVNULL)
    return start, perf_counter() - start


def _measure(work, data):
    checked_data(data.read_bytes())
    auto = ["--mode", "cluster", "--device-policy", "auto", "--probe-budget-seconds", 0]
    options = dict(cpu=["--mode", "native", "--devices", "cpu", "--microbatches", 8],
                   mps=["--mode", "native", "--devices", "mps", "--microbatches", 16],
                   inline=auto, spawn=[*auto, "--spawn-single"])
    cases = []
    for index, seed in enumerate(SEEDS):
        job = ["--data", data, "--fixture", work / f"{seed}.pt", "--batch", BATCH, "--steps", STEPS,
               "--seed", seed, "--cpu-threads", THREADS, "--workload", "tiny"]
        _, fixture_s = _launch([*job, "--make-fixture"])
        order = list(ARMS if index == 0 else ARMS[::-1])
        case = dict(seed=seed, fixture_s=fixture_s, order=order, runs={})
        reference = None
        for name in order:
            path = work / f"{seed}-{name}.json"
            start, wall = _launch([*job, *options[name], "--trace-phases", "--trace-startup", "--output", path])
            result = _load(path)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]))
            verify(reference, result, TOLERANCE)
            row = _row(result, _load(Path(str(path) + ".startup.json")), start, wall)
            _check_run(row, name, case)
            case["runs"][name] = row
            print(seed, name, row["devices"], round(wall, 3), row["loss"], flush=True, file=sys.stderr)
        losses = [row["loss"] for row in case["runs"].values()]
        case["validation_gap"] = max(losses) - min(losses)
        cases.append(case)
    return _report(cases, version("forest-p"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check(_load(args.check)), allow_nan=False))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as folder:
            result = _measure(Path(folder), args.data)
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
