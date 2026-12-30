"""Run an independent reuse/zero pair using the original, still-fresh tiny calibration study.

Run with the original interpreter, working directory, device and software environment.
Point --trainer to that installation's matching TinyDecoder benchmark if it has moved.
The source database, input files and original reports are never modified.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import verify
from benchmarks.compare_qwen_cluster import _require
from benchmarks.report import write_json_atomic
from benchmarks.run_preview import _state
from benchmarks.summarize_qwen_trials import _load


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def run(study, folder, trainer):
    from forest_p import _selection_history as history

    path = study / "summary.json"
    data = _load(path)
    _require(data["protocol"] == "robust-probe-v1" and data["complete"] is True and
             data["trainer_version"] == version("forest-p"), "Use the original complete study and matching wheel")
    cases = data["cases"]
    prior = cases[1]["runs"]["confirm"]
    root = study / "55402-64" / "confirm" / "history"
    key = prior["device_selection"]["history_key"]
    _require(_sha(root / history._FILE) == prior["history_sha256"], "Changed prior history")
    _require((study / "imports").is_dir() and trainer.is_file(), "Missing original imports or training program")
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str((study / "imports").absolute()))
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(protocol="paired-prior-v1", trainer_version=data["trainer_version"], accelerator=data["accelerator"],
                  archive_sha256=_sha(path), trainer_sha256=_sha(trainer), history_sha256=prior["history_sha256"],
                  history_key=key, tolerance=data["tolerance"], comparisons=[], complete=False)

    def save():
        write_json_atomic(folder / "summary.json", result, trailing_newline=True)

    save()
    for case, order in zip(cases[2:4], (("profiles", "zero"), ("zero", "profiles")), strict=True):
        seed, steps = case["seed"], case["steps"]
        source = study / f"{seed}-{steps}"
        ref = source / "zero.json"
        _require(_sha(ref) == case["runs"]["zero"]["report_sha256"], "Changed control report")
        reference = _load(ref)
        pair = dict(seed=seed, steps=steps, fixture=case["fixture"], order=list(order), runs={})
        result["comparisons"].append(pair)
        for name in order:
            work = folder / str(seed) / name
            work.mkdir(parents=True)
            db = work / "history"
            if name == "profiles":
                copytree(root, db)
                _require(_sha(db / history._FILE) == prior["history_sha256"], "Changed history copy")
            else:
                db.mkdir()
            target = work / "result.json"
            cmd = [sys.executable, "-B", str(trainer), "--workload", "tiny", "--batch", "64", "--steps", str(steps),
                   "--seed", str(seed), "--cpu-threads", "4", "--fixture", str(source / "input.pt"), "--mode", "cluster",
                   "--device-policy", "auto", "--accelerator-primary", "--probe-repeats", "5", "--history-dir", str(db),
                   "--selection-cache", str(work / "cache"), "--trace-probe-steps", str(work / "trace"),
                   "--guard-probe-budget", "--probe-budget-seconds", "0", "--trace-phases", "--trace-startup",
                   "--output", str(target)]
            preview = None
            if name == "profiles":
                cmd.append("--reuse-calibrations")
                before = _state(work)
                started = perf_counter()
                report = json.loads(subprocess.check_output([*cmd, "--preview-devices"], env=env))
                preview = dict(report=report, wall_s=perf_counter() - started)
                _require(before == _state(work) and report["preview"] is True and report["history_key"] == key,
                         "Preview changed files or the original calibration environment no longer matches")
                print(seed, "vote", report["plan"]["profile_reuse"], flush=True)
                _require(report["plan"]["profile_reuse"].get("runs") == 2, "Both original calibrations must still be valid")
            started = perf_counter()
            subprocess.run(cmd, check=True, env=env)
            elapsed = perf_counter() - started
            raw = _load(target)
            delta = verify(reference, raw, data["tolerance"])
            decision = raw["device_selection"]
            _require(raw["schedule"] == "dynamic" and raw["fixture_identity"] == case["fixture"]
                     and raw["steps"] == raw["optimizer"]["steps"] == steps and decision["history_key"] == key
                     and decision["plan"]["completed_candidates"] == 0 and not decision["cache_written"]
                     and raw["history_write"] == dict(status="recorded", reason="committed", full_calibration=False)
                     and 0 < raw["training_seconds"] <= elapsed - decision["calibration_seconds"],
                     "Changed workload, measurement, training duration or feedback")
            if preview:
                _require(all(report[k] == decision[k] for k in ("source", "selected_ranks", "plan", "reason")),
                         "Choice changed between preview and training")
            else:
                _require(decision["source"] == "budget" and decision["selected_ranks"] == [0], "Missing control")
            pair["runs"][name] = dict(wall_s=elapsed, training_s=raw["training_seconds"], devices=raw["devices"],
                                      loss=raw["validation"]["loss"], versus_original_loss=delta, preview=preview,
                                      decision=decision, report_sha256=_sha(target))
            print(seed, name, raw["devices"], elapsed, delta, flush=True)
            save()
        direct, zero = pair["runs"]["profiles"], pair["runs"]["zero"]
        pair["validation_difference"] = abs(direct["loss"] - zero["loss"])
        _require(pair["validation_difference"] <= data["tolerance"], "Mismatched pair")
        pair["saving_s"] = zero["wall_s"] - direct["wall_s"]
    _require(_sha(root / history._FILE) == prior["history_sha256"], "Original history changed")
    result["saving_s"] = math.fsum(r["saving_s"] for r in result["comparisons"])
    result["with_previews_saving_s"] = result["saving_s"] - math.fsum(
        r["runs"]["profiles"]["preview"]["wall_s"] for r in result["comparisons"])
    result["complete"] = True
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, default=Path(__file__).with_name("hybrid_decoder_scaling.py"))
    args = parser.parse_args()
    run(args.study, args.output, args.trainer)
