"""Time the installed console entry point outside this checkout, using offline examples.

  python benchmarks/validate_cli.py --device cpu --hf --output trial.json
  python -S benchmarks/validate_cli.py --check trial.json

Each command includes interpreter startup, execution and exit. Installation,
recipe copies and offline report verification are separate. No user data,
weights or checkpoint paths are needed to replay the checks.
"""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _finite, _unique
from benchmarks.report import write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "installed-cli-v1"
SEEDS = {"starter": 17, "forecast": 4417, "masked_gpt": 902}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(body):
    return sha256(json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _loads(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def _sources(hf):
    files = {"starter": ROOT / "python/forest_p/_starter.py", "forecast": ROOT / "examples/forecast.py"}
    if hf:
        files["masked_gpt"] = ROOT / "examples/masked_gpt.py"
    return {name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def _schedule(device, hf):
    _require(type(hf) is bool and isinstance(device, str)
             and re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]{0,2})", device)
             and (not device.startswith("cuda:") or int(device[5:]) <= 127), "Invalid device or hf flag")
    target = ["--device", device]
    yield "version", ["--version"]
    yield "doctor", ["doctor", "--train", *target]
    yield "init", ["init", "starter.py"]
    yield "starter_train", ["train", "starter.py", *target, "--steps", "4", "--require-check"]
    for name in (("forecast", "masked_gpt") if hf else ("forecast",)):
        file = name + ".py"
        checkpoint = ["--checkpoint-dir", name + "-run"]
        yield name + "_plan", ["plan", file, *target, "--steps", "2", *checkpoint]
        for command, total, select in (("train", "2", target), ("resume", "4", [])):
            label = name + "_" + command
            yield label, [command, file, *select, "--steps", total, *checkpoint, "--require-check",
                          "--output", label + ".json"]
        yield name + "_report", ["report", name + "_resume.json"]


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _quality(row, steps, tokens=False):
    _require(row["quality_ok"] is True and row["steps"] == row["optimizer_steps"] == steps
             and row["normalization"] == ("tokens" if tokens else "samples"), "Incorrect reference check")
    for field in ("max_loss_difference", "validation_difference", "max_state_difference", "max_optimizer_difference"):
        _require(_number(row[field]) and 0 <= row[field] <= 2.e-4, "Out of tolerance: " + field)


def _summary(data):
    device, hf, calls = data["device"], data["hf"], data["calls"]
    labels = [name for name, _ in _schedule(device, hf)]
    _require(set(calls) == set(labels) and data["protocol"] == PROTOCOL, "Unexpected command set or protocol")
    version = data["trainer_version"]
    _require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:\.dev[0-9]+)?(?:\+[a-z0-9.]+)?", version)
             and calls["version"]["result"] == "forest-p " + version, "Unexpected package version")
    costs = {}
    for label in labels:
        row = calls[label]
        duration = costs[label] = row["wall_s"]
        _require(_number(duration) and duration > 0, "Invalid time: " + label)
        if label not in ("init", "version"):
            _require(row["result"]["trainer_version"] == version, "Mixed package versions")
    _require(calls["init"]["result"]["created"] == "starter.py", "Incorrect generated example")
    doctor = calls["doctor"]["result"]
    _require(doctor["passed"] is True and doctor["train"] is True and doctor["stage"] == "complete"
             and doctor["device"] == device, "Incomplete doctor run")
    training = doctor["checks"]["training"]
    _require(training["steps"] == 4 and training["resumed_from_step"] == 2 and _number(training["validation"]),
             "Doctor did not resume")
    for key in ("continuous_vs_cpu", "resumed_vs_cpu", "resumed_vs_continuous"):
        _quality(training[key], 4)
    _require(data["sources"] == _sources(hf), "Different example scripts")
    recipes = {}
    for name, source in data["sources"].items():
        commands = ("train",) if name == "starter" else ("plan", "train", "resume")
        workload = calls[name + "_train"]["result"]["workload"]
        for command in commands:
            label = name + "_" + command
            row = calls[label]["result"]
            resume = command == "resume"
            steps = 4 if resume or name == "starter" else 2
            _require(row["command"] == command and row["seed"] == SEEDS[name] and row["steps"] == steps
                     and row["has_check"] is True and row["recipe_sha256"] == source
                     and row["workload"] == workload and re.fullmatch("[0-9a-f]{64}", workload), "Wrong recipe")
            decision = row["preview" if command == "plan" else "selection"]
            ranks = decision["selected_ranks"]
            _require(decision["source"] == ("checkpoint" if resume else "manual") and len(ranks) == 1
                     and [p["device"] for p in decision["roster"] if p["rank"] in ranks] == [device],
                     "Device routing changed")
            if command == "plan":
                continue
            _require(row["sha256"] == _digest({k: v for k, v in row.items() if k != "sha256"})
                     and row["protocol"] == "forest-p-local-v1", "Invalid command receipt")
            tokens = name == "masked_gpt"
            _require(row["quality_ok"] is True and row["optimizer_steps"] == steps and _number(row["validation"])
                     and row["devices"] == [device] and row["resumed_from_step"] == (2 if resume else 0)
                     and row["valid_tokens"] == (sum([32, 31, 30, 29][:steps]) if tokens else None)
                     and 0 <= row["check_seconds"] <= row["elapsed_seconds"] <= costs[label], "Invalid training result")
            _quality(row["check"], steps, tokens)
            if resume:
                report = calls[name + "_report"]["result"]
                expected = {k: row[k] for k in ("command", "trainer_version", "steps", "resumed_from_step",
                            "optimizer_steps", "valid_tokens", "validation", "quality_ok", "elapsed_seconds")}
                expected.update(device=device, source="checkpoint", reason=decision["reason"])
                if "checkpoint_summary" in row:
                    expected["checkpoint_summary"] = dict(interval=1, commits=steps-2, skipped={})
                    _require(_digest(row["checkpoint_summary"]) == _digest(expected["checkpoint_summary"]),
                             "Unexpected commit count or fallback")
                _require(report == expected, "Saved report differs from resumed result")
                recipes[name] = sum(costs[name + "_" + step] for step in (*commands, "report"))
    return dict(commands=len(labels), total_wall_s=sum(costs.values()),
                first_training_s=costs["version"] + costs["doctor"],
                starter_s=costs["init"] + costs["starter_train"], recipes_s=recipes)


def check(data):
    _require(data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}),
             "Trial checksum mismatch")
    _require(data["passed"] is True and data["summary"] == _summary(data), "Incorrect trial summary")
    return data


def measure(device, hf):
    binary = Path(sysconfig.get_path("scripts")) / ("forest-p.exe" if os.name == "nt" else "forest-p")
    _require(binary.is_absolute() and binary.is_file(), "Install the wheel in this Python environment first")
    sources = _sources(hf)
    calls = {}
    data = dict(protocol=PROTOCOL, trainer_version=metadata.version("forest-p"), device=device, hf=hf,
                calls=calls, sources=sources, passed=True)
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONHOME", "PYTHONPATH"}}
    env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory(prefix="forest-cli-") as tmp:
        client = Path(tmp).resolve()
        _require(not client.is_relative_to(ROOT), "Choose a temporary directory outside the source tree")
        for name in sources.keys() - {"starter"}:
            (client / (name + ".py")).write_bytes((ROOT / "examples" / (name + ".py")).read_bytes())
        for label, args in _schedule(device, hf):
            start = perf_counter()
            run = subprocess.run([str(binary), *args], cwd=client, env=env, stdin=subprocess.DEVNULL,
                                 capture_output=True, timeout=300)
            wall_s = perf_counter() - start
            _require(run.returncode == 0, f"{label} failed with exit code {run.returncode}")
            result = run.stdout.decode().strip() if label == "version" else _loads(run.stdout)
            if label == "version":
                _require(result == "forest-p " + data["trainer_version"], "Unexpected CLI version")
            if label == "init":
                _require(sha256((client / "starter.py").read_bytes()).hexdigest() == sources["starter"],
                         "Installed template differs from source")
            if "--output" in args:
                _require(_loads((client / args[-1]).read_bytes()) == result, "Console and file output differ")
            if label.endswith("_plan"):
                _require(not (client / args[-1]).exists(), "Planning created a checkpoint directory")
            calls[label] = dict(result=result, wall_s=wall_s)
    data["summary"] = _summary(data)
    data["sha256"] = _digest(data)
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", help="cpu (default), mps or cuda:N")
    parser.add_argument("--hf", action="store_true", help="also run masked GPT-2 with local random weights")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.hf or args.device is not None:
            parser.error("Use --check alone")
        result = check(_loads(args.check.read_bytes()))
    else:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            parser.error("Choose a new output file in an existing directory")
        result = measure("cpu" if args.device is None else args.device, args.hf)
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
