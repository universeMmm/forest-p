"""Check installed resume-root on stopped dev52 Qwen references.

Only run() needs the trusted local study, an installed wheel and MPS. verify()
binds the public metrics to the historical same-seed runs without loading
models, checkpoints or the training package.
"""
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.qwen_cluster import _checkpoint_key
from benchmarks.check_wheel import _release
from benchmarks.validate_cli import _digest, _loads, _require


ARCHIVE = Path(__file__).with_name("qwen-isolated-dev52.json")
RECIPE = Path(__file__).resolve().parents[1] / "examples/qwen_resume_root.py"
GENERATION = re.compile(r"([0-9]{20})-[0-9]{20}-([0-9a-f]{64})\.pt")


def _trials():
    data = _loads(ARCHIVE.read_bytes())
    trials = data["trials"]
    _require(data["kind"] == "qwen-isolated-dev52" and data["inputs"]["versions"]["forest-p"] == "0.5.0.dev52"
             and [t["seed"] for t in trials] == [95901, 95902, 95903], "Wrong dev52 Qwen study")
    return trials


def _expected(trial):
    ref, single = trial["reference"], trial["shrink"]["report"]
    worker, = single["workers"]
    gap = abs(single["validation_loss"] - ref["report"]["validation_loss"])
    _require(gap <= 2e-4 and ref["split"]["history_sha256"] == trial["shrink"]["final"]["prefix_sha256"],
             "Incompatible dev52 references")
    return dict(seed=trial["seed"], checkpoint_sha256=ref["split"]["sha256"], resumed_from_step=16,
                executed_steps=16, optimizer_steps=single["optimizer_steps"], valid_tokens=single["valid_tokens"],
                validation_tokens=single["validation_tokens"], validation_loss=single["validation_loss"],
                reference_gap=gap, adapter_sha256=worker["adapter_sha256"], trajectory_sha256=worker["trajectory_sha256"],
                frozen_sha256=worker["frozen_sha256"], weights_sha256=single["adapter_export"]["sha256"],
                config_matches=True)


def verify(rows) -> dict:
    """Recheck the strict public schema. Only command durations vary across replays."""
    trials = _trials()
    _require(isinstance(rows, list) and len(rows) == len(trials), "Expected all three Qwen runs")
    for row, trial in zip(rows, trials):
        _require(isinstance(row, dict), "Invalid Qwen result")
        seconds = row.get("elapsed_seconds")
        _require(type(seconds) in (float, int) and 0 < seconds < math.inf, "Invalid Qwen command duration")
        _require(_digest(row) == _digest(dict(_expected(trial), elapsed_seconds=seconds)),
                 "Qwen metrics, digests or fields differ from the dev52 study")
    return dict(trials=len(rows), median_seconds=median(row["elapsed_seconds"] for row in rows),
                max_reference_gap=max(row["reference_gap"] for row in rows))


def _read(path):
    _require(not path.is_symlink() and path.is_file(), "Expected a regular study file")
    return path.read_bytes()


def _commits(folder, key, steps):
    _require(not folder.is_symlink() and not os.path.lexists(folder / ".forest-p-ssh.json"),
             "Refusing supervised or linked checkpoints")
    namespace = folder / ("forest-p-v1-" + key)
    _require(list(folder.glob("forest-p-v1-*")) == [namespace] and not namespace.is_symlink(),
             "Unexpected checkpoint namespace")
    files = sorted(namespace.glob("*.pt"))
    _require(len(files) == len(steps), "Wrong checkpoint count")
    rows = []
    for path, step in zip(files, steps):
        match = GENERATION.fullmatch(path.name)
        _require(match and int(match[1]) == step, "Unexpected generation")
        raw = _read(path)
        digest = sha256(raw).hexdigest()
        _require(match[2] == digest and path.stat().st_nlink == 1, "Corrupt or linked checkpoint")
        rows.append(dict(step=step, expected=match[2], sha256=digest, bytes=len(raw), intact=True))
    return files, rows


def _reference(base, ref, key):
    job = base / "reference/job"
    _require(_digest(_loads(_read(job / "completed.json"))) == _digest(ref["completed"])
             and _digest(_loads(_read(job / "pair/command.json"))) == _digest(ref["command"]),
             "Different or incomplete dev52 reference")
    files, rows = _commits(base / "reference/checkpoints", key, (8, 16, 24, 32))
    _require(_digest(rows) == _digest(ref["command"]["after"]) and rows[1]["sha256"] == ref["split"]["sha256"]
             and rows[3]["sha256"] == ref["final"]["sha256"], "Reference checkpoint bytes changed")
    return files


def _config(adapter, export):
    config = _read(adapter / "adapter_config.json")
    weights = _read(adapter / "adapter_model.safetensors")
    _require(sha256(config).hexdigest() == export["config_sha256"] and len(weights) == export["bytes"]
             and sha256(weights).hexdigest() == export["sha256"], "Changed Qwen export")
    data = _loads(config)
    data.pop("base_model_name_or_path", None)
    return data


def _measure(base, trial, cli, work, env):
    from forest_p._cli_training import report

    ref, single = trial["reference"], trial["shrink"]["report"]
    original = base / "shrink/restart/single/adapter"
    expected_config = _config(original, single["adapter_export"])
    contract = ref["report"]["contract"].copy()
    for field in ("initial_adapter_sha256", "frozen_sha256", "trainable_parameters"):
        del contract[field]
    key = sha256(_checkpoint_key(contract).encode()).hexdigest()
    files = _reference(base, ref, key)
    state, output, adapter = work / "state", work / "result.json", work / "adapter"
    namespace = state / files[0].parent.name
    namespace.mkdir(parents=True)
    for path in files[:2]:
        with (namespace / path.name).open("xb") as target:
            target.write(_read(path))
    _, prefix = _commits(state, key, (8, 16))
    _require(prefix == ref["command"]["after"][:2], "Incorrect starting checkpoint copies")

    cmd = [cli, "resume-root", RECIPE, "--device", "mps", "--host", socket.gethostname().casefold().rstrip("."),
           "--checkpoint-dir", state, "--checkpoint-interval", "8", "--omit-frozen", "--require-check",
           "--export-adapter", adapter, "--output", output]
    start = perf_counter()
    proc = subprocess.run(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=240)
    elapsed = perf_counter() - start
    _require(proc.returncode == 0, f"Qwen resume-root failed for seed {trial['seed']} (exit {proc.returncode})")
    receipt = _loads(_read(output))
    summary = report(output, verify_export=adapter)
    check = receipt["check"]
    recovery = dict(initial_ranks=2, executed_steps=16, batch_size=2, checkpoint_interval=8,
                    samples_by_rank=[48], retired_samples_by_rank=[16])
    _require(_digest(receipt) == _digest(_loads(proc.stdout)) and receipt["command"] == "resume-root"
             and receipt["trainer_version"] == _release() and receipt["workload"] == key
             and receipt["recipe_sha256"] == sha256(RECIPE.read_bytes()).hexdigest()
             and receipt["devices"] == ["mps"] and receipt["steps"] == 32 and receipt["omit_frozen"] is True
             and receipt["quality_ok"] is True and receipt["elapsed_seconds"] <= elapsed
             and summary["source"] == "manual" and _digest(summary["recovery"]) == _digest(recovery)
             and check["adapter_parameters"] == 540672 and check["validation_before"] == single["validation_before"],
             "Unexpected installed Qwen receipt")
    export = receipt["export"]
    _require(export["format"] == "peft_qv" and summary["export_verified"] is True
             and export["tensor_count"] == 96 and export["parameter_count"] == 540672,
             "Unexpected adapter export")
    config = _config(adapter, export)
    _require(_reference(base, ref, key) == files, "Reference changed during recovery")
    _, final = _commits(state, key, (8, 16, 24, 32))
    _require(final[:2] == prefix, "Recovery changed a copied checkpoint")
    return dict(seed=receipt["seed"], checkpoint_sha256=prefix[-1]["sha256"],
                resumed_from_step=receipt["resumed_from_step"], executed_steps=check["executed_steps"],
                optimizer_steps=receipt["optimizer_steps"], valid_tokens=receipt["valid_tokens"],
                validation_tokens=check["validation_tokens"], validation_loss=receipt["validation"],
                reference_gap=abs(receipt["validation"] - ref["report"]["validation_loss"]),
                adapter_sha256=check["adapter_sha256"], trajectory_sha256=check["trajectory_sha256"],
                frozen_sha256=check["frozen_sha256"], weights_sha256=export["sha256"],
                config_matches=_digest(config) == _digest(expected_config), elapsed_seconds=elapsed)


def run(series: Path, model_dir: Path, fixture: Path, cli: Path, folder: Path) -> list[dict]:
    """Run local CLI commands in fresh directories. Never pass the source checkpoint path to the CLI."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               FOREST_QWEN_MODEL=str(model_dir.resolve()), FOREST_QWEN_FIXTURE=str(fixture.resolve()))
    rows = []
    for trial in _trials():
        seed = str(trial["seed"])
        with TemporaryDirectory(dir=folder, prefix="qwen-root-") as tmp:
            rows.append(_measure(series / seed, trial, cli.absolute(), Path(tmp).resolve(),
                                 dict(env, FOREST_QWEN_SEED=seed)))
    verify(rows)
    return rows
