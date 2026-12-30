"""Compare two installed wheels restoring copies of the same Qwen LoRA checkpoint.

Use a trusted local Qwen2.5-0.5B base. A fresh process runs each command.
The outer timer includes imports, setup, verification, output and exit. Copying
the input checkpoint and checking its file digest happen outside this timer.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
BEFORE, AFTER = "0.5.0.dev50", "0.5.0.dev51"
ROLES = ("prefix", "before", "after", "reference")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")


def _snapshot(directory, step):
    matches = list(directory.glob(f"forest-p-v1-*/{step:020d}-*.pt"))
    _require(len(matches) == 1, "Missing or ambiguous checkpoint")
    path, = matches
    digest = sha256(path.read_bytes()).hexdigest()
    _require(path.stem.split("-")[-1] == digest, "Checkpoint file digest mismatch")
    return path, digest


def _worker(args):
    sys.path.insert(0, str(ROOT))
    import torch
    from examples import qwen_job
    from forest_p import _frozen_base
    from forest_p.training import Checkpoints

    seed, label = args.first_seed, args.worker
    release = version("forest-p")
    _require(release == (BEFORE if label in ("prefix", "before") else AFTER), "Wrong forest-p version")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    job = replace(qwen_job.make_job(), seed=seed, steps=2 if label == "prefix" else 4)
    resume = label in ("before", "after")
    spec = Checkpoints(args.output / label, qwen_job.workload_revision(job), interval=2,
                       omit_frozen=True, resume=resume)
    job = replace(job, checkpoints=spec)
    calls, digests = [], []
    original = _frozen_base._digest

    def timed(parameters):
        start = perf_counter()
        value = original(parameters)
        digests.append(perf_counter() - start)
        return value

    def batch(step, start, stop, device):
        calls.append([step, start, stop])
        return job.batch(step, start, stop, device)

    # Instrument actual batch reads separately from the recipe's post-run token checks.
    with patch.object(_frozen_base, "_digest", timed):
        start = perf_counter()
        result = replace(job, batch=batch).run(device=args.device)
        elapsed = perf_counter() - start
    check = qwen_job.compare(result, job)
    report = result.report
    history = [{k: row[k] for k in ("loss", "valid_tokens", "allocations")} for row in report["history"]]
    data = dict(label=label, seed=seed, version=release, device=args.device,
                versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                              transformers=version("transformers"), peft=version("peft"),
                              safetensors=version("safetensors")),
                cpu_threads=torch.get_num_threads(), steps=report["steps"], batch_calls=calls,
                resumed_from_step=report["resumed_from_step"], optimizer_steps=report["optimizer_steps"],
                valid_tokens=report["valid_tokens"], history=history, validation_loss=result.validation,
                frozen_base=report["frozen_base"], initial_adapter_sha256=result.model._initial_digests["adapter_sha256"],
                check=check, run_seconds=elapsed, digest_count=len(digests), digest_seconds=digests)
    _write(args.output / f"{label}.json", data)


def _launch(args, folder, seed, label):
    python = args.before_python if label in ("prefix", "before") else args.after_python
    resume = label in ("before", "after")
    target = folder / label
    input_digest = None
    if resume:
        shutil.copytree(folder / "prefix", target)
        _, input_digest = _snapshot(target, 2)
    env = dict(os.environ, FOREST_P_QWEN_DIR=str(args.model_dir.resolve()), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4")
    cmd = [python, "-IB", SCRIPT, "--worker", label, "--first-seed", str(seed),
           "--device", args.device, "--output", folder]
    with (folder / f"{label}.log").open("xb") as log:
        start = perf_counter()
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                       timeout=600, check=True)
        duration = perf_counter() - start
    data = json.loads((folder / f"{label}.json").read_bytes())
    path, digest = _snapshot(target, 2 if label == "prefix" else 4)
    if resume:
        _require(_snapshot(target, 2)[1] == input_digest, "Resume modified the input snapshot")
    data.update(command_seconds=duration, input_checkpoint_sha256=input_digest,
                checkpoint_sha256=digest, checkpoint_bytes=path.stat().st_size)
    _write(folder / f"{label}-command.json", data)
    print(seed, label, round(duration, 3), data["digest_count"], round(sum(data["digest_seconds"]), 3),
          data["validation_loss"], flush=True)
    return data


def verify_trial(trial):
    runs = trial["runs"]
    start, ref = runs["prefix"], runs["reference"]
    for label in ROLES:
        run = runs[label]
        steps = 2 if label == "prefix" else 4
        cursor = 2 if label in ("before", "after") else 0
        _require(run["label"] == label and run["seed"] == trial["seed"] and
                 run["version"] == (BEFORE if label in ("prefix", "before") else AFTER),
                 "Wrong label, seed or version")
        _require(run["steps"] == run["optimizer_steps"] == steps and run["resumed_from_step"] == cursor
                 and run["input_checkpoint_sha256"] == (start["checkpoint_sha256"] if cursor else None)
                 and run["batch_calls"] == [[i, j, j + 1] for i in range(cursor, steps) for j in range(2)],
                 "Incorrect checkpoint, cursor or post-restart batch reads")
        _require(run["digest_count"] == len(run["digest_seconds"]) == (2 if label == "before" else 1)
                 and all(t > 0 for t in run["digest_seconds"])
                 and sum(run["digest_seconds"]) <= run["run_seconds"] <= run["command_seconds"],
                 "Unexpected digest passes or timings")
        _require(all(run[k] == ref[k] for k in ("versions", "device", "cpu_threads", "frozen_base",
                                                "initial_adapter_sha256")), "Environment or model changed")
        _require(run["check"]["quality_ok"] is True and all(run["check"][k] == ref["check"][k] for k in
                 ("frozen_sha256", "adapter_parameters", "validation_tokens", "workload_revision", "rank", "alpha")),
                 "Workload or base changed")
        _require(len(run["history"]) == steps and run["history"] == ref["history"][:steps]
                 and run["valid_tokens"] == sum(row["valid_tokens"] for row in run["history"]),
                 "Loss trajectory, allocation or token mismatch")
        if cursor:
            _require(run["validation_loss"] == ref["validation_loss"]
                     and run["check"]["adapter_sha256"] == ref["check"]["adapter_sha256"],
                     "Resume differs from uninterrupted training")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before-python", type=Path)
    p.add_argument("--after-python", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first-seed", type=int, default=95101)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--worker", choices=ROLES, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return _worker(args)
    if not (args.model_dir and args.model_dir.is_dir() and all(
            path and path.is_file() for path in (args.before_python, args.after_python))):
        p.error("Provide a local --model-dir and installed --before-python and --after-python")
    if args.count < 1 or not 0 <= args.first_seed <= 2**64 - args.count:
        p.error("Use a positive count of consecutive unsigned 64-bit seeds")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    trials = [dict(seed=args.first_seed + i, order=list(ROLES) if i % 2 == 0 else
                   ["prefix", "after", "before", "reference"]) for i in range(args.count)]
    study = dict(kind="qwen-resume-cost-v1", device=args.device, trials=trials,
                 recipe_sha256=sha256((ROOT / "examples/qwen_job.py").read_bytes()).hexdigest(),
                 runner_sha256=sha256(SCRIPT.read_bytes()).hexdigest())
    _write(args.output / "manifest.json", study)
    for trial in trials:
        folder = args.output / str(trial["seed"])
        folder.mkdir()
        trial["runs"] = {label: _launch(args, folder, trial["seed"], label) for label in trial["order"]}
        verify_trial(trial)
    _write(args.output / "summary.json", study)


if __name__ == "__main__":
    main()
