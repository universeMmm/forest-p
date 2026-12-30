"""Check CPU checkpoint routing and exact continuation in the middle of a length cycle.

--output runs the copy and random GPT-2 examples with forest-p[hf] installed.
--check verifies the recorded comparisons using only the Python standard library.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "cycle-resume-v1"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
CASES = {"copy": (58701, [4, 8, 6, 12], 7), "gpt2": (58702, [8, 16, 12, 24], 16)}
RESUME = ["--resume", "--local-trial-order", "challenge", "--selection-target-seconds", "0.001",
          "--guard-challenge-target", "--target-include-startup"]
REJECTION = "No intact checkpoint found for this workload"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(state):
    """Hash tensor contents and typed structure, independent of PyTorch storage IDs."""
    import torch

    def encode(value):
        if torch.is_tensor(value):
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            return ["tensor", str(value.dtype), list(value.shape), sha256(raw.numpy().tobytes()).hexdigest()]
        if isinstance(value, dict):
            return ["dict", [[encode(key), encode(value[key])] for key in sorted(value)]]
        if isinstance(value, (list, tuple)):
            return [type(value).__name__, [encode(item) for item in value]]
        return value

    return sha256(json.dumps(encode(state), allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _invoke(folder, model, cycle, steps, *, resume=False, reject=False):
    cmd = [sys.executable, "-B", str(EXAMPLE), "--model", model, "--steps", str(steps),
           "--seed", str(CASES[model][0]), "--sequence-cycle", ",".join(map(str, cycle)),
           "--timing-window-steps", "1", "--cluster", "--local-single-trials", "--checkpoint-dir", str(folder)]
    cmd.extend(RESUME if resume else ["--fixed-device", "cpu"])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if reject:
        _require(result.returncode != 0 and "ValueError: " + REJECTION in result.stderr,
                 "The changed length cycle did not fail for the expected reason")
        return REJECTION
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def _snapshots(folder):
    return {path: sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob("*/*.pt"))}


def _run(folder, model, steps, *, resume=False):
    import torch

    metrics = _invoke(folder, model, CASES[model][1], steps, resume=resume)
    path, = folder.glob(f"*/{steps:020d}-*.pt")
    digest = sha256(path.read_bytes()).hexdigest()
    _require(path.stem.endswith("-" + digest), "Broken checkpoint digest")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    rows = saved["history"]
    _require(saved["model"] and saved["optimizer"]["state"], "Missing weights or optimizer state")
    _require(all("momentum_buffer" in item for item in saved["optimizer"]["state"].values()),
             "Missing SGD momentum")
    fields = ("devices", "selection", "steps", "loss", "validation", "sequence_cycle", "resumed_from_step",
              "completed_candidates", "valid_tokens", "initial_loss")
    row = {name: metrics[name] for name in fields if name in metrics}
    if resume:
        for key in ("probe_steps", "completed_steps", "selection_reason"):
            row[key] = metrics[key]
        _require(not metrics.get("probe_timing") and "challenge_ranks" not in metrics,
                 "Resume ran a challenge")
    row.update(cursor=saved["cursor"], seed=saved["config"]["seed"], checkpoint_sha256=digest,
               model_sha256=_digest(saved["model"]), optimizer_sha256=_digest(saved["optimizer"]),
               step_losses=[item["loss"] for item in rows], samples=[sum(item["allocations"]) for item in rows],
               executed_steps=[item["first_step"] for item in metrics["timing_windows"]])
    if model == "gpt2":
        row["step_tokens"] = [item["valid_tokens"] for item in rows]
    return row


def _case(folder, model):
    prefix_dir = folder / "split"
    prefix = _run(prefix_dir, model, 3)
    before = _snapshots(prefix_dir)
    # Change only the fourth length, which the prefix has not reached yet.
    changed = CASES[model][1].copy()
    changed[-1] += 1
    rejection = _invoke(prefix_dir, model, changed, 7, resume=True, reject=True)
    after = _snapshots(prefix_dir)
    _require(before == after, "Rejected restart changed the checkpoint set")
    return dict(prefix=prefix, changed_cycle=dict(sequence_cycle=changed, error=rejection,
                                                  before_sha256=list(before.values()), after_sha256=list(after.values())),
                resumed=_run(prefix_dir, model, 7, resume=True),
                uninterrupted=_run(folder / "full", model, 7))


def _check_case(model, case):
    seed, cycle, batch = CASES[model]
    changed = case["changed_cycle"]
    before = changed["before_sha256"]
    _require(changed["sequence_cycle"] == cycle[:-1] + [cycle[-1] + 1] and changed["error"] == REJECTION
             and len(before) == 2 and all(re.fullmatch("[0-9a-f]{64}", digest) for digest in before)
             and before[-1] == case["prefix"]["checkpoint_sha256"] and before == changed["after_sha256"],
             "The incompatible restart was not rejected cleanly")
    for label, steps, offset in (("prefix", 3, 0), ("resumed", 7, 3), ("uninterrupted", 7, 0)):
        row = case[label]
        _require(row["devices"] == ["cpu"] and row["seed"] == seed and row["sequence_cycle"] == cycle
                 and row["steps"] == row["cursor"] == steps and row["resumed_from_step"] == offset
                 and row["executed_steps"] == list(range(offset + 1, steps + 1))
                 and row["samples"] == [batch] * steps, "Incorrect progress or workload")
        _require(row["selection"] == ("checkpoint" if offset else "manual")
                 and type(row["completed_candidates"]) is int and row["completed_candidates"] == 0,
                 "Expected a direct launch on the saved CPU")
        if offset:
            _require(row["selection_reason"] == "resume_topology"
                     and type(row["probe_steps"]) is int and row["probe_steps"] == 0
                     and row["completed_steps"] == steps - offset, "Restart ignored checkpoint priority")
        _require(len(row["step_losses"]) == steps and row["loss"] == row["step_losses"][-1]
                 and all(type(v) in (float, int) and isfinite(v) for v in [row["validation"], *row["step_losses"]]),
                 "Invalid training losses")
        for key in ("model_sha256", "optimizer_sha256", "checkpoint_sha256"):
            _require(re.fullmatch("[0-9a-f]{64}", row[key]), "Invalid state digest")
        if model == "gpt2":
            expected = [batch * (cycle[i % len(cycle)] - 1) for i in range(steps)]
            _require(row["step_tokens"] == expected and row["valid_tokens"] == sum(expected)
                     and row["initial_loss"] == row["step_losses"][0], "Incorrect shifted-token counts or loss")
    prefix, resumed, full = (case[name] for name in ("prefix", "resumed", "uninterrupted"))
    _require(prefix["step_losses"] == full["step_losses"][:3], "Prefix differs from reference")
    for key in ("model_sha256", "optimizer_sha256", "step_losses", "validation"):
        _require(resumed[key] == full[key], f"Restart differs from uninterrupted training in {key}")


def check(data):
    _require(data["protocol"] == PROTOCOL and data["passed"] is True and set(data["cases"]) == set(CASES),
             "Wrong protocol or missing cases")
    _require(data["resume_options"] == RESUME, "Unexpected restart options")
    for model in CASES:
        _check_case(model, data["cases"][model])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        report = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as folder:
            cases = {m: _case(Path(folder) / m, m) for m in CASES}
        report = check(dict(protocol=PROTOCOL, passed=True, cases=cases, resume_options=RESUME, version=version("forest-p"),
                            torch=version("torch"), transformers=version("transformers")))
        write_json_atomic(args.output, report, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
