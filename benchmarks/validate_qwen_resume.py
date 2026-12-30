"""Compare fresh and resumed local Qwen LoRA jobs, including adapter reload.

Each row launches the documented example in a fresh Python process. Use
--include-frozen only with room for two additional FP32 base snapshots.
No model, tokenizer or user text is downloaded. Temporary runs are removed.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _run(folder, model, name, steps, device, *, full=False, resume=False, baseline=False):
    output = folder / name
    command = [sys.executable, "-B", str(ROOT / "examples" / "finetune_qwen.py"),
               "--model-dir", str(model), "--train", str(ROOT / "examples/data/forest-train.txt"),
               "--validation", str(ROOT / "examples/data/forest-valid.txt"), "--output", str(output),
               "--device", "auto" if resume else device, "--steps", str(steps), "--seed", "737",
               "--batch-size", "2", "--microbatch-size", "1", "--max-length", "32"]
    if not baseline:
        command += ["--cluster", "--checkpoint-dir", str(folder / "snapshots"), "--checkpoint-interval", "2"]
    if resume:
        command.append("--resume")
    if full:
        command.append("--include-frozen")
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    start = perf_counter()
    subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL)
    wall = perf_counter() - start
    report = json.loads((output / "report.json").read_bytes())
    _check((output / "adapter/adapter_model.safetensors").stat().st_size > 0, "Missing PEFT export")
    _check(report["optimizer_steps"] == steps and len(report["training_losses"]) == steps
           and report["valid_tokens"] > 0 and report["validation_tokens"] > 0
           and report["device"] == device and report["frozen_verified"]
           and math.isclose(report["validation_after"], report["validation_reloaded"], rel_tol=1.e-5, abs_tol=1.e-6),
           "Unexpected training, device, frozen parameters or validation")
    if not baseline:
        route = report["route"]
        expected = {"prefix": 0, "resumed": 1, "complete": 2}[name]
        _check(report["resumed_from_step"] == expected and report["omit_frozen"] is not full
               and route["source"] == ("checkpoint" if resume else "manual")
               and route["checkpoint_cursor_hint"] == (expected if resume else None)
               and route["completed_steps"] == steps - expected and route["probe_steps"] == 0
               and 0 < route["selection_seconds"] < wall, "Unexpected recovery route or cursor")
        files = sorted((folder / "snapshots").rglob("*.pt"))
        _check(len(files) == steps and files[-1].stat().st_size == report["checkpoint_bytes"] > 0,
               "Checkpoint generations or sizes differ")
    return dict(report, process_wall_seconds=wall)


def compare(work, model, device="cpu", include_frozen=False):
    reference = _run(work, model, "baseline", 2, device, baseline=True)
    results = dict(baseline=reference)
    same = ("device", "model", "layers", "rank", "alpha", "targets", "seed", "lr", "trainable_parameters",
            "batch_size", "microbatch_size", "max_length", "validation_tokens", "frozen_sha256", "validation_before")
    for full in (False, True) if include_frozen else (False,):
        label = "full" if full else "compact"
        outcomes = results[label] = {}
        with TemporaryDirectory(dir=work) as tmp:
            for name, steps in (("prefix", 1), ("resumed", 2), ("complete", 2)):
                row = _run(Path(tmp), model, name, steps, device, full=full, resume=name != "prefix")
                _check(all(row[k] == reference[k] for k in same), "Different frozen base or job settings")
                _check(row["training_losses"] == reference["training_losses"][:steps], "Training curves differ")
                if steps == 2:
                    _check(all(row[k] == reference[k] for k in ("adapter_sha256", "valid_tokens", "validation_after")),
                           "Resumed adapter, valid tokens or validation loss differ")
                outcomes[name] = row
    if include_frozen:
        _check(results["full"]["prefix"]["checkpoint_bytes"] > results["compact"]["prefix"]["checkpoint_bytes"],
               "Expected a larger checkpoint when saving the frozen base")
    return dict(passed=True, time_scope="one fresh interpreter through exit per row", runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, help="Existing local folder supporting checkpoint hard links")
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda:N. Requires deterministic reruns.")
    parser.add_argument("--include-frozen", action="store_true", help="Also save two full FP32 generations")
    args = parser.parse_args()
    if args.device == "auto":
        parser.error("Select a specific starting device. Restarts use the saved one.")
    with TemporaryDirectory(dir=args.work_dir) as tmp:
        result = compare(Path(tmp), args.model_dir.resolve(), args.device, args.include_frozen)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
