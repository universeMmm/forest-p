"""Reload local Qwen queue exports with PEFT and replay validation without training.

Point --root at the experiment directory. Every seed-N/ must contain a raw
report.json and an adapter/ directory. --expect-count detects missing tasks.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _number, _require
from benchmarks.qwen_cluster import _digest, _tokens
from benchmarks.qwen_queue_quality import validate_run
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"


def _inspect(folder):
    report_path = folder / "report.json"
    adapter = folder / "adapter"
    _require(not folder.is_symlink() and report_path.is_file() and not report_path.is_symlink()
             and adapter.is_dir() and not adapter.is_symlink(), "Incomplete delivery or symlink")
    _require({p.name for p in adapter.iterdir()} == {CONFIG, WEIGHTS}
             and all(p.is_file() and not p.is_symlink() for p in adapter.iterdir()), "Unexpected adapter files")
    report = _load(report_path)
    export = report.pop("adapter_export", None)
    _require(isinstance(export, dict), "Missing adapter export receipt")
    seed = int(folder.name[5:])
    # Validate the training portion with the existing fixed recipe separately
    # from export checks. These durations are not no-export speed comparisons.
    label = "pair" if report["contract"]["mode"] == "physical" else "single_a"
    contract = validate_run(report, label, seed)
    content = (adapter / WEIGHTS).read_bytes()
    _require(export["bytes"] == len(content) and export["parameter_count"] == contract["trainable_parameters"]
             and export["sha256"] == sha256(content).hexdigest()
             and export["config_sha256"] == sha256((adapter / CONFIG).read_bytes()).hexdigest(),
             "Exported adapter files differ from the receipt")
    cfg = _load(adapter / CONFIG)
    cfg.pop("base_model_name_or_path", None)  # The two workers may have different model paths.
    _require(cfg["inference_mode"] is True and cfg["peft_type"] == "LORA" and cfg["task_type"] == "CAUSAL_LM"
             and cfg["r"] == contract["lora_rank"] and cfg["lora_alpha"] == contract["alpha"]
             and cfg["target_modules"] == contract["targets"], "Wrong adapter settings")
    return adapter, report, export, cfg


def discover(root, expect_count=None):
    folders = sorted(p for p in root.rglob("seed-*") if p.is_dir() and re.fullmatch("seed-[0-9]+", p.name))
    _require(folders and (expect_count is None or len(folders) == expect_count), "Unexpected delivery count")
    rows = [_inspect(folder) for folder in folders]
    _require(all(r[3] == rows[0][3] for r in rows), "Different PEFT configurations")
    return rows


def _result(root, adapter, report, export, digest, loss, tokens):
    _number(loss, "reloaded validation loss")
    gap = abs(loss - report["validation_loss"])
    _require(digest == report["workers"][0]["adapter_sha256"], "Reloaded adapter parameter mismatch")
    _require(tokens == report["validation_tokens"] and gap <= TOLERANCE, "Reloaded validation mismatch")
    return dict(path=adapter.relative_to(root).as_posix(), seed=report["contract"]["seed"],
                sha256=export["sha256"], config_sha256=export["config_sha256"], adapter_sha256=digest,
                validation_loss=loss, reported_loss=report["validation_loss"], gap=gap, validation_tokens=tokens)


def verify(root, model_dir, fixture, device="cpu", expect_count=None):
    rows = discover(root, expect_count)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import peft
    import torch
    import transformers
    from safetensors.torch import load
    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
    from forest_p.hf import causal_lm_loss

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    options = dict(local_files_only=True, trust_remote_code=False)
    contract = rows[0][1]["contract"]
    cfg = transformers.AutoConfig.from_pretrained(model_dir, **options)
    settings = cfg.to_dict()
    settings.pop("_name_or_path", None)
    _require(_digest(settings) == contract["config_sha256"], "Different base configuration")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, **options)
    valid = encode(fixture / "validation.txt", tokenizer, contract["max_length"], cfg.vocab_size)
    _require(_tokens(valid) == contract["validation_sha256"], "Different validation inputs")
    base = load_qwen_base(model_dir, cfg)
    # Match the original requires_grad partition for parameter_digest. All
    # inference below is in eval/no_grad mode. No optimizer is constructed.
    model = peft.PeftModel.from_pretrained(base, rows[0][0], local_files_only=True, is_trainable=True).eval()
    frozen = parameter_digest(model, False)
    _require(frozen == contract["frozen_sha256"], "Different frozen base")
    model.to(device)
    params = {k.removesuffix(".default.weight") + ".weight": v
              for k, v in model.named_parameters() if v.requires_grad}
    _require(sum(p.numel() for p in params.values()) == contract["trainable_parameters"], "Wrong parameters")
    deliveries = []
    with torch.no_grad():
        for i, (adapter, report, export, _) in enumerate(rows):
            raw = (adapter / WEIGHTS).read_bytes()
            _require(sha256(raw).hexdigest() == export["sha256"]
                     and sha256((adapter / CONFIG).read_bytes()).hexdigest() == export["config_sha256"],
                     "Adapter changed during verification")
            state = load(raw)
            _require(len(state) == export["tensor_count"] and state.keys() == params.keys()
                     and all(v.shape == params[k].shape and v.dtype == params[k].dtype for k, v in state.items()),
                     "Missing or unexpected adapter tensors")
            if i:
                # Overwrite the complete default adapter. Matching keys prevent
                # missing tensors from silently reusing the previous export.
                peft.set_peft_model_state_dict(model, state.copy())
            _require(all(torch.equal(params[k].cpu(), v) for k, v in state.items()), "PEFT load mismatch")
            total = count = 0
            for j in range(len(valid["input_ids"])):
                batch = {k: v[j:j + 1].to(device) for k, v in valid.items()}
                loss, n = causal_lm_loss(model, batch)
                total += loss.item()
                count += n.item()
            _require(count > 0, "No validation tokens")
            deliveries.append(_result(root, adapter, report, export, parameter_digest(model, True), total / count, count))
    _require(parameter_digest(model, False) == frozen, "Frozen base changed during verification")
    return dict(kind="qwen-deliveries-v1", device=device, frozen_sha256=frozen, deliveries=deliveries,
                count=len(deliveries), max_gap=max(d["gap"] for d in deliveries), tolerance=TOLERANCE,
                versions=dict(torch=str(torch.__version__), peft=peft.__version__, transformers=transformers.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "fixture", "root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--expect-count", type=int)
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error("Use a new output file")
    summary = verify(args.root, args.model_dir, args.fixture, args.device, args.expect_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, summary, overwrite=False, trailing_newline=True, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "deliveries"}, allow_nan=False))


if __name__ == "__main__":
    main()
