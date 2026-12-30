"""Greedy local inference with one verified dev51 two-Mac adapter delivery."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_deliveries import _inspect
from benchmarks.compare_qwen_cluster import _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_delivery import verify_export


def generate(model_dir, delivery, prompt, *, device="cpu", max_new_tokens=24):
    _require(re.fullmatch("seed-[0-9]+", delivery.name), "Expected a seed-N/ directory")
    _require(type(max_new_tokens) is int and max_new_tokens > 0 and prompt.strip(), "Invalid prompt or budget")
    adapter, report, export, _ = _inspect(delivery)
    verify_export(dict(report, adapter_export=export), adapter)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer
    from examples.finetune_qwen import load_qwen_base, parameter_digest

    torch.set_num_threads(4)
    opts = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(model_dir, **opts)
    values = config.to_dict()
    values.pop("_name_or_path", None)
    contract = report["contract"]
    _require(_digest(values) == contract["config_sha256"], "Different Qwen base configuration")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **opts)
    inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
    length = inputs["input_ids"].shape[1]
    _require(0 < length and length + max_new_tokens <= config.max_position_embeddings, "Context limit exceeded")
    # Reconstruct the training parameter groups for digest checks, then freeze
    # the complete model before any forward pass. No optimizer is created.
    base = load_qwen_base(model_dir, config)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True, is_trainable=True)
    _require(parameter_digest(model, False) == contract["frozen_sha256"], "Different frozen parameters")
    _require(parameter_digest(model, True) == report["workers"][0]["adapter_sha256"], "Wrong adapter loaded")
    model.requires_grad_(False).eval().to(device)
    with torch.inference_mode():
        sequence = model.generate(**inputs.to(device), max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
    suffix = sequence[0, length:].tolist()
    _require(0 < len(suffix) <= max_new_tokens, "Unexpected completion length")
    return dict(seed=contract["seed"], device=device, adapter_sha256=export["sha256"],
                generated_tokens=len(suffix), completion=tokenizer.decode(suffix, skip_special_tokens=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--max-new-tokens", type=int, default=24)
    args = p.parse_args()
    print(json.dumps(generate(**vars(args)), ensure_ascii=False))


if __name__ == "__main__":
    main()
