"""Offline Qwen2 / Qwen2.5 Q/V LoRA recipe for forest-p train and resume.

Set FOREST_P_QWEN_DIR to a trusted local base directory with safetensors,
config and tokenizer. Run this file directly with an exported PEFT directory
and --receipt to recheck the held-out loss without reading a checkpoint.
This tiny corpus checks the training and export path, not model quality.
"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import torch

from forest_p.hf import QwenLoRAFactory, causal_lm_loss
from forest_p.training import TrainingJob


TRAIN = (
    "An oak spreads its roots under the path.",
    "An elm grows beside the stream.",
    "Ash leaves turn yellow in autumn.",
    "The rain fills a small pond near the trees.",
    "An owl calls at sunset.",
    "Wildflowers open in the morning light.",
    "The wind carries seeds over the hill.",
    "Ferns grow in damp soil.",
)
VALID = ("An oak grows near the pond.", "The stream flows under the trees.")
RANK, ALPHA, LR, BATCH_SIZE = 8, 16, 1e-4, 2


def _base():
    path = os.environ.get("FOREST_P_QWEN_DIR", "").strip()
    if not path or not Path(path).is_dir():
        raise ValueError("Set FOREST_P_QWEN_DIR to a local Qwen2 or Qwen2.5 base")
    folder = Path(path).resolve()
    if not any((folder / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        raise ValueError("Expected local safetensors weights")
    return folder


class Corpus:
    def __init__(self, factory):
        cfg = factory.config
        tokenizer = factory.tokenizer()
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
        width = min(32, cfg.max_position_embeddings)
        if eos is None or width < 2:
            raise ValueError("Need EOS and room for at least one prediction")

        def encode(texts):
            ids = tokenizer(list(texts), truncation=True, max_length=width - 1,
                            add_special_tokens=False)["input_ids"]
            if any(not row for row in ids):
                raise ValueError("Empty document after tokenization")
            n = 1 + max(map(len, ids))
            tokens = torch.tensor([row + [eos] + [pad] * (n - len(row) - 1) for row in ids])
            if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
                raise ValueError("Token outside the model vocabulary")
            mask = torch.arange(n) <= torch.tensor(list(map(len, ids)))[:, None]
            return dict(input_ids=tokens, attention_mask=mask.long())

        self.train, self.valid = encode(TRAIN), encode(VALID)
        self.validation_tokens = int(self.valid["attention_mask"][:, 1:].sum())
        self.config = cfg.to_dict()
        self.config.pop("_name_or_path", None)

    def __call__(self, step, start, stop, device):
        indices = (step * BATCH_SIZE + torch.arange(start, stop)) % len(TRAIN)
        return {name: values[indices].to(device) for name, values in self.train.items()}

    @torch.no_grad()
    def validate(self, model):
        device = next(model.parameters()).device
        data = {name: values.to(device) for name, values in self.valid.items()}
        total, count = causal_lm_loss(model, data)
        if count.item() != self.validation_tokens or not math.isfinite(total.item()):
            raise ValueError("Invalid validation count or loss")
        return total.item() / self.validation_tokens


def workload_revision(job):
    """Bind the CLI cursor to the tokenized data. Checkpoints separately verify the frozen parameters."""
    corpus = job.batch
    data = [{k: v.tolist() for k, v in sample.items()} for sample in (corpus.train, corpus.valid)]
    settings = [corpus.config, data, LR, RANK, ALPHA, job.seed, job.batch_size, job.microbatch_size]
    return sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _adapter(name):
    return name.endswith((".lora_A.default.weight", ".lora_B.default.weight"))


def _fingerprints(model):
    # Inference mode freezes the adapters too, so classify them by name.
    base, adapter = sha256(), sha256()
    params = 0
    for name, p in model.named_parameters():
        if _adapter(name):
            params += p.numel()
            digest = adapter
        else:
            digest = base
        digest.update(json.dumps([name, str(p.dtype), list(p.shape)]).encode())
        for part in p.detach().reshape(-1).split(1024 * 1024):
            digest.update(part.cpu().contiguous().numpy())
    return dict(frozen_sha256=base.hexdigest(), adapter_sha256=adapter.hexdigest(), adapter_parameters=params)


def _optimizer(model):
    if any(p.requires_grad != _adapter(name) for name, p in model.named_parameters()):
        raise ValueError("Only the default LoRA adapter should be trainable")
    model._initial_digests = _fingerprints(model)
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=LR, foreach=False, fused=False)


def make_job():
    factory = QwenLoRAFactory(_base(), rank=RANK, alpha=ALPHA, cache_base=False)
    corpus = Corpus(factory)
    return TrainingJob(factory, _optimizer, corpus, causal_lm_loss, validate=corpus.validate,
                       normalization="tokens", frozen_base=True, steps=4, batch_size=BATCH_SIZE,
                       microbatch_size=1, seed=50501)


def compare(result, job):
    """Check training invariants only. Run the independent reload check after export."""
    initial = result.model._initial_digests
    current = _fingerprints(result.model)
    if current["frozen_sha256"] != initial["frozen_sha256"]:
        raise ValueError("Frozen parameters changed")
    if not current["adapter_parameters"] or current["adapter_sha256"] == initial["adapter_sha256"]:
        raise ValueError("Expected updated LoRA parameters")
    rows = result.report["history"]
    expected = [int(job.batch(i, 0, job.batch_size, "cpu")["attention_mask"][:, 1:].sum())
                for i in range(job.steps)]
    if ([r["valid_tokens"] for r in rows] != expected or result.report["valid_tokens"] != sum(expected)
            or result.report["optimizer_steps"] != job.steps or not math.isfinite(result.validation)
            or any(not math.isfinite(r["loss"]) for r in rows)):
        raise ValueError("Incorrect token counts, optimizer steps or non-finite loss")
    return dict(current, quality_ok=True, validation_tokens=job.batch.validation_tokens,
                workload_revision=workload_revision(job), rank=RANK, alpha=ALPHA)


def reload_validation(adapter_dir, device="cpu"):
    """Load a fresh local base and standard PEFT adapter and evaluate the same held-out batch."""
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import Qwen2ForCausalLM

    path = Path(adapter_dir).resolve(strict=True)
    if not path.is_dir() or not all((path / n).is_file() for n in ("adapter_config.json", "adapter_model.safetensors")):
        raise ValueError("Expected a local PEFT safetensors directory")
    job = make_job()
    base, info = Qwen2ForCausalLM.from_pretrained(
        _base(), config=job.model_factory.config, local_files_only=True,
        use_safetensors=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete or mismatched base weights")
    model = PeftModel.from_pretrained(base.float(), path, local_files_only=True, is_trainable=False)
    cfg = model.peft_config["default"]
    if cfg.r != RANK or cfg.lora_alpha != ALPHA or set(cfg.target_modules) != {"q_proj", "v_proj"}:
        raise ValueError("Expected the recipe's rank-8 Q/V adapter")
    expected = {name.removesuffix(".default.weight") + ".weight": p.detach()
                for name, p in model.named_parameters() if _adapter(name)}
    saved = load_file(path / "adapter_model.safetensors", device="cpu")
    if not expected or expected.keys() != saved.keys() or any(
            p.dtype != saved[k].dtype or not torch.equal(p, saved[k]) for k, p in expected.items()):
        raise ValueError("Incomplete or mismatched saved adapter")
    return dict(_fingerprints(model), validation=job.validate(model.eval().to(device)),
                validation_tokens=job.batch.validation_tokens, workload_revision=workload_revision(job))


def main():
    from forest_p._cli_training import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    summary = report(args.receipt, verify_export=args.adapter)
    receipt = json.loads(args.receipt.read_bytes())
    if (not summary["export_verified"] or receipt["export"]["format"] != "peft_qv"
            or receipt["recipe_sha256"] != sha256(Path(__file__).read_bytes()).hexdigest()
            or receipt["quality_ok"] is not True or receipt["check"]["quality_ok"] is not True):
        raise ValueError("Expected an intact checked training receipt for this script")
    metrics = reload_validation(args.adapter, args.device)
    if (receipt["revision_sha256"] != sha256(metrics["workload_revision"].encode()).hexdigest()
            or any(receipt["check"][k] != v for k, v in metrics.items() if k != "validation")
            or not math.isclose(metrics["validation"], receipt["validation"], abs_tol=2e-4, rel_tol=0)):
        raise ValueError("Reloaded model, inputs or validation differ from the training receipt")
    print(json.dumps(dict(metrics, passed=True, validation_difference=abs(metrics["validation"] - receipt["validation"])),
                     allow_nan=False))


if __name__ == "__main__":
    main()
