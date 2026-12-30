"""Resume the dev52 two-Mac Qwen2.5-0.5B study on its original MPS root.

Use an independent, trusted copy of committed snapshots after all original
workers have stopped. Never use a pending SSH job or remove its journal.
Keep this recipe in the extracted source tree beside the original helpers.

    export FOREST_QWEN_MODEL=/path/to/base
    export FOREST_QWEN_FIXTURE=/path/to/fixture
    export FOREST_QWEN_SEED=95901
    python -IB -m forest_p resume-root examples/qwen_resume_root.py \
      --device mps --checkpoint-dir ./stopped-copy --checkpoint-interval 8 \
      --omit-frozen --require-check --export-adapter ./adapter --output ./result.json

The original host label was socket.gethostname().casefold().rstrip(".").
Supply that exact --host if it differs from the current default host label.
"""
import math
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")

import peft
import torch
import transformers

from forest_p.hf import causal_lm_loss, qv_lora
from forest_p.training import TrainingJob

# The CLI can import this recipe by absolute path from outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from benchmarks.qwen_cluster import _checkpoint_key, _digest, _tokens, _verify_end
    from benchmarks.qwen_queue_quality import _RECIPE, _TOKENS
    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
finally:
    sys.path.pop(0)


def _directory(key):
    value = os.environ.get(key)
    if not value or not Path(value).is_dir():
        raise ValueError(f"Set {key} to an existing local directory")
    return Path(value).resolve()


class _Qwen:
    """Keep data and measured counters local to one invocation of make_job."""

    def __init__(self):
        self.folder = _directory("FOREST_QWEN_MODEL")
        fixture = _directory("FOREST_QWEN_FIXTURE")
        seed = int(os.environ.get("FOREST_QWEN_SEED", "-1"))
        if not 0 <= seed < 2**31 - 3:
            raise ValueError("Set FOREST_QWEN_SEED to the original training seed")
        options = dict(local_files_only=True, trust_remote_code=False)
        self.config = transformers.AutoConfig.from_pretrained(self.folder, **options)
        tokenizer = transformers.AutoTokenizer.from_pretrained(self.folder, **options)
        self.data, self.valid = [encode(fixture / name, tokenizer, 64, self.config.vocab_size)
                                 for name in ("train.txt", "validation.txt")]
        settings = self.config.to_dict()
        settings.pop("_name_or_path", None)
        # Form the namespace before creating the base and adapter, just like
        # qwen_cluster._worker. Runtime parameter hashes never enter this key.
        self.contract = dict(model=self.config.model_type, config_sha256=_digest(settings), mode="single",
                             devices=["mps"], train_sha256=_tokens(self.data), validation_sha256=_tokens(self.valid),
                             steps=32, seed=seed, lr=1e-4, batch_size=2, max_length=64, lora_rank=8, alpha=16,
                             targets=["q_proj", "v_proj"], dtype="float32", transformers=transformers.__version__,
                             peft=peft.__version__)
        for name in self.contract.keys() & _RECIPE.keys():
            if self.contract[name] != _RECIPE[name]:
                raise ValueError(f"Different dev52 Qwen inputs or settings ({name})")
        self.calls = []

    def __call__(self):
        model = qv_lora(load_qwen_base(self.folder, self.config)).train()
        self.frozen = parameter_digest(model, False)
        self.initial = parameter_digest(model, True)
        self.trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if self.frozen != _RECIPE["frozen_sha256"] or self.trainable != _RECIPE["trainable_parameters"]:
            raise ValueError("Unexpected Qwen base or trainable partition")
        self.calls.clear()
        return model

    def batch(self, step, first, last, device):
        if not 0 <= step < 32 or not 0 <= first < last <= 2 or last - first != 1:
            raise ValueError("Unexpected Qwen batch slice")
        self.calls.append((step, first))
        indices = step * 2 + torch.arange(first, last)
        return {k: v[indices].to(device) for k, v in self.data.items()}

    def validate(self, model):
        device = next(model.parameters()).device
        total = count = 0
        for i in range(len(self.valid["input_ids"])):
            batch = {k: t[i:i + 1].to(device) for k, t in self.valid.items()}
            numerator, n = causal_lm_loss(model, batch)
            total += numerator.item()
            count += n.item()
        if count != 375 or not math.isfinite(total):
            raise ValueError("Invalid Qwen validation objective")
        self.validation_tokens = count
        return total / count

    def optimizer(self, model):
        with torch.no_grad():
            self.before = self.validate(model.eval())
        model.train()
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=self.contract["lr"], foreach=False, fused=False)


def make_job():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    recipe = _Qwen()
    return TrainingJob(recipe, recipe.optimizer, recipe.batch, causal_lm_loss, steps=32,
                       seed=recipe.contract["seed"], batch_size=2, microbatch_size=1,
                       normalization="tokens", frozen_base=True, dynamic=False, validate=recipe.validate)


def checkpoint_workload(job):
    if job.steps != 32:
        raise ValueError("The original Qwen study has a 32-step target")
    return _checkpoint_key(job.model_factory.contract)


def compare(result, job):
    recipe = job.model_factory
    report = result.report
    cursor = report["resumed_from_step"]
    history = [{k: row[k] for k in ("allocations", "loss", "valid_tokens")} for row in report["history"]]
    if (report["devices"] != ["mps"] or len(report["initial_topology"]) != 2
            or report["steps"] != 32 or report["optimizer_steps"] != 32
            or report["valid_tokens"] != 2978 or [r["valid_tokens"] for r in history] != _TOKENS
            or not math.isfinite(result.validation) or not result.validation < recipe.before):
        raise ValueError("Unexpected training counts, topology or validation loss")
    if recipe.calls != [(s, n) for s in range(cursor, 32) for n in range(2)]:
        raise ValueError("Missing, duplicate or reordered training rows")
    retired = sum(len(r["allocations"]) == 2 for r in history)
    if (report["retired_samples_by_rank"] != [retired] or report["samples_by_rank"] != [64 - retired]
            or not 0 < retired <= cursor):
        raise ValueError("Inconsistent allocation history")
    metrics = dict(adapter_sha256=parameter_digest(result.model, True),
                   frozen_sha256=parameter_digest(result.model, False), trajectory_sha256=_digest(history))
    contract = dict(recipe.contract, frozen_sha256=recipe.frozen, initial_adapter_sha256=recipe.initial)
    worker = dict(rank=0, resumed_from_step=cursor, samples=[2] * (32 - cursor),
                  starts=[0] * (32 - cursor), **metrics)
    _verify_end(contract, [worker], history, cursor=cursor)
    return dict(quality_ok=True, validation_tokens=recipe.validation_tokens, validation_before=recipe.before,
                adapter_parameters=recipe.trainable, executed_steps=32 - cursor, **metrics)
