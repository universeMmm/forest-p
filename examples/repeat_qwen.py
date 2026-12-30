"""Train independent Q/V rank-8 adapters on one device from one local Qwen2/2.5 base.

Use forest-p[lora] and an unquantized Transformers directory with safetensors
and a tokenizer. With --reuse-base allow memory for a template plus one active model.
Each seed starts a new job on the same UTF-8 documents in the same order.
The output contains report.json and one PEFT directory per seed.
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from forest_p.hf import QwenLoRAFactory, _publish_adapter, causal_lm_loss, export_qv_adapter
from forest_p.training import TrainingJob

if __package__:
    from .finetune_qwen import encode, parameter_digest
else:
    from finetune_qwen import encode, parameter_digest


def train_one(args, factory, data, holdout, seed, stage, expected_base):
    before = {}

    def batch(step, start, stop, device):
        rows = (step * args.batch_size + torch.arange(start, stop)) % len(data["input_ids"])
        return {name: t[rows].to(device) for name, t in data.items()}

    @torch.no_grad()
    def evaluate(model):
        device = next(model.parameters()).device
        total = count = 0
        for start in range(0, len(holdout["input_ids"]), args.microbatch_size):
            sample = {name: t[start:start + args.microbatch_size].to(device) for name, t in holdout.items()}
            numerator, n = causal_lm_loss(model, sample)
            total += numerator.item()
            count += n.item()
        if not count or not math.isfinite(total):
            raise ValueError("Missing or non-finite validation loss")
        return total / count

    def optimizer(model):
        before["base"] = parameter_digest(model, False)
        if expected_base is not None and before["base"] != expected_base:
            raise ValueError("Frozen base parameters differ between jobs")
        before["adapter"] = parameter_digest(model, True)
        before["validation"] = evaluate(model.eval())
        model.train()
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, foreach=False, fused=False)

    job = TrainingJob(factory, optimizer, batch, causal_lm_loss, steps=args.steps, seed=seed,
                      batch_size=args.batch_size, microbatch_size=args.microbatch_size,
                      normalization="tokens", frozen_base=True, validate=evaluate)
    result = job.run(device=args.device)
    if parameter_digest(result.model, False) != before["base"]:
        raise ValueError("Frozen base parameters changed during training")
    adapter_digest = parameter_digest(result.model, True)
    if adapter_digest == before["adapter"]:
        raise ValueError("Training did not change any adapter parameters")
    folder = f"seed-{seed}"
    exported = export_qv_adapter(result.model, stage / folder)
    return dict(seed=seed, device=str(next(result.model.parameters()).device),
                frozen_sha256=before["base"], frozen_verified=True,
                initial_adapter_sha256=before["adapter"], adapter_sha256=adapter_digest,
                optimizer_steps=result.report["optimizer_steps"], valid_tokens=result.report["valid_tokens"],
                training_losses=[r["loss"] for r in result.report["history"]],
                validation_before=before["validation"], validation_after=result.validation,
                adapter_dir=folder, export=exported)


def train(args):
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Supply at least two distinct seeds without duplicates")
    if any(not 0 <= seed < 1 << 64 for seed in args.seeds):
        raise ValueError("Seeds must be unsigned 64-bit integers")
    if len({seed & 0xffffffff for seed in args.seeds}) != len(args.seeds):
        raise ValueError("Choose different low 32 bits for CPU adapter initialization")
    if args.train.samefile(args.validation):
        raise ValueError("Use separate train and validation files")
    if args.max_length < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected max_length >= 2 and a finite positive learning rate")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "results"
        runs = []
        with QwenLoRAFactory(args.model_dir, rank=8, alpha=16, cache_base=args.reuse_base) as factory:
            config = factory.config
            if args.max_length > config.max_position_embeddings:
                raise ValueError("Requested sequence length exceeds model capacity")
            tokenizer = factory.tokenizer()
            data = encode(args.train, tokenizer, args.max_length, config.vocab_size)
            holdout = encode(args.validation, tokenizer, args.max_length, config.vocab_size)
            for seed in args.seeds:
                base = runs[0]["frozen_sha256"] if runs else None
                runs.append(train_one(args, factory, data, holdout, seed, stage, base))
                # Keep only the report. Release cyclic model references before the next replica.
                gc.collect()
            report = dict(model=config.model_type, rank=8, alpha=16, targets=["q_proj", "v_proj"],
                          reuse_base=args.reuse_base,
                          steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                          microbatch_size=args.microbatch_size, max_length=args.max_length,
                          validation_tokens=int(holdout["attention_mask"][:, 1:].sum()),
                          base_loads=factory.base_loads, tokenizer_loads=factory.tokenizer_loads, runs=runs)
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        # Publish the complete series with the same no-replace guarantee as each adapter.
        _publish_adapter(stage, args.output)
    return report


def parse_args(argv=None):
    data = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for all adapters and the report.")
    parser.add_argument("--train", type=Path, default=data / "forest-train.txt")
    parser.add_argument("--validation", type=Path, default=data / "forest-valid.txt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reuse-base", action="store_true", help="Copy a private FP32 CPU base instead of reloading.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[737, 738], help="Two or more distinct seeds.")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.e-4)
    return parser.parse_args(argv)


def main(argv=None):
    print(json.dumps(train(parse_args(argv)), allow_nan=False))


if __name__ == "__main__":
    main()
