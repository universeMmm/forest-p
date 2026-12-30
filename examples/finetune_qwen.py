"""Offline FP32 Qwen2 / Qwen2.5 short-text fine-tuning with PEFT Q/V rank-8 LoRA.

Provide a local Transformers directory with tokenizer and safetensors weights.
Train and validation files contain one document per nonempty UTF-8 line.
Truncate each document to max_length - 1 tokens and append EOS. Training
cycles through the rows in file order. Use small files that fit in memory.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

import torch

from forest_p.hf import causal_lm_loss, qv_lora
from forest_p.training import Checkpoints, TrainingJob


def load_qwen_base(folder, config):
    """Reject partial loads before randomly initialized tensors can be frozen."""
    from transformers import Qwen2ForCausalLM

    if config.model_type != "qwen2" or getattr(config, "quantization_config", None) is not None:
        raise ValueError("Expected an unquantized Qwen2 or Qwen2.5 model")
    if (Path(folder) / "adapter_config.json").is_file():
        raise ValueError("Use a clean Qwen2 base directory without adapter_config.json")
    model, loading = Qwen2ForCausalLM.from_pretrained(
        folder, config=config, local_files_only=True, use_safetensors=True, output_loading_info=True)
    problems = [key for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if loading.get(key)]
    if problems:
        raise ValueError(f"Incomplete or mismatched Qwen2 base weights ({', '.join(problems)})")
    return model.float()


def encode(path, tokenizer, max_length, vocab_size):
    texts = [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not texts:
        raise ValueError(f"No documents in {path}")
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer must specify an end-of-sequence token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = tokenizer(texts, truncation=True, max_length=max_length - 1, add_special_tokens=False)["input_ids"]
    if any(not row for row in ids):
        raise ValueError(f"A document in {path} tokenized to an empty sequence")
    width = max(map(len, ids)) + 1
    tokens = torch.tensor([row + [eos] + [pad] * (width - len(row) - 1) for row in ids])
    if tokens.min() < 0 or tokens.max() >= vocab_size:
        raise ValueError("Tokenizer produced an ID outside the model vocabulary")
    mask = torch.arange(width) <= torch.tensor(list(map(len, ids)))[:, None]
    return dict(input_ids=tokens, attention_mask=mask.long())


def parameter_digest(model, trainable):
    """Hash each distinct parameter once, copying bounded slices to the CPU."""
    digest = sha256()
    for name, p in model.named_parameters():
        if p.requires_grad == trainable:
            digest.update(json.dumps([name, str(p.dtype), list(p.shape)]).encode())
            for chunk in p.detach().reshape(-1).split(1024 * 1024):
                digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _local_launch(job, device):
    """One local rank. Only an automatic restart inspects the saved route."""
    from forest_p import select_device
    from forest_p.cluster import AutoDevices, launch

    fixed = None
    if device != "auto" or not job.checkpoints.resume:
        chosen = str(select_device(device))
        fixed = ("cuda:0" if chosen == "cuda" else chosen,)
    policy = AutoDevices(job.probe, job.steps, workload=job.checkpoints.workload, inline_single=True,
                         fixed_devices=fixed, probe_budget_seconds=0.)
    completed = []

    def worker(ctx):
        completed.append(job.run(ctx))

    # Do not need a listening port or an externally reachable rendezvous.
    with tempfile.TemporaryDirectory() as tmp:
        store = torch.distributed.FileStore(str(Path(tmp) / "store"), -1)
        try:
            membership = launch(worker, prefix="qwen", store=store, device_selection=policy)
        finally:
            del store
    result, = completed
    selection = membership.selection
    trials = selection["plan"]["completed_candidates"]
    if trials or (fixed is not None and selection["source"] != "manual"):
        raise ValueError("Unexpected single-device selection")
    cursor = result.report["resumed_from_step"]
    if fixed is None:
        if selection["source"] != "checkpoint" or selection["completed_steps"] != job.steps - cursor:
            raise ValueError("Automatic resume did not recover the saved training route")
    return result, dict(source=selection["source"], selection_seconds=selection["calibration_seconds"],
                        completed_steps=job.steps - cursor, probe_steps=trials * (policy.repeats + 1),
                        checkpoint_cursor_hint=selection.get("checkpoint_cursor_hint"))


def train(args):
    import peft
    import transformers

    if args.output.exists():
        raise ValueError("Use a new output directory")
    cluster = getattr(args, "cluster", False)
    full = getattr(args, "include_frozen", False)
    if (cluster or full) and not getattr(args, "checkpoint_dir", None):
        raise ValueError("--cluster and --include-frozen require --checkpoint-dir")
    if not args.model_dir.is_dir():
        raise ValueError("Specify an existing local model directory")
    if (args.model_dir / "adapter_config.json").is_file():
        raise ValueError("Use a clean Qwen2 base directory without adapter_config.json")
    if args.train.samefile(args.validation):
        raise ValueError("Use separate train and validation files")
    if args.max_length < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected max_length >= 2 and a finite positive learning rate")
    config = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    if config.model_type != "qwen2" or config.max_position_embeddings < args.max_length:
        raise ValueError("Expected a Qwen2 or Qwen2.5 model supporting the requested sequence length")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    data = encode(args.train, tokenizer, args.max_length, config.vocab_size)
    holdout = encode(args.validation, tokenizer, args.max_length, config.vocab_size)
    before = {}
    checkpoints = None
    if getattr(args, "checkpoint_dir", None) is not None:
        # Bind the cursor to the actual token IDs and order. The model
        # fingerprint is independently verified when loading the snapshot.
        recipe = dict(version=1, model=config.to_dict(), lr=args.lr, max_length=args.max_length,
                      transformers=transformers.__version__, peft=peft.__version__, rank=8, alpha=16)
        if cluster:
            recipe["launcher"] = "local-single-v1"
        if full:
            recipe["include_frozen"] = True
        key = sha256(json.dumps(recipe, sort_keys=True, default=str).encode())
        for dataset in (data, holdout):
            for name, t in sorted(dataset.items()):
                key.update(json.dumps([name, list(t.shape), str(t.dtype)]).encode())
                key.update(t.contiguous().numpy().tobytes())
        checkpoints = Checkpoints(args.checkpoint_dir, key.hexdigest(), interval=args.checkpoint_interval,
                                  resume=args.resume, omit_frozen=not full)
    elif getattr(args, "resume", False):
        raise ValueError("--resume requires --checkpoint-dir")

    def base():
        return load_qwen_base(args.model_dir, config)

    def batch(step, start, stop, device):
        index = (step * args.batch_size + torch.arange(start, stop)) % len(data["input_ids"])
        return {name: t[index].to(device) for name, t in data.items()}

    @torch.no_grad()
    def evaluate(model):
        device = next(model.parameters()).device
        total = count = 0
        for start in range(0, len(holdout["input_ids"]), args.microbatch_size):
            sample = {name: t[start:start + args.microbatch_size].to(device) for name, t in holdout.items()}
            numerator, n = causal_lm_loss(model, sample)
            total += numerator.item()
            count += n.item()
        if not math.isfinite(total):
            raise ValueError("Non-finite validation loss")
        return total / count

    def optimizer(model):
        before["base"] = parameter_digest(model, False)
        before["adapter"] = parameter_digest(model, True)
        before["validation"] = evaluate(model.eval())
        model.train()
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, foreach=False, fused=False)

    job = TrainingJob(lambda: qv_lora(base()).train(), optimizer, batch, causal_lm_loss,
                      steps=args.steps, batch_size=args.batch_size, microbatch_size=args.microbatch_size,
                      normalization="tokens", validate=evaluate, seed=args.seed,
                      frozen_base=checkpoints is not None, checkpoints=checkpoints)
    if cluster:
        result, route = _local_launch(job, args.device)
    else:
        result = job.run(device=args.device)
    device = next(result.model.parameters()).device
    if parameter_digest(result.model, False) != before["base"]:
        raise ValueError("Frozen base parameters changed during training")
    adapter_digest = parameter_digest(result.model, True)
    if adapter_digest == before["adapter"]:
        raise ValueError("Training did not change any adapter parameters")
    report = dict(model=config.model_type, layers=config.num_hidden_layers, device=str(device),
                  torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
                  rank=8, alpha=16, targets=["q_proj", "v_proj"], seed=args.seed, lr=args.lr,
                  batch_size=args.batch_size, microbatch_size=args.microbatch_size, max_length=args.max_length,
                  trainable_parameters=sum(p.numel() for p in result.model.parameters() if p.requires_grad),
                  frozen_sha256=before["base"], frozen_verified=True, adapter_sha256=adapter_digest,
                  valid_tokens=result.report["valid_tokens"], optimizer_steps=result.report["optimizer_steps"],
                  training_losses=[row["loss"] for row in result.report["history"]],
                  validation_tokens=int(holdout["attention_mask"][:, 1:].sum()),
                  validation_before=before["validation"], validation_after=result.validation)
    if checkpoints:
        report.update(resumed_from_step=result.report["resumed_from_step"],
                      omit_frozen=checkpoints.omit_frozen,
                      checkpoint_bytes=(checkpoints.folder / result.report["checkpoint"]).stat().st_size)
    if cluster:
        report["route"] = route
    sample = {key: t[:1].to(device) for key, t in holdout.items()}
    with torch.no_grad():
        expected = result.model.eval()(**sample, use_cache=False).logits.cpu()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "result"
        result.model.save_pretrained(stage / "adapter", safe_serialization=True, save_embedding_layers=False)
        del result
        # Load a fresh local base and verify both the adapter and held-out predictions.
        restored = peft.PeftModel.from_pretrained(
            base(), stage / "adapter", local_files_only=True, is_trainable=True
        ).to(device).eval()
        if parameter_digest(restored, True) != adapter_digest or parameter_digest(restored, False) != before["base"]:
            raise ValueError("Reloaded parameters differ from the training result")
        with torch.no_grad():
            actual = restored(**sample, use_cache=False).logits.cpu()
        torch.testing.assert_close(actual, expected)
        report["reload_max_logit_difference"] = (actual - expected).abs().max().item()
        report["validation_reloaded"] = evaluate(restored)
        if not math.isclose(report["validation_reloaded"], report["validation_after"], rel_tol=1.e-5, abs_tol=1.e-6):
            raise ValueError("Validation changed after adapter reload")
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=737)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.e-4)
    parser.add_argument("--checkpoint-dir", type=Path, help="Save training state. Omit frozen weights by default.")
    parser.add_argument("--cluster", action="store_true",
                        help="Use a single local cluster rank. With --resume --device auto reuse its saved device.")
    parser.add_argument("--include-frozen", action="store_true",
                        help="Also save frozen parameters for comparison. Each generation can take several GB.")
    parser.add_argument("--checkpoint-interval", type=int, default=10, help="Save every N batches and at completion.")
    parser.add_argument("--resume", action="store_true", help="Continue up to --steps total batches.")
    print(json.dumps(train(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
