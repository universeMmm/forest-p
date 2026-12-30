"""Offline TrainingJob example with synthetic token IDs and optional local weights.

python examples/train_hf.py --model bert
python examples/train_hf.py --model gpt2
python examples/train_hf.py --model qwen2 --lora --save-adapter .training/qv-example
python examples/train_hf.py --model llama
python examples/train_hf.py --model deepseek_v3

The default models have tiny random configurations. Pass --pretrained-local
with an existing Transformers model directory to exercise local weights.
Replace batch() with your own indexed, tokenized data for actual fine-tuning.
DeepSeek V2/V3 require native Transformers support. The example measures
next-token cross entropy only, without auxiliary expert-balancing losses.
"""
import argparse
from functools import partial
import json
from pathlib import Path

import torch

from forest_p.hf import causal_lm_loss, classification_loss, qv_lora
from forest_p.training import TrainingJob


SEED = 737
BATCH_SIZE = 5
MODEL_CLASSES = {
    "bert": "BertForSequenceClassification",
    "gpt2": "GPT2LMHeadModel",
    "qwen2": "Qwen2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "deepseek_v2": "DeepseekV2ForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
}


def make_model(kind, pretrained_local=None, lora=False):
    """Return a fresh FP32 model. All resources are local."""
    try:
        import transformers
    except ModuleNotFoundError as exc:
        if exc.name == "transformers":
            raise ImportError("Install forest-p[hf] to run the Transformers example") from exc
        raise

    model_type = getattr(transformers, MODEL_CLASSES[kind], None)
    if model_type is None:
        raise ImportError(f"Transformers {transformers.__version__} lacks a built-in {MODEL_CLASSES[kind]}")
    if pretrained_local is not None:
        if not Path(pretrained_local).is_dir():
            raise ValueError("--pretrained-local requires a local model directory")
        config = transformers.AutoConfig.from_pretrained(pretrained_local, local_files_only=True, trust_remote_code=False)
        if config.model_type != kind or config.vocab_size < 16 or config.max_position_embeddings < 8:
            raise ValueError("Expected a matching local model with at least 16 tokens and 8 positions")
        model = model_type.from_pretrained(pretrained_local, config=config, local_files_only=True)
    else:
        options = dict(vocab_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        if kind == "gpt2":
            options.update(n_positions=16, n_embd=32, n_layer=1, n_head=4,
                           attn_pdrop=0., resid_pdrop=0., embd_pdrop=0.)
        else:
            options.update(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64)
            if kind == "bert":
                options.update(hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
            else:
                options.update(num_key_value_heads=2, max_position_embeddings=16, tie_word_embeddings=kind != "qwen2")
            if kind.startswith("deepseek"):
                options.update(num_key_value_heads=4, q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4,
                               qk_nope_head_dim=4, v_head_dim=8, first_k_dense_replace=0, n_routed_experts=4,
                               n_shared_experts=1, num_experts_per_tok=2, topk_group=1, n_group=1,
                               moe_intermediate_size=16)
        model = model_type(model_type.config_class(**options))
    model = model.float().train()
    return qv_lora(model) if lora else model


def batch(step, start, stop, device, *, classifier):
    lengths = torch.tensor([8, 5, 1, 3, 7])[start:stop]
    mask = torch.arange(8)[None, :] < lengths[:, None]
    ids = (torch.arange(start * 8, stop * 8).reshape(-1, 8) + step) % 15 + 1
    inputs = dict(input_ids=ids.masked_fill(~mask, 0), attention_mask=mask.long())
    if classifier:
        inputs["labels"] = (torch.arange(start, stop) + step) % 2
    return {name: value.to(device) for name, value in inputs.items()}


def optimizer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=.001, foreach=False, fused=False)


def validate(model, *, classifier):
    inputs = batch(-1, 0, BATCH_SIZE, next(model.parameters()).device, classifier=classifier)
    loss = classification_loss if classifier else causal_lm_loss
    total, count = loss(model, inputs)
    return (total / count).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_CLASSES, default="qwen2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--pretrained-local", type=Path)
    parser.add_argument("--lora", action="store_true", help="Train only Qwen2 Q/V rank-8 adapters.")
    parser.add_argument("--save-adapter", type=Path, help="New PEFT output directory. Also verify reloading.")
    args = parser.parse_args()
    if args.lora and args.model != "qwen2":
        parser.error("--lora requires --model qwen2")
    if args.save_adapter and (not args.lora or args.save_adapter.exists()):
        parser.error("--save-adapter requires --lora and a new output directory")

    classifier = args.model == "bert"
    job = TrainingJob(
        partial(make_model, args.model, args.pretrained_local, args.lora), optimizer,
        partial(batch, classifier=classifier), classification_loss if classifier else causal_lm_loss,
        steps=args.steps, batch_size=BATCH_SIZE, microbatch_size=2, normalization="tokens",
        seed=SEED, validate=partial(validate, classifier=classifier),
    )
    result = job.run(device=args.device)
    device = next(result.model.parameters()).device
    summary = dict(model=args.model, local_weights=args.pretrained_local is not None, device=str(device),
                   optimizer_steps=result.report["optimizer_steps"], valid_targets=result.report["valid_tokens"],
                   trainable_parameters=sum(p.numel() for p in result.model.parameters() if p.requires_grad),
                   validation_loss=result.validation)
    if args.save_adapter:
        from peft import PeftModel

        inputs = batch(-1, 0, 1, device, classifier=False)
        with torch.no_grad():
            expected = result.model.eval()(**inputs, use_cache=False).logits.cpu()
        args.save_adapter.mkdir(parents=True, exist_ok=False)
        result.model.save_pretrained(args.save_adapter, safe_serialization=True, save_embedding_layers=False)
        del result
        # Rebuild exactly the initial base, even for randomly initialized weights.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(SEED)
            base = make_model(args.model, args.pretrained_local)
        restored = PeftModel.from_pretrained(base, args.save_adapter, local_files_only=True).to(device).eval()
        with torch.no_grad():
            actual = restored(**inputs, use_cache=False).logits.cpu()
        torch.testing.assert_close(actual, expected)
        summary["adapter_reload_max_logit_difference"] = (expected - actual).abs().max().item()
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
