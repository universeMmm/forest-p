"""Offline smoke test. Replace the tiny random model and token rows for a real task."""
import torch

from forest_p.hf import TokenBatches, causal_lm_loss, classification_loss, qv_lora
from forest_p.training import TrainingJob
from forest_p.validation import check_training


MODEL = "bert"
BATCH_SIZE = 5
LENGTHS = (8, 5, 1, 4, 7, 6, 9, 12, 4, 3, 9, 8, 16, 5, 7, 6, 3, 8)
SEED = 5417


def base_model():
    import transformers as hf

    common = dict(vocab_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager")
    if MODEL == "gpt2":
        config = hf.GPT2Config(n_positions=16, n_embd=32, n_layer=1, n_head=4, attn_pdrop=0.,
                               resid_pdrop=0., embd_pdrop=0., use_cache=False, **common)
        return hf.GPT2LMHeadModel(config)
    common.update(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1,
                  max_position_embeddings=16)
    if MODEL == "bert":
        config = hf.BertConfig(num_labels=2, attention_probs_dropout_prob=0., hidden_dropout_prob=0., **common)
        return hf.BertForSequenceClassification(config)
    config = hf.Qwen2Config(num_key_value_heads=2, use_cache=False, **common)
    return hf.Qwen2ForCausalLM(config)


def model():
    net = base_model().float().train()
    return qv_lora(net, rank=8, alpha=16) if MODEL == "qwen2-lora" else net


def optimizer(net):
    return torch.optim.SGD((p for p in net.parameters() if p.requires_grad), lr=.01, momentum=.9)


def row(index, length):
    tokens = [3 + (index * 7 + offset) % 29 for offset in range(length)]
    # Batch two deliberately has no targets. It must not advance momentum.
    ignore = BATCH_SIZE <= index < 2 * BATCH_SIZE
    if MODEL == "bert":
        labels = -100 if ignore else index % 2
    else:
        labels = [-100 if ignore or j < 2 else token for j, token in enumerate(tokens)]
    return dict(input_ids=tokens, labels=labels)


def make_job():
    rows = [row(i, length) for i, length in enumerate(LENGTHS)]
    classify = MODEL == "bert"
    batches = TokenBatches(rows, LENGTHS, batch_size=BATCH_SIZE, pad_token_id=0, pad_to_multiple_of=4,
                           task="classification" if classify else "causal_lm")
    return TrainingJob(model, optimizer, batches, classification_loss if classify else causal_lm_loss,
                       steps=batches.steps, seed=SEED, batch_size=BATCH_SIZE,
                       microbatch_size=2, normalization="tokens", validate=validate, dynamic=False,
                       frozen_base=MODEL == "qwen2-lora")


def workload_revision(job):
    # Change this revision when using external token values or a new base.
    return f"synthetic-v1-{MODEL}-{job.batch.plan_sha256}"


def validate(net):
    sample = row(100, 8)
    data = {name: torch.tensor([value], device=next(net.parameters()).device) for name, value in sample.items()}
    return net(**data).loss.item()


def full_batch(step):
    # Independently assemble actual rows only. HF performs the causal shift.
    first = BATCH_SIZE * step
    rows = [row(i, LENGTHS[i]) for i in range(first, min(first+BATCH_SIZE, len(LENGTHS)))]
    size = max(len(r["input_ids"]) for r in rows)
    ids = torch.zeros(len(rows), size, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    for i, record in enumerate(rows):
        width = len(record["input_ids"])
        ids[i, :width] = torch.tensor(record["input_ids"])
        if MODEL != "bert":
            labels[i, :width] = torch.tensor(record["labels"])
    if MODEL == "bert":
        labels = torch.tensor([r["labels"] for r in rows])
    targets = labels if MODEL == "bert" else labels[:, 1:]
    return dict(input_ids=ids, attention_mask=ids.ne(0).long(), labels=labels), int(targets.ne(-100).sum())


def compare(result, job):
    # This second, CPU-only training loop is for checking a small integration.
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        net = model()
        opt = optimizer(net)
        losses, counts = [], []
        for step in range(job.steps):
            data, count = full_batch(step)
            counts.append(count)
            if count == 0:
                losses.append(None)
                continue
            opt.zero_grad(set_to_none=True)
            loss = net(**data).loss
            losses.append(loss.item())
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = validate(net.eval())
        return check_training(result, reference_model=net, reference_optimizer=opt, losses=losses,
                              valid_tokens=counts, validation=score, atol=2.e-4, rtol=0.)


if __name__ == "__main__":
    import json

    job = make_job()
    result = job.run(device="cpu")
    print(json.dumps(compare(result, job), allow_nan=False))
