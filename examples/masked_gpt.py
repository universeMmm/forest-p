"""用随机初始化的 GPT-2 对照整批与微批训练，所有数据在本地生成。"""

import json

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from forest_p.hf import causal_lm_loss
from forest_p.training import TrainingJob
from forest_p.validation import check_training


BATCH_SIZE = 5
WIDTH = 12
VOCAB = 64


def build_model():
    config = GPT2Config(
        vocab_size=VOCAB, n_positions=WIDTH, n_embd=32, n_layer=1, n_head=2,
        attn_pdrop=0., embd_pdrop=0., resid_pdrop=0., use_cache=False,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    return GPT2LMHeadModel(config).float().train()


def build_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)


def batch(step, start, stop, device):
    # 先按步生成完整输入，再按全局行号切片，保证分片和整批读到相同数据。
    rng = torch.Generator().manual_seed(7300 + step)
    tokens = torch.randint(3, VOCAB, (BATCH_SIZE, WIDTH), generator=rng)
    positions = torch.arange(WIDTH)
    lengths = torch.tensor([12, 10, 8, 7, 6 - step % 4])
    prompts = torch.tensor([3, 0, 4, 2, 1])
    keep = positions < lengths[:, None]
    tokens.masked_fill_(~keep, 0)
    # 提示词只提供上下文，右侧补齐位置交给 attention_mask 排除。
    labels = tokens.masked_fill(positions < prompts[:, None], -100)
    data = dict(input_ids=tokens, attention_mask=keep.long(), labels=labels)
    return {name: value[start:stop].to(device) for name, value in data.items()}


def validate(model):
    data = batch(-1, 0, BATCH_SIZE, next(model.parameters()).device)
    total, count = causal_lm_loss(model, data)
    return (total / count).item()


def make_job() -> TrainingJob:
    # 首步三个微批分别有 18、9、5 个有效目标，尾批只有一行。
    return TrainingJob(build_model, build_optimizer, batch, causal_lm_loss,
                       steps=4, seed=902, batch_size=BATCH_SIZE, microbatch_size=2,
                       normalization="tokens", validate=validate)


def full_loss(model, data):
    # 整批参考直接提取可预测的下一个词，不调用训练作业的损失函数。
    mask = data["attention_mask"]
    logits = model(input_ids=data["input_ids"], attention_mask=mask).logits
    targets = data["labels"][:, 1:]
    valid = mask[:, 1:].bool() & targets.ne(-100)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1][valid], targets[valid])
    return loss, int(valid.sum())


def compare(result, job) -> dict:
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        reference = job.model_factory()
        optimizer = job.optimizer_factory(reference)
        losses, counts = [], []
        for step in range(job.steps):
            optimizer.zero_grad(set_to_none=True)
            loss, count = full_loss(reference, job.batch(step, 0, job.batch_size, "cpu"))
            losses.append(loss.item())
            counts.append(count)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation, _ = full_loss(reference.eval(), job.batch(-1, 0, job.batch_size, "cpu"))
        return check_training(result, reference_model=reference, reference_optimizer=optimizer,
                              losses=losses, valid_tokens=counts, validation=validation.item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    job = make_job()
    result = job.run(device="cpu")
    summary = compare(result, job)
    summary.update(valid_tokens=result.report["valid_tokens"],
                   valid_tokens_by_step=[row["valid_tokens"] for row in result.report["history"]])
    print(json.dumps(summary, allow_nan=False))
