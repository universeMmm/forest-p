"""用变长合成序列训练两层因果 Transformer，并与 CPU 整批训练核对。"""

from functools import partial
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forest_p.training import TrainingJob


WIDTH, HEADS, LAYERS = 128, 4, 2
VOCAB, MAX_LENGTH = 128, 256
LR, MOMENTUM = .02, .9


def _cycle(steps, lengths, batch_size):
    if type(steps) is not int or steps < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("steps and batch_size must be positive integers")
    if (not isinstance(lengths, (list, tuple)) or not lengths
            or any(type(n) is not int or not 2 <= n <= MAX_LENGTH for n in lengths)):
        raise ValueError("lengths must contain integer input widths from 2 to 256")
    return tuple(lengths)


def token_counts(*, steps, lengths, batch_size):
    """按全局行号计算每步的有效目标数，离线核对报告时无需加载 PyTorch。"""
    cycle = _cycle(steps, lengths, batch_size)
    counts = []
    for step in range(steps):
        width = cycle[step % len(cycle)]
        counts.append(sum(width - (row + step) % min(7, width) for row in range(batch_size)))
    return counts


def build_model():
    import torch
    from torch import nn

    fp32 = dict(device="cpu", dtype=torch.float32)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(WIDTH, **fp32)
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False, **fp32)
            self.projection = nn.Linear(WIDTH, WIDTH, bias=False, **fp32)
            self.mlp = nn.Sequential(
                nn.LayerNorm(WIDTH, **fp32), nn.Linear(WIDTH, 4 * WIDTH, **fp32),
                nn.GELU(), nn.Linear(4 * WIDTH, WIDTH, **fp32),
            )

        def forward(self, x):
            batch, width, _ = x.shape
            qkv = self.qkv(self.norm(x)).view(batch, width, 3, HEADS, WIDTH // HEADS)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.projection(y.transpose(1, 2).reshape_as(x))
            return x + self.mlp(x)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Embedding(VOCAB, WIDTH, **fp32)
            self.positions = nn.Parameter(torch.zeros(MAX_LENGTH, WIDTH, **fp32))
            self.blocks = nn.Sequential(*(Block() for _ in range(LAYERS)))
            self.output = nn.Sequential(nn.LayerNorm(WIDTH, **fp32), nn.Linear(WIDTH, VOCAB, **fp32))

        def forward(self, ids):
            x = self.tokens(ids) + self.positions[:ids.size(1)]
            return self.output(self.blocks(x))

    return Decoder()


def optimizer(model):
    import torch

    return torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)


def batch(step, start, stop, device, *, lengths):
    import torch

    # 行号决定词序列的起点和步幅，切片或重放都不依赖随机数状态。
    width = lengths[step % len(lengths)]
    rows = torch.arange(start, stop, device="cpu")[:, None]
    positions = torch.arange(width + 1, device="cpu")[None, :]
    tokens = 1 + (17 * step + 13 * rows + (1 + rows % 3) * positions) % (VOCAB - 1)
    # 只在右侧补齐。因果注意力保证有效位置看不到右侧的补齐词。
    sizes = width - (rows + step) % min(7, width)
    padding = positions[:, :-1] >= sizes
    inputs = tokens[:, :-1].masked_fill(padding, 0)
    targets = tokens[:, 1:].masked_fill(padding, -100)
    return inputs.to(device), targets.to(device), int(sizes.sum())


def loss(model, data):
    from torch.nn.functional import cross_entropy

    inputs, targets, count = data
    total = cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum")
    return total, count


def validation_batch(device):
    return batch(-1, 0, 7, device, lengths=(64,))


def validate(model):
    total, count = loss(model, validation_batch(next(model.parameters()).device))
    return (total / count).item()


def make_job(*, steps, lengths, batch_size) -> "TrainingJob":
    from forest_p.training import TrainingJob

    cycle = _cycle(steps, lengths, batch_size)
    microbatch = min(16, (2 * batch_size + 1) // 3)
    return TrainingJob(build_model, optimizer, partial(batch, lengths=cycle), loss, validate=validate,
                       steps=steps, batch_size=batch_size, microbatch_size=microbatch,
                       normalization="tokens", dynamic=False, seed=48001)


def compare(result, job: "TrainingJob") -> dict:
    import torch
    from forest_p.validation import check_training

    def full_loss(model, data):
        # 独立筛选整批目标，避免沿用微批传回的计数和归一化结果。
        inputs, targets, _ = data
        valid = targets.ne(-100)
        mean = torch.nn.functional.cross_entropy(model(inputs)[valid], targets[valid])
        return mean, int(valid.sum())

    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        reference = build_model().train()
        opt = torch.optim.SGD(reference.parameters(), lr=LR, momentum=MOMENTUM)
        losses, counts = [], []
        for step in range(job.steps):
            opt.zero_grad(set_to_none=True)
            mean, count = full_loss(reference, job.batch(step, 0, job.batch_size, "cpu"))
            losses.append(mean.item())
            counts.append(count)
            mean.backward()
            opt.step()
        with torch.no_grad():
            validation, _ = full_loss(reference.eval(), validation_batch("cpu"))
        return check_training(result, reference_model=reference, reference_optimizer=opt,
                              losses=losses, valid_tokens=counts, validation=validation.item(),
                              atol=2.e-4, rtol=0.)


if __name__ == "__main__":
    job = make_job(steps=4, lengths=(8, 16, 12), batch_size=5)
    result = job.run(device="cpu")
    print(json.dumps(compare(result, job), allow_nan=False))
