"""用过去 8 个采样点预测接下来 2 个点，核对微批训练与整批训练。"""

import json
import math

import torch
from torch import nn

from forest_p.training import TrainingJob
from forest_p.validation import check_training


PAST, FUTURE = 8, 2
BATCH_SIZE = 7
LR, MOMENTUM = 0.02, 0.5


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        fp32 = dict(device="cpu", dtype=torch.float32)
        self.input_layer = nn.Linear(2, 8, **fp32)
        layer = nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, dropout=0., activation="gelu",
            batch_first=True, **fp32,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.readout = nn.Linear(8, FUTURE, **fp32)

    def forward(self, inputs):
        encoded = self.encoder(self.input_layer(inputs))
        return self.readout(encoded[:, -1])


def series(step):
    # 用步号生成整批，切分方式不会改变样本。第 -1 批只用于验证。
    rng = torch.Generator(device="cpu").manual_seed(7200 + step)
    params = torch.rand(BATCH_SIZE, 2, generator=rng, device="cpu", dtype=torch.float32)
    phase = 2 * math.pi * params[:, :1]
    frequency = 0.15 + 0.25 * params[:, 1:]
    t = torch.arange(PAST + FUTURE, device="cpu", dtype=torch.float32)
    signal = torch.sin(phase + frequency * t)
    position = (t[:PAST] / (PAST - 1)).expand(BATCH_SIZE, -1)
    inputs = torch.stack((signal[:, :PAST], position), dim=-1)
    return inputs, signal[:, PAST:]


def batch(step, start, stop, device):
    inputs, targets = series(step)
    return inputs[start:stop].to(device), targets[start:stop].to(device)


def optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)


def loss(model, data):
    inputs, targets = data
    return nn.functional.mse_loss(model(inputs), targets)


def validate(model):
    # TrainingJob 在 eval 和 no_grad 下调用此函数。
    inputs, targets = batch(-1, 0, BATCH_SIZE, next(model.parameters()).device)
    return nn.functional.l1_loss(model(inputs), targets).item()


def make_job() -> TrainingJob:
    # 每步 7 个样本分为 3、3、1，最后一个微批也按样本数加权。
    return TrainingJob(Forecaster, optimizer, batch, loss, validate=validate, seed=4417,
                       steps=4, batch_size=BATCH_SIZE, microbatch_size=3)


def compare(result, job: TrainingJob) -> dict:
    # 独立初始化模型和优化器，按整批更新，不读取训练结果中的权重。
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        reference = Forecaster().train()
        opt = torch.optim.SGD(reference.parameters(), lr=LR, momentum=MOMENTUM)
        torch.default_generator.manual_seed(job.seed + 1)
        losses = []
        for step in range(job.steps):
            inputs, targets = series(step)
            opt.zero_grad(set_to_none=True)
            mse = (reference(inputs) - targets).square().mean()
            losses.append(mse.item())
            mse.backward()
            opt.step()
        reference.eval()
        with torch.no_grad():
            inputs, targets = series(-1)
            mae = (reference(inputs) - targets).abs().mean().item()
        return check_training(result, reference_model=reference, reference_optimizer=opt,
                              losses=losses, validation=mae)


if __name__ == "__main__":
    job = make_job()
    print(json.dumps(compare(job.run(device="cpu"), job), allow_nan=False))
