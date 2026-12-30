"""Edit this file, then run forest-p train with a fresh checkpoint directory."""

import torch
from torch import nn

from forest_p.training import TrainingJob
from forest_p.validation import check_training


def model():
    return nn.Linear(2, 1)


def optimizer(net):
    return torch.optim.SGD(net.parameters(), lr=0.03, momentum=0.5)


def batch(step, start, stop, device):
    # Read the same rows for each global step, regardless of microbatch size.
    t = torch.arange(start, stop, dtype=torch.float32, device=device) + step
    x = torch.stack([t.sin(), t.cos()], dim=1)
    return x, (x[:, :1] - 2 * x[:, 1:])


def loss(net, data):
    x, y = data
    return nn.functional.mse_loss(net(x), y)


def validate(net):
    return loss(net, batch(100, 0, 7, next(net.parameters()).device)).item()


def make_job():
    return TrainingJob(model, optimizer, batch, loss, validate=validate,
                       steps=4, batch_size=7, microbatch_size=3, seed=17)


def compare(result, job):
    # Optional independent full-batch reference. Adapt it with your task.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(job.seed)
        net = model()
        opt = optimizer(net)
        losses = []
        for step in range(job.steps):
            x, y = batch(step, 0, job.batch_size, "cpu")
            opt.zero_grad(set_to_none=True)
            value = (net(x) - y).square().mean()
            losses.append(value.item())
            value.backward()
            opt.step()
        with torch.no_grad():
            score = validate(net.eval())
    return check_training(result, reference_model=net, reference_optimizer=opt,
                          losses=losses, validation=score)

