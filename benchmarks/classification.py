"""Train a linear classifier and residual MLP on the same reproducible classification task."""

import argparse
import copy
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from forest_p import backend_info, residual_rms_norm, select_device


FEATURES = 16
CLASSES = 4
TRAIN_SIZE = 768
VALID_SIZE = 256
BATCH = 64


def dataset(seed, *, train_size=TRAIN_SIZE, valid_size=VALID_SIZE):
    """Multiclass linear teacher with independent Gaussian label noise before argmax."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(train_size + valid_size, FEATURES, generator=rng)
    teacher = torch.randn(FEATURES, CLASSES, generator=rng)
    noise = torch.randn(len(x), CLASSES, generator=rng)
    labels = (x @ teacher + 0.15 * noise).argmax(-1)
    shuffled = torch.randperm(len(x), generator=rng)
    return x[shuffled], labels[shuffled]


class ResidualMLP(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.input = nn.Linear(FEATURES, width)
        self.hidden = nn.Linear(width, width)
        self.weight = nn.Parameter(torch.ones(width))
        self.classifier = nn.Linear(width, CLASSES)
        self.enabled = False

    def forward(self, x):
        skip = self.input(x)
        update = F.gelu(self.hidden(skip))
        normalized, summed = residual_rms_norm(update, skip, self.weight, eps=1e-5, enabled=self.enabled)
        return self.classifier(normalized + 0.1 * summed)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(-1) == y).float().mean().item()
    if not math.isfinite(loss):
        raise RuntimeError("Classifier produced a non-finite loss")
    return {"loss": loss, "accuracy": accuracy}


def run(model_name, x, y, *, device="auto", seed, epochs):
    if model_name not in ("linear", "mlp") or epochs < 1:
        raise ValueError("Expected model linear or mlp and at least one epoch")
    device = select_device(device)
    info = backend_info(device)
    if not info["available"]:
        raise RuntimeError(f"Unavailable device {device}: {info['reason']}")
    x, y = x.to(device), y.to(device)
    torch.manual_seed(seed)
    base = (nn.Linear(FEATURES, CLASSES) if model_name == "linear" else ResidualMLP()).to(device)
    initial = nn.utils.parameters_to_vector(base.parameters()).detach()
    runs, weights = {}, []
    for enabled in (False, True):
        model = copy.deepcopy(base)
        if model_name == "mlp":
            model.enabled = enabled
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        random_order = torch.Generator().manual_seed(seed + 1)
        initial_loss = evaluate(model, x[:TRAIN_SIZE], y[:TRAIN_SIZE])["loss"]
        for _ in range(epochs):
            model.train()
            indices = torch.randperm(TRAIN_SIZE, generator=random_order).to(device)
            for batch in indices.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x[batch]), y[batch])
                loss.backward()
                optimizer.step()
        train = evaluate(model, x[:TRAIN_SIZE], y[:TRAIN_SIZE])
        valid = evaluate(model, x[TRAIN_SIZE:], y[TRAIN_SIZE:])
        backend = info["implementation"] if enabled and model_name == "mlp" else "pytorch"
        runs["on" if enabled else "off"] = dict(backend=backend, initial_loss=initial_loss,
                                                train=train, validation=valid)
        weights.append(nn.utils.parameters_to_vector(model.parameters()).detach())
    update_norm = (weights[0] - initial).norm().item()
    if not update_norm:
        raise RuntimeError("Optimizer did not update model parameters")
    relative_error = (weights[1] - weights[0]).norm().item() / update_norm
    if not math.isfinite(relative_error) or relative_error > 0.01:
        raise RuntimeError(f"Classifier updates differ across the switch: {relative_error:.6f}")
    return dict(model=model_name, relative_update_error=relative_error, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--model", choices=("all", "linear", "mlp"), default="all")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    models = ("linear", "mlp") if args.model == "all" else (args.model,)
    x, y = dataset(args.seed)
    digest = hashlib.sha256()
    for tensor in (x, y):
        digest.update(bytes(tensor.untyped_storage()))
    results = [run(name, x, y, device=device, seed=args.seed, epochs=args.epochs) for name in models]
    print(json.dumps(dict(device=str(device), seed=args.seed, epochs=args.epochs, train_size=TRAIN_SIZE,
                          validation_size=VALID_SIZE, data_sha256=digest.hexdigest(), models=results), indent=2))


if __name__ == "__main__":
    main()
