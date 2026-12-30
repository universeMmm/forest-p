"""Check a small CPU integration against an independent full-batch training loop.

python examples/compare_training.py --model transformer
python examples/compare_training.py --model bert

The first example needs forest-p[torch], the second needs forest-p[hf].
Both use local synthetic inputs and tiny randomly initialized models with
dropout disabled. To check a port, keep your original optimizer, loss and
validation code as the reference and replay the same two batches in the job.
"""
import argparse
from functools import partial
import json

import torch

from forest_p.hf import classification_loss
from forest_p.training import TrainingJob
from forest_p.validation import check_training

if __package__:
    from . import train_hf, train_transformer
else:
    import train_hf
    import train_transformer


def bert_batch(step, start, stop, device):
    inputs = train_hf.batch(step, start, stop, device, classifier=True)
    # Ignore the second example in step 1, regardless of how the batch is split.
    if step == 1 and start <= 1 < stop:
        inputs["labels"][1 - start] = -100
    return inputs


def compare(kind):
    # Use the same SGD settings but separate optimizer instances and momentum.
    optimizer = train_transformer.build_optimizer
    if kind == "bert":
        job = TrainingJob(partial(train_hf.make_model, "bert"), optimizer, bert_batch, classification_loss,
                          steps=2, batch_size=train_hf.BATCH_SIZE, microbatch_size=2, normalization="tokens",
                          seed=train_hf.SEED, validate=partial(train_hf.validate, classifier=True))
    elif kind == "transformer":
        job = TrainingJob(train_transformer.build_model, optimizer, train_transformer.batch,
                          train_transformer.loss, steps=2, batch_size=train_transformer.BATCH_SIZE,
                          microbatch_size=2, seed=120, validate=train_transformer.validate)
    else:
        raise ValueError("Select transformer or bert")

    # TrainingJob recreates the model from this seed for its own run.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(job.seed)
        reference = job.model_factory()
    opt = optimizer(reference)
    losses, counts = [], []

    def full_batch_loss(step):
        batch = job.batch(step, 0, job.batch_size, "cpu")
        if kind == "bert":
            if step >= 0:
                counts.append(int(batch["labels"].ne(-100).sum()))
            return reference(**batch).loss
        positions = torch.eye(batch.shape[1], batch.shape[2]).expand_as(batch)
        return torch.nn.functional.mse_loss(reference(batch, positions), batch)

    for step in range(job.steps):
        opt.zero_grad(set_to_none=True)
        loss = full_batch_loss(step)
        losses.append(loss.item())
        loss.backward()
        opt.step()
    reference.eval()
    with torch.no_grad():
        validation = full_batch_loss(-1).item()

    result = job.run(device="cpu")
    expected = {"valid_tokens": counts} if kind == "bert" else {}
    report = check_training(result, reference_model=reference, reference_optimizer=opt,
                            losses=losses, validation=validation, **expected)
    return dict(report, model=kind, batch_size=job.batch_size, microbatch_size=job.microbatch_size,
                **({"valid_targets_by_step": counts} if counts else {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("transformer", "bert"), default="transformer")
    args = parser.parse_args(argv)
    print(json.dumps(compare(args.model), allow_nan=False))


if __name__ == "__main__":
    main()
