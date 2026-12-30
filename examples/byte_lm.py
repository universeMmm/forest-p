"""Offline GPT-2 integration on your own short UTF-8 lines, with an independent CPU check.

Set FOREST_P_TEXT_TRAIN and FOREST_P_TEXT_VALID to use different files.
The byte vocabulary is specific to this randomly initialized model.
"""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

import torch

from forest_p.hf import TokenBatches, causal_lm_loss
from forest_p.training import TrainingJob
from forest_p.validation import check_training


CONTEXT = 256
BATCH = 3
DATA = Path(__file__).resolve().parent / "data"


class Lines:
    """Index the file once. Verify each selected row before using its bytes."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        index = []
        digest = sha256()
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline(CONTEXT + 1)
                if not line:
                    break
                digest.update(line)
                raw = line.removesuffix(b"\n").removesuffix(b"\r")
                if len(raw) + 2 > CONTEXT:
                    raise ValueError(f"Split each line into at most {CONTEXT - 2} UTF-8 bytes")
                raw.decode("utf-8", errors="strict")
                if raw.strip():
                    index.append((offset, len(raw), sha256(raw).digest()))
        if not index:
            raise ValueError("Expected at least one nonempty UTF-8 line")
        self.index = tuple(index)
        self.sha256 = digest.hexdigest()
        self.lengths = tuple(n + 2 for _, n, _ in index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        offset, width, expected = self.index[index]
        with self.path.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(width)
        if sha256(raw).digest() != expected:
            raise ValueError("Training or validation data changed during this run")
        return dict(input_ids=[1, *(b + 3 for b in raw), 2])


@dataclass(frozen=True)
class Validation:
    rows: Lines

    def __call__(self, model):
        total = count = 0
        for i in range(len(self.rows)):
            ids = torch.tensor([self.rows[i]["input_ids"]], device=next(model.parameters()).device)
            n = ids.shape[1] - 1
            total += n * model(input_ids=ids, labels=ids).loss.item()
            count += n
        return total / count


def model_factory():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(vocab_size=259, n_positions=CONTEXT, n_embd=32, n_layer=1, n_head=4,
                        attn_pdrop=0., embd_pdrop=0., resid_pdrop=0., use_cache=False,
                        pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager")
    return GPT2LMHeadModel(config).float().train()


def optimizer_factory(model):
    return torch.optim.SGD(model.parameters(), lr=.03, momentum=.9)


def scheduler_factory(optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.8)


def make_job():
    train = Lines(os.environ.get("FOREST_P_TEXT_TRAIN", DATA / "forest-train.txt"))
    valid = Lines(os.environ.get("FOREST_P_TEXT_VALID", DATA / "forest-valid.txt"))
    data = TokenBatches(train, train.lengths, BATCH, "causal_lm", pad_token_id=0, pad_to_multiple_of=8)
    return TrainingJob(model_factory, optimizer_factory, data, causal_lm_loss, scheduler_factory=scheduler_factory,
                       steps=data.steps, batch_size=BATCH, seed=5402, normalization="tokens",
                       microbatch_size=2, dynamic=False, validate=Validation(valid))


def workload_revision(job):
    return "-".join(("byte-v1", job.batch.dataset.sha256, job.validate.rows.sha256, job.batch.plan_sha256))


def compare(result, job):
    # Deliberately use the model's own loss on a dense batch without any dummy rows.
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        model = model_factory()
        optimizer = optimizer_factory(model)
        scheduler = scheduler_factory(optimizer)
        dataset = job.batch.dataset
        losses, counts = [], []
        for step in range(job.steps):
            start = step * BATCH
            rows = [torch.tensor(dataset[i]["input_ids"]) for i in range(start, min(start+BATCH, len(dataset)))]
            ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
            labels = ids.masked_fill(ids == 0, -100)
            counts.append(sum(len(row) - 1 for row in rows))
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, attention_mask=ids.ne(0).long(), labels=labels).loss
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
            scheduler.step()
        with torch.no_grad():
            score = job.validate(model.eval())
        return check_training(result, reference_model=model, reference_optimizer=optimizer,
                              reference_scheduler=scheduler, losses=losses, valid_tokens=counts,
                              validation=score, atol=.0002, rtol=0.)


if __name__ == "__main__":
    import json

    job = make_job()
    print(json.dumps(compare(job.run(device="cpu"), job), allow_nan=False))
