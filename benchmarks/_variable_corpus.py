"""Text-derived, length-bucketed Tiny Shakespeare batches for paired training."""

from array import array
from hashlib import sha256
import struct
import sys

import torch

from benchmarks.tiny_decoder import Corpus, TINY


BUCKET_WIDTH = 16
IGNORE_TARGET = -100


def _speech_spans(text, limit, begin, end):
    """Yield partition-relative starts and target counts for complete speeches."""
    offset = 0
    for speech in text.split("\n\n"):
        if begin <= offset and offset + len(speech) <= end:
            transitions = len(speech) - 1
            for start in range(0, transitions, limit):
                yield offset + start - begin, min(limit, transitions - start)
        offset += len(speech) + 2


def _bucketed_batches(spans, config, *, finish):
    pending = {}
    for start, length in spans:
        width = min(config.length, (length + BUCKET_WIDTH - 1) // BUCKET_WIDTH * BUCKET_WIDTH)
        examples = pending.setdefault(width, [])
        examples.append((start, length))
        if len(examples) == config.batch:
            yield width, tuple(examples)
            examples.clear()
    if finish:
        for width, examples in sorted(pending.items()):
            if examples:
                yield width, tuple(examples)


def _sample_epochs(spans, seed):
    generator = torch.Generator().manual_seed(seed + 1)
    while True:
        for index in torch.randperm(len(spans), generator=generator).tolist():
            yield spans[index]


def _ids_hash(tensor):
    """Hash dimensions and canonical little-endian int64 IDs without requiring NumPy."""
    ids = array("q", tensor.reshape(-1).tolist())
    if sys.byteorder == "big":
        ids.byteswap()
    h = sha256(struct.pack(f"<{tensor.ndim + 1}Q", tensor.ndim, *tensor.shape))
    h.update(ids.tobytes())
    return h.hexdigest()


class VariableCorpus(Corpus):
    """Freeze sample positions; time CPU collation and transfer, then verify each packet."""

    def __init__(self, text, *, steps, seed, config=TINY):
        super().__init__(text, config)
        if steps < 1:
            raise ValueError("At least one training update is required")
        cut = len(self.train)
        spans = list(_speech_spans(text, config.length, 0, cut))
        if not spans:
            raise ValueError("The training partition has no within-speech next-character targets")
        valid_spans = list(_speech_spans(text, config.length, cut, len(text)))
        if not valid_spans:
            raise ValueError("The held-out partition has no within-speech next-character targets")
        self._validation = list(_bucketed_batches(valid_spans, config, finish=True))
        self.validation_valid_tokens = sum(length for _, length in valid_spans)
        valid_order = sha256()
        for width, examples in self._validation:
            valid_order.update(bytes.fromhex(_ids_hash(self._collate(self.valid, width, examples))))

        self._plan = []
        self._used = []
        self.consumed = 0
        records = []
        ordered = sha256()
        # Each shuffled epoch visits all spans once. The bucketer keeps partial
        # batches across epoch boundaries and emits whichever shape fills next.
        for width, examples in _bucketed_batches(_sample_epochs(spans, seed), config, finish=False):
            self._plan.append((width, examples))
            packed = self._collate(self.train, width, examples)
            digest = _ids_hash(packed)
            lengths = [length for _, length in examples]
            records.append(dict(step=len(records) + 1, sequence_length=width, lengths=lengths,
                                valid_tokens=sum(lengths), batch_sha256=digest))
            ordered.update(bytes.fromhex(digest))
            if len(records) == steps:
                break

        useful = sum(row["valid_tokens"] for row in records)
        physical = sum(config.batch * row["sequence_length"] for row in records)
        self.manifest = dict(sampling="blank-line speeches / shuffled spans / first full length bucket",
                             bucket_width=BUCKET_WIDTH, training_spans=len(spans), steps=records,
                             batches_sha256=ordered.hexdigest(), valid_tokens=useful,
                             padded_tokens=physical, padding_tokens=physical - useful,
                             valid_targets=len(self.valid) - 1, validation_sha256=_ids_hash(self.valid),
                             validation_valid_tokens=self.validation_valid_tokens,
                             variable_validation_sha256=valid_order.hexdigest())

    @staticmethod
    def _collate(tokens, width, examples):
        starts, lengths = zip(*examples)
        positions = torch.arange(width)
        offsets = torch.tensor(starts)[:, None] + positions
        mask = positions < torch.tensor(lengths)[:, None]
        last = len(tokens) - 1
        x = tokens[offsets.clamp(max=last)].masked_fill_(~mask, 0)
        y = tokens[(offsets + 1).clamp(max=last)].masked_fill_(~mask, IGNORE_TARGET)
        return torch.stack((x, y))

    def batch(self, generator, device):
        if self.consumed == len(self._plan):
            raise RuntimeError("The frozen variable-length training stream is exhausted")
        width, examples = self._plan[self.consumed]
        packed = self._collate(self.train, width, examples)
        x, y = packed.to(device).unbind(0)
        self._used.append(packed)
        self.consumed += 1
        return x, y

    def audit_consumed(self):
        """After timing, hash the real input/target tensors used for each device copy."""
        if self.consumed != len(self._plan):
            raise RuntimeError("Training did not consume the complete frozen stream")
        ordered = sha256()
        for row, packed in zip(self.manifest["steps"], self._used):
            digest = _ids_hash(packed)
            if digest != row["batch_sha256"]:
                raise RuntimeError(f"Actual training batch differs from its plan at step {row['step']}")
            ordered.update(bytes.fromhex(digest))
        if ordered.hexdigest() != self.manifest["batches_sha256"]:
            raise RuntimeError("Actual training stream digest differs from its plan")
        return ordered.hexdigest()

    def validation_batches(self, device):
        """Score every within-speech, next-character held-out target once, including bucket tails."""
        for width, examples in self._validation:
            yield self._collate(self.valid, width, examples).to(device).unbind(0)
