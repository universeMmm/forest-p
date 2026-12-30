"""Replay indexed, variable-length token rows without materializing all the batches."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json

from ._optional import require_torch


def _column(torch, value, name, size=None):
    try:
        tensor = torch.as_tensor(value, device="cpu")
    except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name} in token row") from exc
    shape = () if size is None else (size,)
    if (tensor.shape != shape or tensor.layout != torch.strided or tensor.is_quantized
            or tensor.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            and not (name == "attention_mask" and tensor.dtype == torch.bool)):
        raise ValueError(f"{name} must contain integers of shape {shape}")
    return tensor.long()


@dataclass(frozen=True)
class TokenBatches:
    """A TrainingJob.batch callback for an indexed dataset of token dictionaries.

    lengths gives the input_ids width of every dataset row. order contains
    zero-based row IDs and may repeat them. Construction reads only the
    metadata. All shards pad to the global batch width, rounded up to the
    specified multiple. Unfilled rows of the last batch have one visible
    padding token and no training targets. Use normalization="tokens".
    Physical row counts include these slots, valid_tokens excludes them.

    Use "classification" for integer labels and optional token_type_ids.
    Use "causal_lm" for unshifted labels (default input_ids). Both accept
    a binary attention_mask and -100 for ignored labels. Other fields must
    be projected out by the caller. Rows must be stable across reads.
    Include a dataset revision in workload in addition to plan_sha256, which
    covers access order and layout but does not inspect token values.
    """

    dataset: object = field(repr=False)
    lengths: Sequence[int] = field(repr=False)
    batch_size: int
    task: str
    pad_token_id: int
    order: Sequence[int] | None = field(default=None, repr=False)
    pad_to_multiple_of: int = 1
    step_classes: tuple[int, ...] = field(init=False, repr=False)
    plan_sha256: str = field(init=False)

    def __post_init__(self):
        if self.task not in ("classification", "causal_lm"):
            raise ValueError("task must be classification or causal_lm")
        for name in ("batch_size", "pad_to_multiple_of"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < 2**63:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < 2**63:
            raise ValueError("pad_token_id must be a nonnegative integer")
        lengths = tuple(self.lengths)
        if (not lengths or len(lengths) != len(self.dataset)
                or any(type(n) is not int or not 0 < n < 2**63 for n in lengths)):
            raise ValueError("Supply one positive integer length per dataset row")
        order = range(len(lengths)) if self.order is None else tuple(self.order)
        if not order or any(type(i) is not int or not 0 <= i < len(lengths) for i in order):
            raise ValueError("order must contain valid integer dataset indices")
        multiple = self.pad_to_multiple_of
        widths = []
        for start in range(0, len(order), self.batch_size):
            width = max(lengths[i] for i in order[start:start+self.batch_size])
            widths.append((width + multiple - 1) // multiple * multiple)
        if max(widths) >= 2**63:
            raise ValueError("Padded width is too large")
        digest = sha256(json.dumps(["token-batches-v1", self.task, self.batch_size,
                                    self.pad_token_id, multiple]).encode())
        for index in order:
            digest.update(index.to_bytes(8, "big"))
            digest.update(lengths[index].to_bytes(8, "big"))
        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "step_classes", tuple(widths))
        object.__setattr__(self, "plan_sha256", digest.hexdigest())

    @property
    def steps(self):
        return len(self.step_classes)

    def __call__(self, step, start, stop, device):
        if (any(type(n) is not int for n in (step, start, stop))
                or not 0 <= step < self.steps or not 0 <= start <= stop <= self.batch_size):
            raise ValueError("Expected a step and slice within the token batch plan")
        torch = require_torch()
        classification = self.task == "classification"
        shape = (stop - start, self.step_classes[step])
        ids = torch.full(shape, self.pad_token_id, dtype=torch.long, device="cpu")
        mask = torch.zeros_like(ids)
        labels = torch.full((shape[0],) if classification else shape, -100, dtype=torch.long, device="cpu")
        data = dict(input_ids=ids, attention_mask=mask, labels=labels)
        for slot, position in enumerate(range(start, stop)):
            offset = step * self.batch_size + position
            if offset >= len(self.order):
                mask[slot, 0] = 1
                continue
            index = self.order[offset]
            row = self.dataset[index]
            size = self.lengths[index]
            if not isinstance(row, Mapping) or "input_ids" not in row:
                raise ValueError("Each token row must be a mapping with input_ids")
            extra = row.keys() - {"input_ids", "attention_mask", "labels"}
            if extra and not (classification and extra == {"token_type_ids"}):
                raise ValueError("Unsupported token columns. Select the model input fields first")
            tokens = _column(torch, row["input_ids"], "input_ids", size)
            if (tokens < 0).any():
                raise ValueError("input_ids must be nonnegative")
            ids[slot, :size] = tokens
            if "attention_mask" in row:
                visible = _column(torch, row["attention_mask"], "attention_mask", size)
                if ((visible != 0) & (visible != 1)).any():
                    raise ValueError("attention_mask must be binary")
                mask[slot, :size] = visible
            else:
                mask[slot, :size] = 1
            if classification:
                if "labels" not in row:
                    raise ValueError("Classification requires labels")
                labels[slot] = _column(torch, row["labels"], "labels")
                if "token_type_ids" in row:
                    if "token_type_ids" not in data:
                        data["token_type_ids"] = torch.zeros_like(ids)
                    data["token_type_ids"][slot, :size] = _column(torch, row["token_type_ids"], "token_type_ids", size)
            else:
                labels[slot, :size] = (_column(torch, row["labels"], "labels", size)
                                       if "labels" in row else tokens)
        if ((labels < 0) & (labels != -100)).any():
            raise ValueError("labels must be nonnegative or -100")
        return {name: tensor.to(device) for name, tensor in data.items()}
