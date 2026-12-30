"""Publish a verified PyTorch state_dict for inference, independently of training checkpoints."""

from collections import OrderedDict
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from ._optional import require_torch
from ._training_checkpoint import _check_values, _digest


def _metadata(value):
    # Preserve module versions and migration hints, but never serialize arbitrary
    # Python classes, tensors, or attached attributes via OrderedDict._metadata.
    if value is None or type(value) in (str, int, bool) or (type(value) is float and math.isfinite(value)):
        return value
    if type(value) in (list, tuple):
        return type(value)(_metadata(item) for item in value)
    if type(value) in (dict, OrderedDict) and all(type(key) is str for key in value):
        return type(value)((key, _metadata(item)) for key, item in value.items())
    raise ValueError("Only simple module metadata can be exported")


def _state(torch, model):
    source = model.state_dict()
    if not source or not isinstance(source, dict) or any(type(k) is not str or not k for k in source):
        raise ValueError("Expected a nonempty state_dict with string keys")
    state = OrderedDict()
    if hasattr(source, "_metadata"):
        state._metadata = _metadata(source._metadata)
    copies = {}
    for name, value in source.items():
        if (type(value) not in (torch.Tensor, torch.nn.Parameter) or value.is_meta
                or value.is_nested or value.layout != torch.strided or value.is_quantized):
            raise ValueError(f"Expected an initialized dense tensor at {name}")
        # state_dict() can give each occurrence of a tied parameter a new
        # Tensor wrapper. Reuse a single CPU copy for identical logical views.
        key = (value.device, value.data_ptr(), value.dtype, value.shape, value.stride(),
               value.is_conj(), value.is_neg())
        if key not in copies:
            tensor = value.detach().resolve_conj().resolve_neg()
            # A narrow slice can be contiguous and still serialize the entire
            # backing storage, including data outside the model.
            compact = (tensor.is_contiguous() and tensor.storage_offset() == 0 and
                       tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size())
            cpu = tensor.to("cpu", copy=not compact, memory_format=torch.contiguous_format)
            _check_values(torch, cpu, name)
            copies[key] = cpu
        state[name] = copies[key]
    return state


def _verify(torch, path, state):
    # Avoid a second full copy in RAM. On Windows even a failed validation
    # holding a mapping via its traceback can prevent temporary file cleanup.
    loaded = torch.load(path, weights_only=True, map_location="cpu", mmap=sys.platform != "win32")
    if (type(loaded) is not OrderedDict or loaded.keys() != state.keys()
            or getattr(loaded, "_metadata", None) != getattr(state, "_metadata", None)):
        raise ValueError("Saved weights differ in keys or metadata")
    seen = {}
    for key, original in state.items():
        saved = loaded[key]
        if id(original) in seen:
            if seen[id(original)] is not saved:
                raise ValueError(f"Lost tied weights at {key}")
            continue
        # Compare raw bits for all dtypes, including signed zero and float8.
        if (type(saved) is not torch.Tensor or saved.device.type != "cpu" or saved.dtype != original.dtype
                or saved.shape != original.shape or not torch.equal(
                    original.unsqueeze(-1).view(torch.uint8), saved.unsqueeze(-1).view(torch.uint8))):
            raise ValueError(f"Saved weights differ at {key}")
        seen[id(original)] = saved


def export_weights(model, destination):
    """Export a stopped model's finite dense parameters and persistent buffers.

    Load with torch.load(path, map_location="cpu", weights_only=True) and
    model.load_state_dict(..., strict=True) on a matching model. Keep the
    original model factory for its architecture, nonpersistent state and
    parameter sharing. The destination filesystem must support hard links.
    """
    path = Path(destination)
    if os.path.lexists(path):
        raise FileExistsError(path)
    torch = require_torch()
    state = _state(torch, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".forest-weights-", delete=False)
    staging = Path(stream.name)
    try:
        with stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _verify(torch, staging, state)
        receipt = dict(format="state_dict", sha256=_digest(staging), bytes=staging.stat().st_size,
                       tensors=len(state))
        os.link(staging, path)
        return receipt
    finally:
        staging.unlink(missing_ok=True)
