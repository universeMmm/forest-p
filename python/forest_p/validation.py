"""Compare a short, completed TrainingJob with an independent PyTorch run."""
from math import isfinite
from numbers import Real
from sys import float_info

from ._frozen_base import _span
from ._optional import require_torch


__all__ = ["check_training"]


def _scalar(torch, value, path):
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.detach().item()
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{path} must be a finite real scalar")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path} is out of range") from exc
    if not isfinite(value):
        raise ValueError(f"{path} must be a finite real scalar")
    return value


def _difference(value, expected, path, atol, rtol):
    delta = abs(value - expected)
    if not isfinite(delta) or delta > atol + rtol * abs(expected):
        raise ValueError(f"{path} differs from the reference beyond tolerance")
    return delta


def _tensor(torch, value, ref, path, atol, rtol):
    if not isinstance(value, torch.Tensor) or not isinstance(ref, torch.Tensor):
        raise ValueError(f"{path} tensor type differs")
    if value.shape != ref.shape or value.dtype != ref.dtype:
        raise ValueError(f"{path} tensor shape or dtype differs")
    for t in (value, ref):
        if t.layout != torch.strided or t.is_quantized or t.is_meta:
            raise ValueError(f"{path} requires materialized, dense, unquantized tensors")
    a, b = value.detach().cpu(), ref.detach().cpu()
    if not (a.is_floating_point() or a.is_complex()):
        if not torch.equal(a, b):
            raise ValueError(f"{path} differs from the reference")
        return 0.
    if not a.numel():
        return 0.
    # Work one state entry at a time. CPU accumulation avoids overflow in
    # half precision and does not require FP64 support on the tested device.
    dtype = torch.complex128 if a.is_complex() else torch.float64
    a, b = a.to(dtype), b.to(dtype)
    delta = (a - b).abs()
    if not torch.isfinite(delta).all() or not (delta <= atol + rtol * b.abs()).all():
        raise ValueError(f"{path} contains non-finite values or differs beyond tolerance")
    return delta.max().item()


def _state(torch, value, ref, path, atol, rtol):
    if isinstance(value, torch.Tensor) or isinstance(ref, torch.Tensor):
        return _tensor(torch, value, ref, path, atol, rtol)
    if isinstance(value, dict) and isinstance(ref, dict):
        if value.keys() != ref.keys():
            raise ValueError(f"{path} keys differ from the reference")
        worst = 0.
        for key in value:
            exact = (path == "optimizer" and key == "param_groups") or key == "step"
            gap = _state(torch, value[key], ref[key], f"{path}.{key}", 0. if exact else atol, 0. if exact else rtol)
            worst = max(worst, gap)
        return worst
    if type(value) is not type(ref):
        raise ValueError(f"{path} state types differ")
    if isinstance(value, (list, tuple)):
        if len(value) != len(ref):
            raise ValueError(f"{path} state lengths differ")
        return max((_state(torch, v, r, f"{path}[{i}]", atol, rtol)
                    for i, (v, r) in enumerate(zip(value, ref))), default=0.)
    if isinstance(value, float):
        return _difference(value, ref, path, atol, rtol)
    if value is None or type(value) in (int, bool, str):
        if value == ref:
            return 0.
        raise ValueError(f"{path} differs from the reference")
    raise ValueError(f"{path} contains an unsupported state type")


def _groups(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    try:
        return [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    except KeyError as exc:
        raise ValueError("Optimizer contains a parameter outside its model") from exc


def _storage(torch, t):
    if t.layout != torch.strided or t.is_quantized or t.is_meta:
        raise ValueError("Comparison requires materialized, dense, unquantized tensors")
    return t.device, *_span(t)


def _overlapping_storages(entries):
    """Group overlapping storage wrappers, preserving their relative byte offsets."""
    devices = {}
    for (device, start, stop), label in entries:
        devices.setdefault(device, []).append((start, stop, label))
    for spans in devices.values():
        group = []
        end = 0
        for start, stop, label in sorted(spans):
            # Different frombuffer offsets can overlap. Adjacent spans are independent.
            if start >= end:
                if len(group) > 1:
                    yield group
                group = []
                origin = start
            group.append((start - origin, label))
            end = max(end, stop)
        if len(group) > 1:
            yield group


def _storages(torch, state):
    if isinstance(state, torch.Tensor):
        if state.numel():
            yield _storage(torch, state)
    elif isinstance(state, (dict, tuple, list)):
        for value in state.values() if isinstance(state, dict) else state:
            yield from _storages(torch, value)


def _parameters(torch, model):
    """Compare trainability and weight tying independently of the tensor values."""
    aliases, entries, identity = {}, [], {}
    for name, p in model.named_parameters(remove_duplicate=False):
        identity[name] = (p.requires_grad, aliases.setdefault(id(p), name))
        if p.numel():
            entries.append((_storage(torch, p), (name, p.storage_offset(), p.stride())))
    return identity, sorted(sorted(group) for group in _overlapping_storages(entries))


def check_training(result, *, reference_model, reference_optimizer, losses, validation,
                   valid_tokens=None, reference_scheduler=None, atol=1.e-6, rtol=1.e-5):
    """Check an existing rank-zero result against a separate, small PyTorch run.

    Supply independent model and optimizer objects after the same steps,
    one mean loss per step, and a scalar validation metric. Token-normalized
    jobs also need exact counts per step, with None as the loss on empty
    steps. Include the reference scheduler when using one. State dictionary
    keys, shapes, dtypes, optimizer groups and integer counters must agree.
    Floating tensors use abs(actual - reference) <= atol + rtol * abs(reference).

    This optional check starts no training, saves no weights and reports
    differences only. It copies dense state tensors to CPU for comparison.
    Use deterministic inputs and matching initialization. Passing establishes
    agreement for this run, not quality on other data or a speed improvement.
    """
    torch = require_torch()
    from .training import TrainingResult

    if not isinstance(result, TrainingResult) or result.optimizer is None:
        raise TypeError("Expected a rank-zero TrainingResult with its optimizer")
    if not isinstance(reference_model, torch.nn.Module) or not isinstance(reference_optimizer, torch.optim.Optimizer):
        raise TypeError("Provide the reference model and optimizer")
    if result.model is reference_model or result.optimizer is reference_optimizer:
        raise ValueError("Use independent model parameters and optimizer objects for the reference")
    if _parameters(torch, result.model) != _parameters(torch, reference_model):
        raise ValueError("Different model parameter names, trainability or weight sharing")
    if type(result.optimizer) is not type(reference_optimizer):
        raise ValueError("Different optimizer types")
    if _groups(result.model, result.optimizer) != _groups(reference_model, reference_optimizer):
        raise ValueError("Different optimizer parameter groups or ordering")
    if type(result.scheduler) is not type(reference_scheduler):
        raise ValueError("Supply a matching reference scheduler")
    if reference_scheduler is not None and result.scheduler is reference_scheduler:
        raise ValueError("Use an independent reference scheduler")
    for scheduler, optimizer in ((result.scheduler, result.optimizer), (reference_scheduler, reference_optimizer)):
        if getattr(scheduler, "optimizer", optimizer) is not optimizer:
            raise ValueError("Scheduler is bound to a different optimizer")
    for value in (atol, rtol):
        if type(value) not in (int, float) or not 0 <= value <= float_info.max:
            raise ValueError("atol and rtol must be finite nonnegative numbers")
    # PyTorch otherwise tries to pack a Python integer as a fixed-width scalar.
    atol, rtol = float(atol), float(rtol)
    report = result.report
    history = report.get("history") if isinstance(report, dict) else None
    if (not isinstance(history, list) or type(report.get("steps")) is not int or report["steps"] != len(history)
            or any(not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != step
                   or "loss" not in row for step, row in enumerate(history, 1))):
        raise ValueError("Incomplete or out-of-order training history")
    if not isinstance(losses, (list, tuple)) or len(losses) != len(history) or not losses:
        raise ValueError("Provide one reference loss for each step")
    mode = report.get("normalization")
    if mode == "tokens":
        if (not isinstance(valid_tokens, (list, tuple)) or len(valid_tokens) != len(history)
                or any(type(n) is not int or n < 0 for n in valid_tokens)
                or any(type(r.get("valid_tokens")) is not int or r["valid_tokens"] != n
                       for r, n in zip(history, valid_tokens))
                or type(report.get("valid_tokens")) is not int or report["valid_tokens"] != sum(valid_tokens)):
            raise ValueError("Per-step valid_tokens and total must match the reference")
        updates = sum(n > 0 for n in valid_tokens)
    elif mode == "samples" and valid_tokens is None:
        if "valid_tokens" in report or any("valid_tokens" in row for row in history):
            raise ValueError("Unexpected valid_tokens for sample normalization")
        updates = len(history)
    else:
        raise ValueError("Expected samples without valid_tokens or tokens with counts")
    if type(report.get("optimizer_steps")) is not int or report["optimizer_steps"] != updates:
        raise ValueError("Number of optimizer updates differs")
    max_loss = 0.
    for i, (row, ref) in enumerate(zip(history, losses)):
        path = f"loss at step {i + 1}"
        if mode == "tokens" and valid_tokens[i] == 0:
            if row["loss"] is not None or ref is not None:
                raise ValueError(f"Expected no {path} with zero valid tokens")
            continue
        gap = _difference(_scalar(torch, row["loss"], path), _scalar(torch, ref, path), path, atol, rtol)
        max_loss = max(max_loss, gap)
    metric = _difference(_scalar(torch, result.validation, "validation"),
                         _scalar(torch, validation, "reference validation"), "validation", atol, rtol)

    def states(model, optimizer, scheduler):
        return (model.state_dict(), optimizer.state_dict(), scheduler.state_dict() if scheduler is not None else None)

    actual = states(result.model, result.optimizer, result.scheduler)
    expected = states(reference_model, reference_optimizer, reference_scheduler)
    entries = ((storage, side) for side, state in enumerate((actual, expected))
               for storage in _storages(torch, state))
    if any(len({side for _, side in group}) > 1 for group in _overlapping_storages(entries)):
        raise ValueError("Training and reference state share tensor storage")
    model = _state(torch, actual[0], expected[0], "model", atol, rtol)
    optimizer = _state(torch, actual[1], expected[1], "optimizer", atol, rtol)
    scheduler = None if reference_scheduler is None else _state(torch, actual[2], expected[2], "scheduler", atol, rtol)
    return dict(quality_ok=True, steps=len(history), optimizer_steps=updates, normalization=mode,
                max_loss_difference=max_loss, validation_difference=metric, max_state_difference=model,
                max_optimizer_difference=optimizer, max_scheduler_difference=scheduler)
