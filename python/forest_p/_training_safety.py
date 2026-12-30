"""Optimizer guards and token-sum reduction helpers for the training loop."""

import sys


def training_mode(torch):
    """Leave inference mode before creating trainable tensors or recording a step."""
    # enable_grad alone cannot make inference tensors differentiable.
    if torch.is_inference_mode_enabled():
        return torch.inference_mode(False)
    return torch.enable_grad()


def check_finite_gradients(torch, parameters):
    """Check installed gradients without mutating them or syncing once per parameter."""
    checks = {}
    with torch.no_grad():
        for parameter in parameters:
            grad = parameter.grad
            if grad is None:
                continue
            if grad.layout == torch.sparse_coo:
                grad = grad.coalesce().values()
            elif grad.layout != torch.strided:
                grad = grad.values()
            if not grad.numel():
                continue
            # aminmax propagates NaN and both infinities without allocating a
            # full-size mask. Use the portable predicate on accelerators.
            if grad.device.type == "cpu":
                if grad.is_complex():
                    grad = torch.view_as_real(grad.resolve_conj())
                checks.setdefault(grad.device, []).extend(torch.aminmax(grad))
            else:
                checks.setdefault(grad.device, []).append(torch.isfinite(grad).all())
        for device, items in checks.items():
            values = torch.stack(items)
            if device.type == "cpu":
                values = torch.isfinite(values)
            if not values.all().item():
                raise ValueError("Non-finite training gradient")


def token_loss(torch, result):
    """Validate a summed token objective before running backward on this microbatch."""
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("Token compute_loss must return (loss_sum, valid_count)")
    loss, count = result
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point():
        raise ValueError("loss_sum must be a floating-point scalar tensor")
    if isinstance(count, torch.Tensor) and count.ndim == 0:
        count = count.item()
    if type(count) is not int or not 0 <= count <= sys.maxsize:
        raise ValueError("valid_count must be a nonnegative integer within the platform index range")
    if not count:
        # A masked-out batch must not introduce a zero gradient where there
        # should be no gradient (weight decay and momentum distinguish these).
        loss = loss.detach()
        if loss.item() != 0:
            raise ValueError("loss_sum must be zero when valid_count is zero")
    return (loss.float() if loss.dtype in (torch.float16, torch.bfloat16) else loss), count


def total_tokens(headers):
    """Return None for sample means. Reject mixed normalization before any update."""
    counts = [header["valid_tokens"] for header in headers if "valid_tokens" in header]
    if not counts:
        return None
    if len(counts) != len(headers):
        raise ValueError("Workers disagree on loss normalization")
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Invalid global valid_count")
    total = sum(counts)
    if total > sys.maxsize:
        raise ValueError("Global valid_count exceeds the platform index range")
    return total
