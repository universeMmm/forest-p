"""PyTorch metadata and differentiation shared by the fused RMSNorm backends."""

import torch


def _fake_forward(x, residual, weight, eps):
    rows = x.numel() // x.shape[-1]
    inv_rms = x.new_empty((rows,), dtype=torch.float32)
    return x.new_empty(x.shape), x.new_empty(x.shape), inv_rms


def fake_gradients(summed, weight):
    return summed.new_empty(summed.shape), weight.new_empty(weight.shape)


def _setup_context(ctx, inputs, output):
    _, _, weight, ctx.eps = inputs
    _, summed, inv_rms = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(inv_rms)
    ctx.save_for_backward(summed, weight, inv_rms)


def _differentiate(grad_norm, grad_sum, summed, weight, eps):
    # Recompute the inverse so higher derivatives include its dependence on the sum.
    x, dy = summed.float(), grad_norm.float()
    inverse = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    normalized = x * inverse
    direct = dy * weight.float()
    grad_input = (inverse * (direct - normalized * (normalized * direct).mean(-1, keepdim=True))).to(summed.dtype)
    if grad_sum is not None:
        # The two contributions accumulate in the activation dtype.
        grad_input = grad_input + grad_sum
    grad_weight = (dy * normalized).reshape(-1, summed.shape[-1]).sum(0)
    return grad_input, grad_weight.to(weight.dtype)


def register_residual_rms_norm(operator, fake_backward):
    name = f"forest_p::{operator}"
    torch.library.register_fake(name)(_fake_forward)
    torch.library.register_fake(f"{name}_backward")(fake_backward)
    backward_kernel = getattr(torch.ops.forest_p, f"{operator}_backward").default

    def backward(ctx, grad_norm, grad_sum, _grad_inv_rms):
        if grad_norm is None:
            # A loss that only consumes the residual has no dependency on the scale.
            return grad_sum, grad_sum, None, None
        summed, weight, inv_rms = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad_input, grad_weight = _differentiate(grad_norm, grad_sum, summed, weight, ctx.eps)
        else:
            # Packing hooks may restore the same values with a different layout.
            summed, weight, inv_rms = (value.resolve_neg().contiguous() for value in (summed, weight, inv_rms))
            grad_input, grad_weight = backward_kernel(grad_norm, grad_sum, summed, weight, inv_rms)
        return grad_input, grad_input, grad_weight, None

    torch.library.register_autograd(name, backward, setup_context=_setup_context)
