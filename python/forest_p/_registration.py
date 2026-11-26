import torch


@torch.library.register_fake("forest_p::residual_rms_norm")
def _fake_forward(x, residual, weight, eps):
    rows = x.numel() // x.shape[-1]
    inv_rms = x.new_empty((rows,), dtype=torch.float32)
    return x.new_empty(x.shape), x.new_empty(x.shape), inv_rms


@torch.library.register_fake("forest_p::residual_rms_norm_backward")
def _fake_backward(grad_norm, grad_sum, summed, weight, inv_rms):
    return summed.new_empty(summed.shape), weight.new_empty(weight.shape)


def _setup_context(ctx, inputs, output):
    _, _, weight, _ = inputs
    _, summed, inv_rms = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(inv_rms)
    ctx.save_for_backward(summed, weight, inv_rms)


def _backward(ctx, grad_norm, grad_sum, grad_inv_rms):
    if grad_norm is None:
        # A loss that only consumes the residual has no dependency on the scale.
        return grad_sum, grad_sum, None, None
    summed, weight, inv_rms = ctx.saved_tensors
    grad_input, grad_weight = torch.ops.forest_p.residual_rms_norm_backward.default(
        grad_norm, grad_sum, summed, weight, inv_rms
    )
    return grad_input, grad_input, grad_weight, None


torch.library.register_autograd(
    "forest_p::residual_rms_norm", _backward, setup_context=_setup_context
)
