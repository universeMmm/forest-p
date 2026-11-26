"""Metal implementation of a bias-free GELU feed-forward network."""

import torch
from torch.nn import functional as F

from ._mps_mlp_shader import TILING, get_kernels


@torch.compiler.assume_constant_result
def _available(width):
    return get_kernels(width) is not None


def _plain_fp32(tensor):
    return tensor.layout == torch.strided and tensor.dtype == torch.float32 and tensor.is_contiguous()


def supports(x, up_weight, down_weight):
    if (x.device.type != "mps" or not (x.device == up_weight.device == down_weight.device)
            or not all(_plain_fp32(t) for t in (x, up_weight, down_weight))
            or x.ndim < 2):
        return False
    # The Metal library key must be concrete even when Dynamo traces symbolic sizes.
    for width, tiles in TILING.items():
        if x.shape[-1] == width:
            hidden = 4 * width
            rows = x.numel() // width
            return (up_weight.shape == (hidden, width) and down_weight.shape == (width, hidden)
                    and rows >= 128 and rows % tiles.up.rows == 0
                    and rows * hidden <= 2**31 - 1 and _available(width))
    return False


def _forward(x, up_weight, down_weight):
    if not supports(x, up_weight, down_weight):
        raise ValueError("Unsupported Metal GELU MLP inputs")
    width = x.shape[-1]
    rows = x.numel() // width
    hidden_width = up_weight.size(0)
    hidden = x.new_empty((*x.shape[:-1], hidden_width))
    derivative = torch.empty_like(hidden)
    get_kernels(width).up(x.resolve_neg(), up_weight.resolve_neg(), hidden, derivative, rows, width, hidden_width,
                          **TILING[width].up.launch(rows, hidden_width))
    with torch.autocast("mps", enabled=False):
        out = F.linear(hidden, down_weight)
    return out, hidden, derivative


def _weight_gradient(left, right, kernel, tile):
    m, n = left.size(-1), right.size(-1)
    rows = left.numel() // m
    out = left.new_empty((m, n))
    kernel(left.resolve_neg(), right.resolve_neg(), out, m, n, rows, **tile.launch(m, n))
    return out


def _backward_kernel(dout, x, up_weight, down_weight, hidden, derivative, need_x, need_up, need_down):
    hidden_shape = (*x.shape[:-1], up_weight.size(0))
    if (not supports(x, up_weight, down_weight)
            or not (dout.device == hidden.device == derivative.device == x.device)
            or dout.shape != x.shape or dout.dtype != x.dtype or dout.layout != torch.strided
            or hidden.shape != hidden_shape or derivative.shape != hidden_shape
            or not _plain_fp32(hidden) or not _plain_fp32(derivative)):
        raise ValueError("Unsupported Metal GELU MLP gradient or saved tensors")
    dout = dout.resolve_neg().contiguous()
    dx = dw_up = None
    width, hidden_width = x.size(-1), up_weight.size(0)
    lib, layout = get_kernels(width), TILING[width]
    if need_x or need_up:
        rows = x.numel() // width
        dpre = torch.empty_like(derivative)
        lib.gate(dout, down_weight.resolve_neg(), derivative.resolve_neg(), dpre, rows, width, hidden_width,
                 **layout.gate.launch(rows, hidden_width))
        if need_x:
            with torch.autocast("mps", enabled=False):
                dx = (dpre.view(rows, hidden_width) @ up_weight).view_as(x)
        if need_up:
            dw_up = _weight_gradient(dpre, x, lib.dw_up, layout.dw_up)
    dw_down = _weight_gradient(dout, hidden, lib.dw_down, layout.dw_down) if need_down else None
    return dx, dw_up, dw_down


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_gelu_mlp(Tensor x, Tensor up_weight, Tensor down_weight) -> (Tensor, Tensor, Tensor)")
_OPS.define("mps_gelu_mlp_backward(Tensor dout, Tensor x, Tensor up_weight, Tensor down_weight, "
            "Tensor hidden, Tensor derivative, bool need_x, bool need_up, bool need_down) "
            "-> (Tensor?, Tensor?, Tensor?)")
_OPS.impl("mps_gelu_mlp", _forward, "MPS")
_OPS.impl("mps_gelu_mlp_backward", _backward_kernel, "MPS")


@torch.library.register_fake("forest_p::mps_gelu_mlp")
def _fake_forward(x, up_weight, down_weight):
    hidden_shape = (*x.shape[:-1], up_weight.size(0))
    return x.new_empty((*x.shape[:-1], down_weight.size(0))), x.new_empty(hidden_shape), x.new_empty(hidden_shape)


@torch.library.register_fake("forest_p::mps_gelu_mlp_backward")
def _fake_backward(dout, x, up_weight, down_weight, hidden, derivative, need_x, need_up, need_down):
    return (torch.empty_like(x) if need_x else None,
            torch.empty_like(up_weight) if need_up else None,
            torch.empty_like(down_weight) if need_down else None)


def _setup_context(ctx, inputs, output):
    _, hidden, derivative = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(hidden, derivative)
    ctx.save_for_backward(*inputs, hidden, derivative)


def _backward(ctx, dout, _dhidden, _dderivative):
    if dout is None:
        return None, None, None
    if torch.is_grad_enabled():
        # Reconstruct the differentiable expression when a caller requests a gradient graph.
        x, up_weight, down_weight, _, _ = ctx.saved_tensors
        inputs = (x, up_weight, down_weight)
        active = [arg for arg, need in zip(inputs, ctx.needs_input_grad) if need]
        with torch.autocast("mps", enabled=False):
            out = F.linear(F.gelu(F.linear(x, up_weight)), down_weight)
            gradients = iter(torch.autograd.grad(out, active, dout, create_graph=True))
        return tuple(next(gradients) if need else None for need in ctx.needs_input_grad)
    return torch.ops.forest_p.mps_gelu_mlp_backward.default(dout, *ctx.saved_tensors, *ctx.needs_input_grad)


torch.library.register_autograd("forest_p::mps_gelu_mlp", _backward, setup_context=_setup_context)
