"""Metal implementation of a bias-free GELU feed-forward network."""

import torch
from torch.nn import functional as F

from ._mps_mlp_shader import DOWN_TILE, TILING, TINY_TILING, get_down_kernel, kernels_for

_IS_LEGACY_BATCHED = getattr(getattr(torch._C, "_functorch", None), "is_legacy_batchedtensor", None)


@torch.compiler.assume_constant_result
def _available(width, tiny):
    return kernels_for(width, tiny)[0] is not None


def _tiny(width, rows):
    return width == 256 and rows == 2048


def _tiny_backward(width, rows):
    # Measured M5 training grids. The gate and all three gradient matrices
    # fit whole tiles at each of these token counts.
    return width == 256 and 256 <= rows <= 2048 and rows % 256 == 0


def _tiny_down(width, rows):
    return _tiny_backward(width, rows) and rows >= 512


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
                    and rows * hidden <= 2**31 - 1 and _available(width, _tiny(width, rows)))
    return False


def _forward(x, up_weight, down_weight):
    if not supports(x, up_weight, down_weight):
        raise ValueError("Unsupported Metal GELU MLP inputs")
    width = x.shape[-1]
    rows = x.numel() // width
    hidden_width = up_weight.size(0)
    hidden = x.new_empty((*x.shape[:-1], hidden_width))
    derivative = torch.empty_like(hidden)
    lib, layout = kernels_for(width, _tiny(width, rows))
    lib.up(x.resolve_neg(), up_weight.resolve_neg(), hidden, derivative, rows, width, hidden_width,
           **layout.up.launch(rows, hidden_width))
    down = get_down_kernel() if _tiny_down(width, rows) else None
    if down is None:
        with torch.autocast("mps", enabled=False):
            out = F.linear(hidden, down_weight)
    else:
        out = x.new_empty(x.shape)
        down(hidden, down_weight.resolve_neg(), out, rows, width, hidden_width,
             **DOWN_TILE.launch(rows, width))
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
    rows = x.numel() // width
    full_gradient = need_x and need_up and need_down
    lib, layout = kernels_for(width, _tiny_backward(width, rows) if full_gradient else _tiny(width, rows))
    if need_x or need_up:
        dpre = torch.empty_like(derivative)
        lib.gate(dout, down_weight.resolve_neg(), derivative.resolve_neg(), dpre, rows, width, hidden_width,
                 **layout.gate.launch(rows, hidden_width))
        if layout is TINY_TILING and full_gradient:
            dx = torch.empty_like(x)
            dw_up = torch.empty_like(up_weight)
            dw_down = torch.empty_like(down_weight)
            # dx, dW_up and dW_down own disjoint output tiles in one grid.
            matrix_elements = rows * width + 2 * width * hidden_width
            tile = layout.dw_up
            groups = matrix_elements // (tile.rows * tile.cols)
            lanes = 32 * tile.simdgroups
            lib.finish_backward(dpre, up_weight.resolve_neg(), x.resolve_neg(), dout,
                                hidden.resolve_neg(), dx, dw_up, dw_down, rows, width, hidden_width,
                                threads=groups * lanes, group_size=lanes)
            return dx, dw_up, dw_down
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
    saved = ctx.saved_tensors
    higher_order = torch.is_grad_enabled()
    if higher_order or _IS_LEGACY_BATCHED is None or _IS_LEGACY_BATCHED(dout):
        # Native backward supports batching with optional gradients. Distinct views
        # keep local derivatives separate when one operand depends on another.
        with torch.enable_grad(), torch.autocast("mps", enabled=False):
            inputs = tuple(t.view_as(t) for t in saved[:3])
            x, up_weight, down_weight = inputs
            active = [arg for arg, need in zip(inputs, ctx.needs_input_grad) if need]
            out = F.linear(F.gelu(F.linear(x, up_weight)), down_weight)
            gradients = iter(torch.autograd.grad(out, active, dout, create_graph=higher_order))
        return tuple(next(gradients) if need else None for need in ctx.needs_input_grad)
    # Hooks can restore equivalent values with a different storage layout.
    operands = tuple(t.resolve_neg().contiguous() for t in saved)
    return torch.ops.forest_p.mps_gelu_mlp_backward.default(dout, *operands, *ctx.needs_input_grad)


torch.library.register_autograd("forest_p::mps_gelu_mlp", _backward, setup_context=_setup_context)
