"""Training-only Metal RMSNorm on contiguous 256-wide FP32 rows."""

from functools import cache

import torch

from . import _mps

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
// Four independent rows per threadgroup; coalesced vector loads for 256 FP32 columns.
kernel void norm(device const float4* x, device const float4* weight,
                 device float4* y, device float* inv_rms, constant float& eps,
                 uint row [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    row += group * 4;
    uint offset = row * 64 + lane;
    float4 a = x[offset], b = x[offset + 32];
    float inv = rsqrt(simd_sum(dot(a,a) + dot(b,b)) / 256.0f + eps);
    if (lane == 0) inv_rms[row] = inv;
    y[offset] = a * inv * weight[lane];
    y[offset + 32] = b * inv * weight[lane + 32];
}
"""


@cache
def _kernel():
    name = getattr(torch.backends.mps, "get_name", None)
    try:
        if not torch.backends.mps.is_available() or name is None or name() != "Apple M5":
            return None
        kernel = torch.mps.compile_shader(SOURCE).norm
        if kernel.thread_execution_width == 32 and kernel.max_threads_per_threadgroup >= 128:
            return kernel
    except (RuntimeError, OSError, SyntaxError, TypeError, AttributeError):
        pass
    return None


@torch.compiler.assume_constant_result
def _available():
    return _kernel() is not None and (torch.float32, torch.float32) in _mps._supported_pairs()


def _aligned(x, weight):
    return x.storage_offset() % 4 == 0 and weight.storage_offset() % 4 == 0


def supports(x, weight, eps, *, check_alignment=True):
    # Subnormal or zero epsilon can overflow the inverse for tiny input rows.
    # Preserve native RMSNorm's treatment of the resulting backward products.
    if (x.device.type != "mps" or weight.device != x.device
            or x.layout != torch.strided or weight.layout != torch.strided
            or x.dtype != torch.float32 or weight.dtype != torch.float32 or x.ndim < 1
            or x.shape[-1] != 256 or weight.shape != (256,) or not x.is_contiguous()
            or not weight.is_contiguous()
            or (check_alignment and not torch.compiler.is_compiling() and not _aligned(x, weight))
            or eps is None or not 1.1754943508222875e-38 <= eps <= 3.4028234663852886e38):
        return False
    rows = x.numel() // 256
    return 256 <= rows <= 2048 and rows % 256 == 0 and _available()


def _forward(x, weight, eps):
    if not supports(x, weight, eps, check_alignment=False):
        raise ValueError("Unsupported M5 plain RMSNorm input, weight or epsilon")
    rows = x.numel() // 256
    # Fullgraph capture cannot inspect the storage offset of an intermediate.
    # Only the vectorized forward requires aligned pointers. Its registered
    # backward accepts scalar FP32 offsets and the same per-row inverse RMS.
    if not _aligned(x, weight):
        inv = torch.rsqrt(x.square().mean(-1) + eps).reshape(-1)
        return torch.nn.functional.rms_norm(x, (256,), weight, eps), inv
    out = torch.empty_like(x)
    inv = x.new_empty(rows)
    _kernel()(x.resolve_neg(), weight.resolve_neg(), out, inv, eps, threads=rows * 32, group_size=128)
    return out, inv


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_rms_norm(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)")
_OPS.impl("mps_rms_norm", _forward, "MPS")


@torch.library.register_fake("forest_p::mps_rms_norm")
def _fake_forward(x, weight, eps):
    return torch.empty_like(x), x.new_empty((x.numel() // 256,))


def _setup_context(ctx, inputs, output):
    x, weight, ctx.eps = inputs
    _, inv = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(inv)
    ctx.save_for_backward(x, weight, inv)


def _backward(ctx, dy, _grad_inv):
    if dy is None:
        return None, None, None
    x, weight, inv = ctx.saved_tensors
    if torch.is_grad_enabled():
        # Recompute inverse RMS to keep its dependence on x in the derivative graph.
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + ctx.eps)
        normalized = x * rstd
        direct = dy * weight
        dx = (direct - normalized * (direct * normalized).mean(-1, keepdim=True)) * rstd
        dw = (dy * normalized).reshape(-1, 256).sum(0)
    else:
        dx, dw = torch.ops.forest_p.mps_residual_rms_norm_backward.default(
            dy.resolve_neg(), None, x.resolve_neg(), weight.resolve_neg(), inv)
    return dx, dw, None


torch.library.register_autograd("forest_p::mps_rms_norm", _backward, setup_context=_setup_context)
