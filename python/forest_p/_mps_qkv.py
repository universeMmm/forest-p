"""Measured eager M5 backward for a bias-free packed QKV projection."""

from functools import cache

import torch
from torch.nn import functional as F


_SHAPE = (16, 128, 256)
_WEIGHT_SHAPE = (768, 256)
_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_IS_LEGACY_BATCHED = getattr(getattr(torch._C, "_functorch", None), "is_legacy_batchedtensor", None)
_SOURCE = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline auto qkv_matrix_view(device float* data, int rows, int cols) {
    return tensor(data, dextents<int, 2>{cols, rows}, ::metal::array<int, 2>{1, cols});
}

// Each threadgroup completely owns one 32 x 64 tile of one output.
kernel void qkv_grad(device float* dy, device float* x, device float* weight,
                     device float* dx, device float* dw,
                     constant long& tokens, constant long& width,
                     uint group [[threadgroup_position_in_grid]]) {
    constexpr int M = 32, N = 64;
    int T = int(tokens), D = int(width), O = 3 * D;
    uint columns = uint(D / N);
    uint dx_groups = uint(T / M) * columns;
    uint local_group = group < dx_groups ? group : group - dx_groups;
    int row = int(local_group / columns) * M;
    int col = int(local_group % columns) * N;
    if (group < dx_groups) {
        auto a = qkv_matrix_view(dy, T, O).slice<dynamic_extent, M>(0, row);
        auto b = qkv_matrix_view(weight, O, D).slice<N, dynamic_extent>(col, 0);
        auto out = qkv_matrix_view(dx, T, D).slice<N, M>(col, row);
        constexpr auto desc = matmul2d_descriptor(M, N);
        matmul2d<desc, execution_simdgroups<2>> op;
        op.run(a, b, out);
    } else {
        auto a = qkv_matrix_view(dy, T, O).slice<M, dynamic_extent>(row, 0);
        auto b = qkv_matrix_view(x, T, D).slice<N, dynamic_extent>(col, 0);
        auto out = qkv_matrix_view(dw, O, D).slice<N, M>(col, row);
        constexpr auto desc = matmul2d_descriptor(M, N, int(dynamic_extent), true, false, false);
        matmul2d<desc, execution_simdgroups<2>> op;
        op.run(a, b, out);
    }
}
"""


@cache
def _kernel():
    try:
        if not torch.backends.mps.is_available() or torch.backends.mps.get_name() != "Apple M5":
            return None
        kernel = torch.mps.compile_shader(_SOURCE).qkv_grad
        if kernel.thread_execution_width == 32 and kernel.max_threads_per_threadgroup >= 64:
            return kernel
    except (RuntimeError, OSError, SyntaxError, TypeError, AttributeError):
        pass
    return None


def _contiguous(tensor):
    return (tensor.layout == torch.strided and tensor.dtype == torch.float32 and tensor.is_contiguous()
            and not tensor.is_neg() and tensor.storage_offset() == 0)


def _transforming():
    return (_TRANSFORMS_ACTIVE is None or _TRANSFORMS_ACTIVE()
            or getattr(torch.autograd.forward_ad, "_current_level", 0) != -1)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, kernel):
        ctx.save_for_backward(x, weight)
        ctx.kernel = kernel
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        # Batched VJPs can wrap dy after the forward and hide its storage.
        # Saved-tensor hooks can restore x or weight in a different layout.
        if (torch.is_grad_enabled() or type(dy) not in _TENSOR_TYPES or dy.device != x.device
                or _transforming() or _IS_LEGACY_BATCHED is None or _IS_LEGACY_BATCHED(dy)
                or not (_contiguous(dy) and _contiguous(x) and _contiguous(weight))):
            # Retain dependence on both saved inputs for higher-order differentiation.
            with torch.autocast("mps", enabled=False):
                rows = dy.reshape(-1, weight.size(0))
                dx = (rows @ weight).view_as(x)
                dw = rows.T @ x.reshape(-1, x.size(-1))
            return dx, dw, None
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        rows, width = x.numel() // x.size(-1), x.size(-1)
        lanes = 64
        groups = ((rows + weight.size(0)) // 32) * (width // 64)
        ctx.kernel(dy, x, weight, dx, dw, rows, width, threads=groups * lanes, group_size=lanes)
        return dx, dw, None


def project(x, weight):
    if (type(x) not in _TENSOR_TYPES or type(weight) not in _TENSOR_TYPES
            or x.shape != _SHAPE or weight.shape != _WEIGHT_SHAPE or x.device != weight.device
            or not (x.requires_grad and weight.requires_grad and torch.is_grad_enabled())
            or not (_contiguous(x) and _contiguous(weight))
            or torch.is_autocast_enabled("mps") or _transforming()):
        return None
    kernel = _kernel()
    return _Projection.apply(x, weight, kernel) if kernel is not None else None
