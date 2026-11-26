"""Apple Silicon residual RMSNorm. Metal dispatch goes through PyTorch's MPS stream."""

import math
import platform
import sys
from functools import cache

import torch

from ._mps_shader import SOURCE, TILED_256


_TYPES = {torch.float32: "float", torch.bfloat16: "bfloat"}
_PAIRS = ((torch.float32, torch.float32), (torch.bfloat16, torch.float32),
          (torch.bfloat16, torch.bfloat16))


@cache
def _library(dtype, weight_dtype):
    source = SOURCE.replace("ACTIVATION_TYPE", _TYPES[dtype]).replace("WEIGHT_TYPE", _TYPES[weight_dtype])
    try:
        lib = torch.mps.compile_shader(source)
        for kernel in (lib.rms_forward, lib.rms_backward):
            if kernel.thread_execution_width != 32:
                return None, "The Metal row reduction requires a 32-lane SIMD group."
        return lib, None
    except (RuntimeError, AttributeError, TypeError) as error:
        return None, str(error)


@cache
def _tiled_256_library():
    try:
        lib = torch.mps.compile_shader(TILED_256)
        kernel = lib.rms_backward_256
        if kernel.thread_execution_width == 32 and kernel.max_threads_per_threadgroup >= 256:
            return lib
    except (RuntimeError, SyntaxError, AttributeError, TypeError):
        pass
    return None


def _use_tiled_256(x, rows, width):
    if width == 256 and rows >= 128 and x.dtype == torch.float32:
        return _tiled_256_library()
    return None


@cache
def _availability():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return (), "The Metal backend requires Apple Silicon on macOS."
    if not torch.backends.mps.is_available():
        return (), "PyTorch cannot access an MPS device."
    if not callable(getattr(torch.mps, "compile_shader", None)):
        return (), "This PyTorch build lacks torch.mps.compile_shader."
    pairs = tuple(pair for pair in _PAIRS if _library(*pair)[0] is not None)
    return pairs, None if pairs else _library(torch.float32, torch.float32)[1]


@torch.compiler.assume_constant_result
def _supported_pairs():
    return _availability()[0]


def mps_backend_info():
    pairs, reason = _availability()
    return {
        "available": bool(torch.backends.mps.is_available()),
        "device_supported": bool(pairs),
        "dtypes": list(dict.fromkeys(str(dtype).split(".")[-1] for dtype, _ in pairs)),
        "reason": reason,
    }


def _valid_base(x, weight):
    return (x.device.type == "mps" and x.device == weight.device
            and x.layout == weight.layout == torch.strided
            and x.is_contiguous() and weight.is_contiguous()
            and x.ndim >= 1 and 1 <= x.shape[-1] <= 1024
            and weight.shape == (x.shape[-1],)
            and 0 < x.numel() <= 2**31 - 1 and x.numel() // x.shape[-1] <= (2**32 - 1) // 32
            and (x.dtype, weight.dtype) in _supported_pairs())


def mps_supports(x, residual, weight, eps):
    return (_valid_base(x, weight) and x.device == residual.device
            and x.shape == residual.shape and x.dtype == residual.dtype
            and residual.layout == torch.strided and residual.is_contiguous()
            and math.isfinite(eps) and eps >= 0)


def _forward(x, residual, weight, eps):
    if not mps_supports(x, residual, weight, eps):
        raise ValueError("Unsupported Metal residual RMSNorm input, shape, dtype or epsilon")
    width = x.shape[-1]
    rows = x.numel() // width
    normalized = torch.empty_like(x)
    summed = torch.empty_like(x)
    inv = x.new_empty(rows, dtype=torch.float32)
    lib, _ = _library(x.dtype, weight.dtype)
    lib.rms_forward(x, residual, weight, normalized, summed, inv, width, eps, threads=rows * 32, group_size=32)
    return normalized, summed, inv


def _backward_kernel(dy, ds, summed, weight, inv):
    if not _valid_base(summed, weight):
        raise ValueError("Unsupported Metal backward activation or weight")
    width = summed.shape[-1]
    rows = summed.numel() // width
    if (inv.device != summed.device or inv.dtype != torch.float32 or inv.shape != (rows,)
            or inv.layout != torch.strided or not inv.is_contiguous()):
        raise ValueError("Metal backward requires one contiguous FP32 inverse RMS per row")
    for grad in (dy, ds):
        if grad is not None and (grad.device != summed.device or grad.dtype != summed.dtype
                                 or grad.shape != summed.shape or grad.layout != torch.strided):
            raise ValueError("Metal upstream gradients must match the activation")
    dy = dy.contiguous()
    dx = torch.empty_like(summed)
    dskip = dy if ds is None else ds.contiguous()
    tiled = _use_tiled_256(summed, rows, width)
    if tiled is not None:
        groups = (rows + 15) // 16
        partial = weight.new_empty((groups, width), dtype=torch.float32)
        tiled.rms_backward_256(dy, dskip, summed, weight, inv, dx, partial, rows,
                               int(ds is not None), threads=groups * 256, group_size=256)
        return dx, partial.sum(0)
    partial = weight.new_empty(((rows + 63) // 64, width), dtype=torch.float32)
    lib, _ = _library(summed.dtype, weight.dtype)
    lib.rms_backward(dy, dskip, summed, weight, inv, dx, width,
                     int(ds is not None), threads=rows * 32, group_size=32)
    lib.rms_weight_partial(dy, summed, inv, partial, rows, width, threads=partial.numel())
    return dx, partial.sum(0).to(weight.dtype)


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)")
_OPS.define("mps_residual_rms_norm_backward(Tensor dy, Tensor? ds, Tensor summed, Tensor weight, Tensor inv) "
            "-> (Tensor, Tensor)")
_OPS.impl("mps_residual_rms_norm", _forward, "MPS")
_OPS.impl("mps_residual_rms_norm_backward", _backward_kernel, "MPS")


@torch.library.register_fake("forest_p::mps_residual_rms_norm")
def _fake_forward(x, residual, weight, eps):
    inv = x.new_empty((x.numel() // x.shape[-1],), dtype=torch.float32)
    return x.new_empty(x.shape), x.new_empty(x.shape), inv


@torch.library.register_fake("forest_p::mps_residual_rms_norm_backward")
def _fake_backward(dy, ds, summed, weight, inv):
    return summed.new_empty(summed.shape), weight.new_empty(weight.shape)


def _setup_context(ctx, inputs, output):
    _, _, weight, _ = inputs
    _, summed, inv = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(inv)
    ctx.save_for_backward(summed, weight, inv)


def _backward(ctx, dy, ds, _grad_inv):
    if dy is None:
        return ds, ds, None, None
    summed, weight, inv = ctx.saved_tensors
    dx, dw = torch.ops.forest_p.mps_residual_rms_norm_backward.default(dy, ds, summed, weight, inv)
    return dx, dx, dw, None


torch.library.register_autograd("forest_p::mps_residual_rms_norm", _backward, setup_context=_setup_context)


def mps_residual_rms_norm(x, residual, weight, eps):
    y, s, _ = torch.ops.forest_p.mps_residual_rms_norm.default(x, residual, weight, eps)
    return y, s
