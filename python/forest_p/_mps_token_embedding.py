"""Ordered FP32 weight gradients for the measured Apple M5 token embedding."""

from functools import cache

import torch
from torch.nn import functional as F


SHAPE = (4, 512, 512)
WEIGHT_SHAPE = (65, 512)
WORDS = 64

METAL = r"""
#include <metal_stdlib>
using namespace metal;

kernel void build_masks(
    device const long* ids,
    device uint* masks,
    uint index [[thread_position_in_grid]]
) {
    if (index >= 65 * 64) return;
    const uint token = index / 64;
    const uint first = (index % 64) * 32;
    uint word = 0;
    for (uint bit = 0; bit < 32; ++bit) {
        if (ids[first + bit] == long(token)) word |= 1u << bit;
    }
    masks[index] = word;
}

kernel void reduce_masks(
    device const float* dy,
    device const uint* masks,
    device float* gradient,
    uint index [[thread_position_in_grid]]
) {
    if (index >= 65 * 512) return;
    const uint token = index / 512;
    const uint channel = index % 512;
    float sum = 0.0f;
    for (uint word = 0; word < 64; ++word) {
        uint remaining = masks[token * 64 + word];
        while (remaining != 0) {
            const uint next = ctz(remaining);
            const uint row = word * 32 + next;
            sum += dy[row * 512 + channel];
            remaining &= remaining - 1;
        }
    }
    gradient[index] = sum;
}
"""


@cache
def _library():
    try:
        if not torch.backends.mps.is_available() or torch.backends.mps.get_name() != "Apple M5":
            return None
        lib = torch.mps.compile_shader(METAL)
        for name, threads in (("build_masks", 128), ("reduce_masks", 128)):
            kernel = getattr(lib, name)
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < threads:
                return None
        return lib
    except (RuntimeError, OSError, SyntaxError, TypeError, AttributeError):
        return None


@torch.compiler.assume_constant_result
def _available():
    return _library() is not None


def supports(indices, weight):
    return (weight.device.type == "mps" and indices.device == weight.device
            and indices.layout == weight.layout == torch.strided
            and indices.dtype == torch.long and weight.dtype == torch.float32
            and indices.shape == SHAPE[:-1] and weight.shape == WEIGHT_SHAPE and _available())


def _reduce(grad, indices, lib):
    vocab, width = WEIGHT_SHAPE
    masks = torch.empty((vocab, WORDS), dtype=torch.int32, device=indices.device)
    result = grad.new_empty(WEIGHT_SHAPE)
    lib.build_masks(indices.resolve_neg().contiguous(), masks, threads=vocab * WORDS, group_size=128)
    lib.reduce_masks(grad.resolve_neg().contiguous(), masks, result, threads=vocab * width, group_size=128)
    return result


def _backward(grad, indices):
    if not (grad.device.type == "mps" and grad.device == indices.device
            and grad.layout == indices.layout == torch.strided
            and grad.dtype == torch.float32 and indices.dtype == torch.long
            and grad.shape == SHAPE and indices.shape == SHAPE[:-1]):
        raise ValueError("Unsupported MPS token embedding gradient or indices")
    lib = _library()
    if lib is None:
        return torch.ops.aten.embedding_dense_backward.default(grad, indices, WEIGHT_SHAPE[0], -1, False)
    return _reduce(grad, indices, lib)


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_ordered_embedding_backward(Tensor grad, Tensor indices) -> Tensor")
_OPS.impl("mps_ordered_embedding_backward", _backward, "MPS")


@torch.library.register_fake("forest_p::mps_ordered_embedding_backward")
def _fake_backward(grad, indices):
    return grad.new_empty(WEIGHT_SHAPE)


def _setup_context(ctx, inputs, output):
    _, indices = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(indices)


def _double_backward(ctx, grad_weight):
    if grad_weight is None:
        return None, None
    indices, = ctx.saved_tensors
    return F.embedding(indices, grad_weight), None


torch.library.register_autograd("forest_p::mps_ordered_embedding_backward",
                                _double_backward, setup_context=_setup_context)


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(indices, weight):
        return F.embedding(indices, weight)

    @staticmethod
    def setup_context(ctx, inputs, output):
        indices, _ = inputs
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None
        indices, = ctx.saved_tensors
        return None, torch.ops.forest_p.mps_ordered_embedding_backward.default(grad, indices)


def embedding(indices, weight):
    return _Embedding.apply(indices, weight)
