"""Packed FP32 causal attention for 32, 48 or 64 tokens and four D16 heads on M5."""

from functools import cache

import torch

from . import _mps_attention as _attention


SEQUENCE, HEADS, HEAD_WIDTH, TILE = 48, 4, 16, 16
SUPPORTED_LENGTHS = (SEQUENCE, 32, 64)
SCORE_GROUP, PRODUCT_GROUP = 128, 32


@cache
def _get_kernels(sequence):
    get_name = getattr(torch.backends.mps, "get_name", None)
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if get_name is None or compile_shader is None or not torch.backends.mps.is_available():
        return None
    try:
        if get_name() != "Apple M5":
            return None
        from ._mps_attention_d16_shader import SOURCE

        source = SOURCE
        if sequence != SEQUENCE:
            marker = "    kSequence = 48,"
            if source.count(marker) != 1:
                return None
            source = source.replace(marker, f"    kSequence = {sequence},", 1)
        library = compile_shader(source)
        for kernel, group in ((library.short_scores, SCORE_GROUP), (library.product, PRODUCT_GROUP)):
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < group:
                return None
        return library
    except (RuntimeError, OSError, AttributeError, SyntaxError, TypeError):
        return None


def get_kernels(sequence=SEQUENCE):
    return _get_kernels(sequence) if sequence in SUPPORTED_LENGTHS else None


# Keep cache inspection available and share the S48 entry between both call forms.
get_kernels.cache_info = _get_kernels.cache_info
get_kernels.cache_clear = _get_kernels.cache_clear


@torch.compiler.assume_constant_result
def _available(sequence=SEQUENCE):
    return get_kernels(sequence) is not None


def _supported_length(packed):
    if (packed.device.type != "mps" or packed.layout != torch.strided or packed.dtype != torch.float32
            or packed.ndim != 5 or packed.shape[2:] != (3, HEADS, HEAD_WIDTH)
            or not 1 <= packed.shape[0] <= 32 or not packed.is_contiguous()):
        return None
    # The literal return value stays concrete when Dynamo guards a symbolic shape.
    for sequence in SUPPORTED_LENGTHS:
        if packed.size(1) == sequence:
            return sequence
    return None


def supports(packed):
    sequence = _supported_length(packed)
    return sequence is not None and not torch.is_autocast_enabled("mps") and _available(sequence)


def _short_scores(library, packed, dout, prob, scores, output, *, backward):
    batch, sequence = packed.shape[:2]
    library.short_scores(packed, dout, prob, scores, output, int(backward),
                         threads=(SCORE_GROUP, sequence // TILE, batch * HEADS),
                         group_size=(SCORE_GROUP, 1, 1))


def _forward(packed):
    sequence = _supported_length(packed)
    if sequence is None or torch.is_autocast_enabled("mps") or (library := get_kernels(sequence)) is None:
        raise ValueError("Unsupported packed MPS D16 attention input")
    packed = packed.resolve_neg()
    batch = packed.shape[0]
    output = packed.new_empty((batch, sequence, HEADS, HEAD_WIDTH))
    prob = packed.new_empty((batch, HEADS, sequence, sequence))
    _short_scores(library, packed, packed, prob, prob, output, backward=False)
    return output, prob


def _backward_kernel(dout, packed, prob):
    sequence = _supported_length(packed)
    if sequence is None or (library := get_kernels(sequence)) is None:
        raise ValueError("Unsupported saved packed MPS D16 attention input")
    batch = packed.shape[0]
    if (dout.shape != (batch, sequence, HEADS, HEAD_WIDTH) or prob.shape != (batch, HEADS, sequence, sequence)
            or not (prob.device == dout.device == packed.device and prob.dtype == dout.dtype == packed.dtype)
            or dout.layout != torch.strided or prob.layout != torch.strided or not prob.is_contiguous()):
        raise ValueError("Invalid MPS D16 attention gradient or probabilities")
    packed, dout, prob = packed.resolve_neg(), dout.resolve_neg().contiguous(), prob.resolve_neg()
    ds, dqkv = torch.empty_like(prob), torch.empty_like(packed)
    _short_scores(library, packed, dout, prob, ds, dout, backward=True)
    library.product(packed, dout, ds, prob, dqkv, threads=(3 * PRODUCT_GROUP, sequence // TILE, batch * HEADS),
                    group_size=(PRODUCT_GROUP, 1, 1))
    return dqkv


def _backward(ctx, dout, prob_grad):
    if dout is None or torch.is_grad_enabled():
        return _attention._backward(ctx, dout, prob_grad)
    packed, prob = ctx.saved_tensors
    return torch.ops.forest_p.mps_packed_causal_attention_d16_backward.default(dout, packed, prob)


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_packed_causal_attention_d16(Tensor packed) -> (Tensor, Tensor)")
_OPS.define("mps_packed_causal_attention_d16_backward(Tensor dout, Tensor packed, Tensor prob) -> Tensor")
_OPS.impl("mps_packed_causal_attention_d16", _forward, "MPS")
_OPS.impl("mps_packed_causal_attention_d16_backward", _backward_kernel, "MPS")
torch.library.register_fake("forest_p::mps_packed_causal_attention_d16")(_attention._fake_forward)
torch.library.register_fake("forest_p::mps_packed_causal_attention_d16_backward")(_attention._fake_backward)
torch.library.register_autograd("forest_p::mps_packed_causal_attention_d16", _backward,
                                setup_context=_attention._setup_context)
