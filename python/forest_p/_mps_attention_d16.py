"""Packed FP32 causal self-attention for 48 tokens and four D16 heads on M5."""

from functools import cache

import torch

from . import _mps_attention as _attention


SEQUENCE, HEADS, HEAD_WIDTH, TILE = 48, 4, 16, 16
SCORE_GROUP, PRODUCT_GROUP = 128, 32


@cache
def get_kernels():
    get_name = getattr(torch.backends.mps, "get_name", None)
    compile_shader = getattr(torch.mps, "compile_shader", None)
    if get_name is None or compile_shader is None or not torch.backends.mps.is_available():
        return None
    try:
        if get_name() != "Apple M5":
            return None
        from ._mps_attention_d16_shader import SOURCE

        library = compile_shader(SOURCE)
        for kernel, group in ((library.short_scores, SCORE_GROUP), (library.product, PRODUCT_GROUP)):
            if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < group:
                return None
        return library
    except (RuntimeError, OSError, AttributeError, SyntaxError, TypeError):
        return None


@torch.compiler.assume_constant_result
def _available():
    return get_kernels() is not None


def _compatible(packed):
    return (packed.device.type == "mps" and packed.layout == torch.strided and packed.dtype == torch.float32
            and packed.ndim == 5 and packed.shape[1:] == (SEQUENCE, 3, HEADS, HEAD_WIDTH)
            and 1 <= packed.shape[0] <= 16 and packed.is_contiguous())


def supports(packed):
    return _compatible(packed) and not torch.is_autocast_enabled("mps") and _available()


def _short_scores(library, packed, dout, prob, scores, output, *, backward):
    library.short_scores(packed, dout, prob, scores, output, int(backward),
                         threads=(SCORE_GROUP, SEQUENCE // TILE, packed.shape[0] * HEADS),
                         group_size=(SCORE_GROUP, 1, 1))


def _forward(packed):
    if not supports(packed):
        raise ValueError("Unsupported packed MPS D16 attention input")
    packed = packed.resolve_neg()
    batch = packed.shape[0]
    output = packed.new_empty((batch, SEQUENCE, HEADS, HEAD_WIDTH))
    prob = packed.new_empty((batch, HEADS, SEQUENCE, SEQUENCE))
    _short_scores(get_kernels(), packed, packed, prob, prob, output, backward=False)
    return output, prob


def _backward_kernel(dout, packed, prob):
    if not _compatible(packed) or not _available():
        raise ValueError("Unsupported saved packed MPS D16 attention input")
    batch = packed.shape[0]
    if (dout.shape != (batch, SEQUENCE, HEADS, HEAD_WIDTH) or prob.shape != (batch, HEADS, SEQUENCE, SEQUENCE)
            or not (prob.device == dout.device == packed.device and prob.dtype == dout.dtype == packed.dtype)
            or dout.layout != torch.strided or prob.layout != torch.strided or not prob.is_contiguous()):
        raise ValueError("Invalid MPS D16 attention gradient or probabilities")
    packed, dout, prob = packed.resolve_neg(), dout.resolve_neg().contiguous(), prob.resolve_neg()
    ds, dqkv = torch.empty_like(prob), torch.empty_like(packed)
    library = get_kernels()
    _short_scores(library, packed, dout, prob, ds, dout, backward=True)
    library.product(packed, dout, ds, prob, dqkv, threads=(3 * PRODUCT_GROUP, SEQUENCE // TILE, batch * HEADS),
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
