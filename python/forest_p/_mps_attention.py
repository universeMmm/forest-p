"""Packed, dropout-free causal self-attention for M5 training."""

import torch

from ._mps_attention_s512_shader import get_s512_kernels
from ._mps_attention_shader import get_kernels, get_short_kernel, get_variable_kernels


_S512_SHAPE = (4, 512, 3, 8, 64)


@torch.compiler.assume_constant_result
def _available():
    return get_kernels() is not None


@torch.compiler.assume_constant_result
def _variable_available():
    return get_variable_kernels() is not None


def _short_tile(length):
    if length == 128:
        return 32
    if 16 <= length < 128 and length % 16 == 0:
        return 16
    return None


def _compatible(qkv):
    if (qkv.device.type != "mps" or qkv.layout != torch.strided
            or qkv.dtype != torch.float32 or not qkv.is_contiguous() or qkv.ndim != 5):
        return False
    if qkv.size(0) == 16 and qkv.shape[2:] == (3, 4, 64):
        tile = _short_tile(qkv.size(1))
        return tile is not None and _available() and (tile == 32 or _variable_available())
    return 1 <= qkv.size(0) <= 4 and qkv.shape[1:] == (512, 3, 8, 64) and _available()


def supports(qkv):
    return _compatible(qkv) and not torch.is_autocast_enabled("mps")


@torch.compiler.assume_constant_result
def _s512_available():
    return get_s512_kernels() is not None


def s512_training(qkv):
    # Called only after the public FP32 and current-route checks.
    return (qkv.shape == _S512_SHAPE and qkv.requires_grad
            and torch.is_grad_enabled() and _s512_available())


def _scores(packed, dout, prob=None):
    b, s, _, h, _ = packed.shape
    blocks = s // 32
    backward = int(prob is not None)
    data = packed.new_empty((b, h, s, s))
    lib = get_kernels()
    lib.scores(packed, dout, data, s, h, backward,
               threads=(blocks * 32, blocks, b * h), group_size=(32, 1, 1))
    lib.normalize(data, data if prob is None else prob, s, backward,
                  threads=b * h * s * 32, group_size=128)
    return data


def _short_scores(kernel, packed, dout, prob, scores, output, *, backward):
    b, s, _, h, _ = packed.shape
    kernel(packed, dout, prob, scores, output, h, int(backward), s,
           threads=(128, s // _short_tile(s), b * h), group_size=(128, 1, 1))


def _short_kernel(length):
    tile = _short_tile(length)
    if tile == 16:
        return get_variable_kernels().short_scores
    return get_short_kernel() if tile == 32 else None


def _forward(x):
    if not _compatible(x):
        raise ValueError("Unsupported packed MPS attention input")
    b, s, _, h, d = x.shape
    x = x.resolve_neg()
    y = x.new_empty((b, s, h, d))
    if (kernel := _short_kernel(s)) is not None:
        prob = x.new_empty((b, h, s, s))
        _short_scores(kernel, x, x, prob, prob, y, backward=False)
        return y, prob
    prob = _scores(x, x)
    get_kernels().product(x, x, prob, prob, y, s, h, 0, threads=(64, s // 32, b * h),
                          group_size=(64, 1, 1))
    return y, prob


def _forward_s512(x):
    if x.shape != _S512_SHAPE or not _compatible(x):
        raise ValueError("Unsupported packed S512 MPS attention input")
    kernels = get_s512_kernels()
    if kernels is None:
        return _forward(x)
    x = x.resolve_neg()
    y = x.new_empty((4, 512, 8, 64))
    prob = x.new_empty((4, 8, 512, 512))
    kernels[0](x, prob, y, threads=(128, 32, 32), group_size=(128, 1, 1))
    return y, prob


def _backward_kernel(dout, x, prob, *, s512=False):
    if not _compatible(x):
        raise ValueError("Unsupported saved MPS attention input")
    b, s, _, h, d = x.shape
    if (dout.shape != (b, s, h, d) or prob.shape != (b, h, s, s)
            or not (prob.device == dout.device == x.device and prob.dtype == dout.dtype == x.dtype)
            or dout.layout != torch.strided or prob.layout != torch.strided or not prob.is_contiguous()):
        raise ValueError("Invalid MPS attention gradient or probabilities")
    x, dout, prob = x.resolve_neg(), dout.resolve_neg().contiguous(), prob.resolve_neg()
    kernels = get_s512_kernels() if s512 and x.shape == _S512_SHAPE else None
    if kernels is not None:
        ds = torch.empty_like(prob)
        kernels[1](x, dout, prob, ds, 1, threads=(128, 32, 32), group_size=(128, 1, 1))
    elif (kernel := _short_kernel(s)) is not None:
        ds = torch.empty_like(prob)
        _short_scores(kernel, x, dout, prob, ds, dout, backward=True)
    else:
        ds = _scores(x, dout, prob)
    dx = torch.empty_like(x)
    tile = _short_tile(s) or 32
    lib = get_variable_kernels() if tile == 16 else get_kernels()
    lib.product(x, dout, ds, prob, dx, s, h, 1, threads=(3 * 64, s // tile, b * h),
                          group_size=(64, 1, 1))
    return dx


def _backward_kernel_s512(dout, x, prob):
    return _backward_kernel(dout, x, prob, s512=True)


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_packed_causal_attention(Tensor x) -> (Tensor, Tensor)")
_OPS.define("mps_packed_causal_attention_backward(Tensor dout, Tensor x, Tensor prob) -> Tensor")
_OPS.impl("mps_packed_causal_attention", _forward, "MPS")
_OPS.impl("mps_packed_causal_attention_backward", _backward_kernel, "MPS")
_OPS.define("mps_packed_causal_attention_s512(Tensor x) -> (Tensor, Tensor)")
_OPS.define("mps_packed_causal_attention_s512_backward(Tensor dout, Tensor x, Tensor prob) -> Tensor")
_OPS.impl("mps_packed_causal_attention_s512", _forward_s512, "MPS")
_OPS.impl("mps_packed_causal_attention_s512_backward", _backward_kernel_s512, "MPS")


@torch.library.register_fake("forest_p::mps_packed_causal_attention_s512")
@torch.library.register_fake("forest_p::mps_packed_causal_attention")
def _fake_forward(x):
    b, s, _, h, d = x.shape
    return x.new_empty((b, s, h, d)), x.new_empty((b, h, s, s))


@torch.library.register_fake("forest_p::mps_packed_causal_attention_s512_backward")
@torch.library.register_fake("forest_p::mps_packed_causal_attention_backward")
def _fake_backward(dout, x, prob):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    x, = inputs
    _, prob = output
    ctx.mark_non_differentiable(prob)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, prob)


def _differentiate(ctx, dout, backward):
    if dout is None:
        return None
    x, prob = ctx.saved_tensors
    if torch.is_grad_enabled():
        from . import packed_causal_attention

        with torch.autocast("mps", enabled=False):
            out = packed_causal_attention(x, enabled=False)
            return torch.autograd.grad(out, x, dout, create_graph=True)[0]
    # Saved-tensor hooks may restore the same values with different strides.
    return backward(dout, x.contiguous(), prob.contiguous())


def _backward(ctx, dout, _):
    return _differentiate(ctx, dout, torch.ops.forest_p.mps_packed_causal_attention_backward.default)


def _backward_s512(ctx, dout, _):
    return _differentiate(ctx, dout, torch.ops.forest_p.mps_packed_causal_attention_s512_backward.default)


torch.library.register_autograd("forest_p::mps_packed_causal_attention", _backward, setup_context=_setup_context)
torch.library.register_autograd("forest_p::mps_packed_causal_attention_s512", _backward_s512,
                                setup_context=_setup_context)
