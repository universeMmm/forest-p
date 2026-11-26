"""Packed, dropout-free causal self-attention for M5 training."""

import torch

from ._mps_attention_shader import get_kernels


@torch.compiler.assume_constant_result
def _available():
    return get_kernels() is not None


def _compatible(qkv):
    return (qkv.device.type == "mps" and qkv.layout == torch.strided
            and qkv.dtype == torch.float32 and qkv.is_contiguous()
            and qkv.ndim == 5 and 1 <= qkv.size(0) <= 4
            and qkv.shape[1:] == (512, 3, 8, 64) and _available())


def supports(qkv):
    return _compatible(qkv) and not torch.is_autocast_enabled("mps")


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


def _forward(x):
    if not _compatible(x):
        raise ValueError("Unsupported packed MPS attention input")
    b, s, _, h, d = x.shape
    x = x.resolve_neg()
    prob = _scores(x, x)
    y = x.new_empty((b, s, h, d))
    get_kernels().product(x, x, prob, prob, y, s, h, 0, threads=(64, s // 32, b * h),
                          group_size=(64, 1, 1))
    return y, prob


def _backward_kernel(dout, x, prob):
    if not _compatible(x):
        raise ValueError("Unsupported saved MPS attention input")
    b, s, _, h, d = x.shape
    if (dout.shape != (b, s, h, d) or prob.shape != (b, h, s, s)
            or not (prob.device == dout.device == x.device and prob.dtype == dout.dtype == x.dtype)
            or dout.layout != torch.strided or prob.layout != torch.strided or not prob.is_contiguous()):
        raise ValueError("Invalid MPS attention gradient or probabilities")
    x, dout, prob = x.resolve_neg(), dout.resolve_neg().contiguous(), prob.resolve_neg()
    ds = _scores(x, dout, prob)
    dx = torch.empty_like(x)
    get_kernels().product(x, dout, ds, prob, dx, s, h, 1, threads=(3 * 64, s // 32, b * h),
                          group_size=(64, 1, 1))
    return dx


_OPS = torch.library.Library("forest_p", "FRAGMENT")
_OPS.define("mps_packed_causal_attention(Tensor x) -> (Tensor, Tensor)")
_OPS.define("mps_packed_causal_attention_backward(Tensor dout, Tensor x, Tensor prob) -> Tensor")
_OPS.impl("mps_packed_causal_attention", _forward, "MPS")
_OPS.impl("mps_packed_causal_attention_backward", _backward_kernel, "MPS")


@torch.library.register_fake("forest_p::mps_packed_causal_attention")
def _fake_forward(x):
    b, s, _, h, d = x.shape
    return x.new_empty((b, s, h, d)), x.new_empty((b, h, s, s))


@torch.library.register_fake("forest_p::mps_packed_causal_attention_backward")
def _fake_backward(dout, x, prob):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    x, = inputs
    _, prob = output
    ctx.mark_non_differentiable(prob)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, prob)


def _backward(ctx, dout, _):
    if dout is None:
        return None
    x, prob = ctx.saved_tensors
    if torch.is_grad_enabled():
        from . import packed_causal_attention

        with torch.autocast("mps", enabled=False):
            out = packed_causal_attention(x, enabled=False)
            return torch.autograd.grad(out, x, dout, create_graph=True)[0]
    return torch.ops.forest_p.mps_packed_causal_attention_backward.default(dout, x, prob)


torch.library.register_autograd("forest_p::mps_packed_causal_attention", _backward, setup_context=_setup_context)
