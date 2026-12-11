"""Runtime BF16 FFN operator for the qualified M5 training workload."""

from contextvars import ContextVar
import os
from threading import Lock

from torch.nn import functional as F

from ._mps_bf16_ffn_shader import render
from ._mps_ffn_geometry import HIDDEN, PRODUCTS, SHAPE, launch_product
from ._mps_mlp_shader import HEADER
from ._optional import require_torch


torch = require_torch()
NATIVE, METAL = 0, 1
_TORCH_BUILD = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
_RUNTIME_FLAGS = (
    "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL", "TORCHINDUCTOR_EMULATE_PRECISION_CASTS",
    "TORCHINDUCTOR_EMULATE_PRECISION_CASTS_ON_SAVED_TENSORS", "TORCHINDUCTOR_USE_FAST_MATH",
)
_receipt = ContextVar("forest_p_bf16_ffn_receipt", default=None)
_setup_lock = Lock()
_attempted = False
_ops = None


def available():
    """Resolve the optional device capability before tracing a caller's model."""
    global _attempted, _ops
    with _setup_lock:
        if not _attempted:
            _attempted = True
            try:
                if (torch.version.git_version == _TORCH_BUILD and torch.backends.mps.is_available()
                        and torch.backends.mps.get_name() == "Apple M5"
                        and all(os.environ.get(name) is None for name in _RUNTIME_FLAGS)):
                    library = torch.mps.compile_shader(render(HEADER))
                    limits = [(getattr(library, name), params[-1]) for name, params in PRODUCTS.items()]
                    if all(op.thread_execution_width == 32 and op.max_threads_per_threadgroup >= 32 * tile.simdgroups
                           for op, tile in limits):
                        _ops = _register(library, *_load_native())
            except (RuntimeError, OSError, AttributeError, SyntaxError, TypeError):
                return False
        return _ops is not None


def _metal_forward(library, x, up, down):
    u, d = (t.resolve_neg().bfloat16() for t in (up, down))
    z = x.new_empty((*x.shape[:-1], HIDDEN))
    h = torch.empty_like(z)
    out = torch.empty_like(x)
    launch_product(library, "up", x.resolve_neg(), u, h, z)
    launch_product(library, "down", h, d, out)
    return out, z, h, u, d


def _metal_backward(library, dy, x, z, h, u, d):
    gradient = torch.empty_like(z)
    dx = torch.empty_like(x)
    du = torch.empty_like(u, dtype=torch.float32)
    dd = torch.empty_like(d, dtype=torch.float32)
    launch_product(library, "gate", dy, d, gradient, z)
    launch_product(library, "input_grad", gradient, u, dx)
    launch_product(library, "up_grad", gradient, x, du)
    launch_product(library, "down_grad", dy, h, dd)
    return dx, du, dd


def _read_route(token):
    if token.device.type != "cpu" or token.ndim != 0 or token.dtype != torch.int64:
        raise ValueError("The FFN route must be a CPU scalar int64 tensor.")
    branch = token.item()
    if branch not in (NATIVE, METAL):
        raise ValueError("Unknown FFN route.")
    return branch


def _register(library, native_forward, native_backward):
    ops = torch.library.Library("forest_p", "FRAGMENT")
    ops.define("mps_bf16_ffn_route(Tensor x, Tensor up, Tensor down, Tensor route) "
               "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)")
    ops.define("mps_bf16_ffn_route_backward(Tensor dy, Tensor x, Tensor z, Tensor h, Tensor u, Tensor d, Tensor route) "
               "-> (Tensor, Tensor, Tensor)")

    def forward(x, up, down, token):
        branch = _read_route(token)
        if branch == METAL:
            values = _metal_forward(library, x, up, down)
        else:
            values = native_forward(*(t.detach() for t in (x, up, down)))
        receipt = _receipt.get()
        if receipt is not None:
            receipt.append(branch)
        return (*values, torch.tensor(branch, dtype=torch.int64, device="cpu"))

    def backward(dy, x, z, h, u, d, token):
        branch = _read_route(token)
        # Saved-tensor hooks can restore equivalent values with a different layout.
        dy, x, z, h, u, d = (t.resolve_neg().contiguous() for t in (dy, x, z, h, u, d))
        if branch == METAL:
            return _metal_backward(library, dy, x, z, h, u, d)
        return native_backward(*(t.detach() for t in (dy, x, z, h, u, d)))

    ops.impl("mps_bf16_ffn_route", forward, "MPS")
    ops.impl("mps_bf16_ffn_route_backward", backward, "MPS")

    @torch.library.register_fake("forest_p::mps_bf16_ffn_route", lib=ops)
    def fake_forward(x, up, down, token):
        shape = (*x.shape[:-1], up.shape[0])
        return (torch.empty_like(x), x.new_empty(shape), x.new_empty(shape),
                torch.empty_like(up, dtype=torch.bfloat16), torch.empty_like(down, dtype=torch.bfloat16),
                torch.empty_like(token))

    @torch.library.register_fake("forest_p::mps_bf16_ffn_route_backward", lib=ops)
    def fake_backward(dy, x, z, h, u, d, token):
        return torch.empty_like(x), torch.empty_like(u, dtype=torch.float32), torch.empty_like(d, dtype=torch.float32)

    def setup(ctx, inputs, output):
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*output[1:])
        ctx.save_for_backward(*inputs[:3], *output[1:])

    def differentiate(ctx, dy, *_):
        if dy is None:
            return None, None, None, None
        x, up, down, *auxiliary = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Distinct views keep these derivatives local even when the caller
            # computes the activation from one of the weights.
            inputs = tuple(t.view_as(t) for t in (x, up, down))
            needs_grad = ctx.needs_input_grad[:3]
            active = [t for t, need in zip(inputs, needs_grad) if need]
            with torch.autocast("mps", enabled=False):
                activation, up_weight, down_weight = inputs
                z = F.linear(activation, up_weight.to(torch.bfloat16))
                out = F.linear(F.gelu(z), down_weight.to(torch.bfloat16))
                computed = iter(torch.autograd.grad(out, active, dy, create_graph=True))
            grads = tuple(next(computed) if need else None for need in needs_grad)
        else:
            grads = torch.ops.forest_p.mps_bf16_ffn_route_backward.default(dy, x, *auxiliary)
        return (*grads, None)

    torch.library.register_autograd("forest_p::mps_bf16_ffn_route", differentiate, setup_context=setup, lib=ops)
    return ops


_GELU = r"""
#include <metal_stdlib>
#include <c10/metal/special_math.h>

kernel void gelu_bf16(
    device bfloat* output,
    const device bfloat* preactivation,
    uint i [[thread_position_in_grid]]
) {
    const float x = float(preactivation[i]);
    const float half_x = x * 0.5f;
    const float erf_arg = x * 0.7071067811865476f;
    const float erf_term = c10::metal::erf(erf_arg) + 1.0f;
    output[i] = bfloat(half_x * erf_term);
}

kernel void gelu_backward_bf16(
    device bfloat* output,
    const device bfloat* incoming,
    const device bfloat* preactivation,
    uint i [[thread_position_in_grid]]
) {
    const float g = float(incoming[i]);
    const float x = float(preactivation[i]);
    const float erf_arg = x * 0.7071067811865476f;
    const float erf_term = c10::metal::erf(erf_arg) + 1.0f;
    const float cdf = erf_term * 0.5f;
    const float squared = x * x;
    const float exponent = squared * -0.5f;
    const float pdf = metal::precise::exp(exponent) * 0.3989422804014327f;
    const float weighted_pdf = x * pdf;
    const float slope = cdf + weighted_pdf;
    output[i] = bfloat(g * slope);
}
"""


def _load_native():
    """Bind just the pointwise library before the ordinary data-plane calls."""
    shader = torch.mps.compile_shader(_GELU)
    gelu = shader.gelu_bf16
    gelu_backward = shader.gelu_backward_bf16
    linear_backward = torch.ops.aten.linear_backward.default

    def forward(x, up, down):
        u = up.to(torch.bfloat16)
        d = down.to(torch.bfloat16)
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        z = x.new_empty((rows, u.shape[0]))
        torch.mm(flat, u.T, out=z)
        h = torch.empty_like(z)
        gelu(h, z, threads=z.numel())
        out = x.new_empty((rows, d.shape[0]))
        torch.mm(h, d.T, out=out)
        auxiliary_shape = (*x.shape[:-1], u.shape[0])
        return out.reshape_as(x), z.reshape(auxiliary_shape), h.reshape(auxiliary_shape), u, d

    def backward(dout, x, z, h, u, d):
        dh, dd, _ = linear_backward(h, dout, d, [True, True, False])
        dz = torch.empty_like(z)
        gelu_backward(dz, dh.contiguous(), z, threads=z.numel())
        dx, du, _ = linear_backward(x, dz, u, [True, True, False])
        return dx, du.float(), dd.float()

    # The Python method objects retain their Metal library.
    return forward, backward
