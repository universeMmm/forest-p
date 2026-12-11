"""PyTorch training operators for CPU, Apple Silicon and NVIDIA GPUs."""

import math
import os
import re

import torch
from torch.nn import functional as F

from . import select_device
from ._backend import EXTENSION_LOADED, backend_info as _cuda_info, supported_devices
from ._orchestration import prefer_fused as _step_preference
from ._orchestration import _active
from . import _automatic_training as _automatic


# Dynamo gained guards for ContextVar.get in 2.14. A graph without those
# guards could cache one step's choice across subsequent training steps.
def _legacy_preference(name, device):
    if torch.compiler.is_compiling():
        return True
    return _step_preference(name, device)


_version = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
prefer_fused = _step_preference if tuple(map(int, _version.groups())) >= (2, 14) else _legacy_preference
_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)


def _uses_autograd_transforms():
    # The custom operators register reverse-mode gradients without the transform rules.
    return (_TRANSFORMS_ACTIVE is None or _TRANSFORMS_ACTIVE()
            or getattr(torch.autograd.forward_ad, "_current_level", 0) != -1)


def _route(name, tensor, parameter=None, *inputs):
    compiled = torch.compiler.is_compiling()
    if compiled and prefer_fused is _legacy_preference:
        return True
    explicit = _active.get()
    if explicit is not None and explicit.open:
        return prefer_fused(name, tensor.device)
    if _automatic.static_dispatch:
        return True
    if not torch.is_grad_enabled():
        return True
    if compiled and parameter is not None and not isinstance(parameter, torch.nn.Parameter):
        # Dynamo's identity guard requires a parameter or an external graph input.
        parameter = None
    return _automatic.automatic_preference(name, tensor, parameter, compiled, inputs)


def _evaluation_boundary():
    if _automatic.static_dispatch:
        return
    compiled = torch.compiler.is_compiling()
    if not compiled or prefer_fused is not _legacy_preference:
        _automatic.interrupt_evaluation(compiled)


_mps_mlp_scaled_half = None
if torch.backends.mps.is_built() and os.environ.get('FOREST_P_MPS_FFN_SCALED_FP16') == "1":
    from . import _mps_mlp_scaled_half

# Register Metal dispatch only in a build of PyTorch that includes MPS.
if torch.backends.mps.is_built():
    from . import _mps, _mps_attention, _mps_attention_d16, _mps_mlp, _mps_plain_norm, _mps_qkv
else:
    _mps = None
    _mps_attention = None
    _mps_attention_d16 = None
    _mps_mlp = None
    _mps_plain_norm = None
    _mps_qkv = None


if EXTENSION_LOADED:
    from . import _registration  # register fake tensors and autograd after loading the library


def gelu_mlp(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    enabled: bool = True,
) -> torch.Tensor:
    """Apply two bias-free linear projections with exact GELU between them.

    Pass the existing linear weights in (out_features, in_features) order.
    Supported MPS FP32 training shapes use Metal. Other inputs and enabled=False
    use the corresponding PyTorch layers on the input device.
    """
    if enabled and not torch.is_grad_enabled():
        _evaluation_boundary()
    if (enabled and x.device.type == "mps" and _mps_mlp is not None
            and torch.is_grad_enabled()
            and (x.requires_grad or up_weight.requires_grad or down_weight.requires_grad)
            and not _uses_autograd_transforms()
            and not torch.is_autocast_enabled("mps") and _mps_mlp.supports(x, up_weight, down_weight)
            and _route("gelu_mlp", x, up_weight if up_weight.requires_grad else
                       down_weight if down_weight.requires_grad else None, up_weight, down_weight)):
        if (_mps_mlp_scaled_half is not None and x.shape == _mps_mlp_scaled_half.SHAPE and x.requires_grad
                and up_weight.requires_grad and down_weight.requires_grad and _mps_mlp_scaled_half.available()):
            return _mps_mlp_scaled_half.gelu_mlp(x, up_weight, down_weight)
        out, _, _ = torch.ops.forest_p.mps_gelu_mlp.default(x, up_weight, down_weight)
        return out
    return F.linear(F.gelu(F.linear(x, up_weight)), down_weight)


def qkv_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    enabled: bool = True,
) -> torch.Tensor:
    """Apply a bias-free packed QKV projection with a weight of shape [3 * width, width].

    On Apple M5, eligible eager FP32 training uses one Metal dispatch for the
    input and weight gradients. The forward and other training configurations
    use the native PyTorch linear operator.
    """
    if (enabled and _mps_qkv is not None and not torch.compiler.is_compiling()
            and x.device.type == "mps"):
        projected = _mps_qkv.project(x, weight)
        if projected is not None:
            return projected
    return F.linear(x, weight)


def packed_causal_attention(qkv: torch.Tensor, *, enabled: bool = True) -> torch.Tensor:
    """Apply causal self-attention with the standard scale and zero dropout.

    Input axes are [batch, sequence, 3, heads, head_dim] in query, key, value
    order. The contiguous output has axes [batch, sequence, heads, head_dim].
    """
    if qkv.ndim != 5 or qkv.size(2) != 3:
        raise ValueError("Expected packed QKV with shape [batch, sequence, 3, heads, head_dim]")
    if enabled and not torch.is_grad_enabled():
        _evaluation_boundary()
    if enabled and qkv.device.type == "mps" and not _uses_autograd_transforms():
        if (_mps_attention is not None and _mps_attention.supports(qkv)
                and (not qkv.requires_grad or _route("packed_causal_attention", qkv))):
            if _mps_attention.s512_training(qkv):
                out, _ = torch.ops.forest_p.mps_packed_causal_attention_s512.default(qkv)
            else:
                out, _ = torch.ops.forest_p.mps_packed_causal_attention.default(qkv)
            return out
        if (_mps_attention_d16 is not None and _mps_attention_d16.supports(qkv)
                and (not qkv.requires_grad or _route("packed_causal_attention", qkv))):
            out, _ = torch.ops.forest_p.mps_packed_causal_attention_d16.default(qkv)
            return out
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    return out.transpose(1, 2).contiguous()


def backend_info(device: str | torch.device | None = None) -> dict:
    """Report the selected device and implementation. No argument retains the 0.1 CUDA query."""
    selected = select_device("cuda" if device is None else device)
    if selected.type == "cuda":
        info = _cuda_info(selected.index)
        available = info["cuda_available"] and (
            selected.index is None or selected.index < torch.cuda.device_count()
        )
        return dict(info, device=str(selected), available=available,
                    implementation="cuda" if info["device_supported"] else "pytorch")
    if selected.type == "mps":
        if _mps is None or selected.index not in (None, 0):
            info = dict(available=False, device_supported=False, dtypes=[],
                        reason="This PyTorch build or device index does not provide Apple MPS.")
        else:
            info = _mps.mps_backend_info()
        return dict(info, device=str(selected), torch_version=str(torch.__version__),
                    implementation="metal" if info["device_supported"] else "pytorch")
    return dict(device=str(selected), available=True, device_supported=False, implementation="pytorch",
                reason="CPU training uses native PyTorch operators.", torch_version=str(torch.__version__))


def _supports_inputs(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> bool:
    return (
        x.device.type == "cuda"
        and supported_devices()[x.device.index]
        and x.device == residual.device == weight.device
        and x.layout == residual.layout == weight.layout == torch.strided
        and x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.dtype == residual.dtype
        and weight.dtype in (x.dtype, torch.float32)
        and x.ndim > 0 and x.shape == residual.shape
        and 1 <= x.shape[-1] <= 1024 and weight.shape == (x.shape[-1],)
        and x.numel() > 0 and math.isfinite(eps) and eps >= 0
    )


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float | None = 1e-5,
    *,
    enabled: bool = True,
) -> torch.Tensor:
    """Apply weighted RMSNorm over the final dimension using the existing scale."""
    if enabled and not torch.is_grad_enabled():
        _evaluation_boundary()
    if (enabled and x.device.type == "mps" and _mps_plain_norm is not None
            and torch.is_grad_enabled() and x.requires_grad and weight.requires_grad
            and not _uses_autograd_transforms()
            and not torch.is_autocast_enabled("mps") and _mps_plain_norm.supports(x, weight, eps)
            and _route("rms_norm", x, weight, weight)):
        normalized, _ = torch.ops.forest_p.mps_rms_norm.default(x, weight, eps)
        return normalized
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float | None = 1e-6,
    *,
    enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (RMSNorm(x + residual), x + residual), normalizing the final dimension.

    Both outputs use the dtype of the sum. The optional Metal and CUDA kernels
    handle contiguous BF16 or FP32 inputs and a one-dimensional scale. Other inputs use native
    PyTorch on the original device. Pass eps=None for PyTorch's dtype-dependent epsilon.
    Setting enabled=False always selects the native path.
    """
    if enabled and not torch.is_grad_enabled():
        _evaluation_boundary()
    try_fused = enabled and eps is not None
    training = try_fused and (x.requires_grad or residual.requires_grad or weight.requires_grad)
    if (try_fused and EXTENSION_LOADED and not _uses_autograd_transforms()
            and _supports_inputs(x, residual, weight, eps)
            and (not training or _route("residual_rms_norm", x, weight if weight.requires_grad else None,
                                        residual, weight))):
        normalized, summed, _ = torch.ops.forest_p.residual_rms_norm.default(x, residual, weight, eps)
        return normalized, summed
    if (try_fused and x.device.type == "mps" and _mps is not None and not _uses_autograd_transforms()
            and _mps.mps_supports(x, residual, weight, eps)
            and (not training or _route("residual_rms_norm", x, weight if weight.requires_grad else None,
                                        residual, weight))):
        return _mps.mps_residual_rms_norm(x, residual, weight, eps)
    summed = x + residual
    normalized = F.rms_norm(summed, (summed.shape[-1],), weight, eps)
    return normalized.to(summed.dtype), summed
