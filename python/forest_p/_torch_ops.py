"""PyTorch training operators for CPU, Apple Silicon and NVIDIA GPUs."""

import math

import torch
from torch.nn import functional as F

from . import select_device
from ._backend import EXTENSION_LOADED, backend_info as _cuda_info, supported_devices


# Register Metal dispatch only in a build of PyTorch that includes MPS.
if torch.backends.mps.is_built():
    from . import _mps, _mps_attention, _mps_mlp
else:
    _mps = None
    _mps_attention = None
    _mps_mlp = None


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
    if (enabled and x.device.type == "mps" and _mps_mlp is not None
            and torch.is_grad_enabled()
            and (x.requires_grad or up_weight.requires_grad or down_weight.requires_grad)
            and not torch.is_autocast_enabled("mps") and _mps_mlp.supports(x, up_weight, down_weight)):
        out, _, _ = torch.ops.forest_p.mps_gelu_mlp.default(x, up_weight, down_weight)
        return out
    return F.linear(F.gelu(F.linear(x, up_weight)), down_weight)


def packed_causal_attention(qkv: torch.Tensor, *, enabled: bool = True) -> torch.Tensor:
    """Apply causal self-attention with the standard scale and zero dropout.

    Input axes are [batch, sequence, 3, heads, head_dim] in query, key, value
    order. The contiguous output has axes [batch, sequence, heads, head_dim].
    """
    if qkv.ndim != 5 or qkv.size(2) != 3:
        raise ValueError("Expected packed QKV with shape [batch, sequence, 3, heads, head_dim]")
    if enabled and _mps_attention is not None and _mps_attention.supports(qkv):
        out, _ = torch.ops.forest_p.mps_packed_causal_attention.default(qkv)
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


def residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (RMSNorm(x + residual), x + residual), normalizing the final dimension.

    Both outputs use the dtype of the sum. The optional Metal and CUDA kernels
    handle contiguous BF16 or FP32 inputs and a one-dimensional scale. Other inputs use native
    PyTorch on the original device. Setting enabled=False always selects that path.
    """
    if enabled and EXTENSION_LOADED and _supports_inputs(x, residual, weight, eps):
        normalized, summed, _ = torch.ops.forest_p.residual_rms_norm.default(x, residual, weight, eps)
        return normalized, summed
    if enabled and x.device.type == "mps" and _mps is not None and _mps.mps_supports(x, residual, weight, eps):
        return _mps.mps_residual_rms_norm(x, residual, weight, eps)
    summed = x + residual
    normalized = F.rms_norm(summed, (summed.shape[-1],), weight, eps)
    return normalized.to(summed.dtype), summed
