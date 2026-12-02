"""Training acceleration with optional PyTorch and device backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _detect
from ._detect import detect_environment
from ._optional import require_torch
from ._orchestration import TrainingOrchestrator
from ._automatic_training import training_report


if TYPE_CHECKING:
    import torch
    from ._torch_ops import gelu_mlp, packed_causal_attention, qkv_projection, residual_rms_norm, rms_norm
    device: torch.device | str
    environment: dict


_OPERATORS = ("residual_rms_norm", "gelu_mlp", "packed_causal_attention", "rms_norm", "qkv_projection")
__all__ = ["device", "environment", "detect_environment", "backend_info", "select_device",
           "TrainingOrchestrator", "training_report", *_OPERATORS]


def __getattr__(name):
    if name == "device":
        return _detect.default_device()
    if name == "environment":
        return detect_environment()
    if name in _OPERATORS:
        if not _detect.pytorch_status()["available"]:
            # Keep imports usable in libraries that select the tensor integration later.
            def deferred(*args, **kwargs):
                require_torch()
                from . import _torch_ops

                return getattr(_torch_ops, name)(*args, **kwargs)

            deferred.__name__ = name
            return deferred
        from . import _torch_ops

        # Bind the actual function before tracing; no dispatch wrapper in the model graph.
        for op in _OPERATORS:
            globals()[op] = getattr(_torch_ops, op)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


def _device_name(device):
    if device == "auto":
        return "cpu"
    kind, sep, index = str(device).partition(":")
    if kind not in {"cpu", "mps", "cuda"} or (sep and not (index.isascii() and index.isdigit())):
        raise ValueError(f"Unsupported training device: {device}")
    return str(device)


def select_device(device: str | torch.device = "auto") -> torch.device | str:
    """Use the startup selection unless the caller requests a particular device."""
    if device == "auto":
        return _detect.default_device()
    status = _detect.pytorch_status()
    if status["available"]:
        import torch
        selected = torch.device(device)
        if selected.type not in {"cpu", "mps", "cuda"}:
            raise ValueError(f"Unsupported training device: {selected}")
        return selected
    name = _device_name(device)
    if name.split(":")[0] == "cpu":
        return name
    raise RuntimeError(f"Cannot select {name} for PyTorch training: {status['reason']}")


def backend_info(device: str | torch.device | None = None) -> dict:
    """Report trainable backends. An omitted device retains the original CUDA query."""
    status = _detect.pytorch_status()
    if status["available"]:
        from ._torch_ops import backend_info as inspect

        return inspect(device)
    name = _device_name("cuda" if device is None else device)
    info = dict(device=name, available=False, device_supported=False, implementation=None,
                reason=status["reason"], torch_version=None)
    if name.split(":")[0] == "cuda":
        info.update(cuda_available=False, extension_loaded=False, torch_cuda_version=None, build=None)
    elif name.split(":")[0] == "mps":
        info["dtypes"] = []
    return info


# Import is the framework startup boundary. Register usable tensor operators before
# the first model can be traced, and keep diagnostics accessible on base-only installs.
if _detect.pytorch_status()["available"]:
    try:
        from . import _torch_ops
    except (ImportError, OSError, AttributeError, RuntimeError):
        pass  # An explicit tensor operation will surface the adapter's load error.
    else:
        from ._automatic_training import register_optimizer_hooks

        register_optimizer_hooks()
        for _name in _OPERATORS:
            globals()[_name] = getattr(_torch_ops, _name)
