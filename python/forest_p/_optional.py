"""Load the PyTorch adapter's dependency only when requested."""

from importlib import import_module
import re
from ._cuda_probe import _torch_cuda


def optional_torch():
    try:
        torch = import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return None, "PyTorch is not installed."
        return None, f"Could not import PyTorch: {exc}"
    except Exception as exc:
        # Optional binary builds can also fail during DLL or shared-library initialization.
        return None, f"Could not import PyTorch: {exc}"

    version = str(getattr(torch, "__version__", "unknown"))
    match = re.match(r"^(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (2, 7):
        return None, f"The training adapter needs PyTorch 2.7 or newer; found {version}."
    for name in ("Tensor", "device", "nn", "backends", "cuda", "version", "compiler", "library"):
        if not hasattr(torch, name):
            return None, f"The installed torch module is missing torch.{name}."
    return torch, None


def require_torch():
    torch, reason = optional_torch()
    if torch is None:
        raise ImportError(f"{reason} To use PyTorch tensor operations, install a compatible "
                          "PyTorch build for your device or select the forest-p[torch] extra.")
    return torch


def torch_devices(torch, cuda_info=None):
    """Choose the same usable training device for discovery and automatic dispatch."""
    cuda_info = _torch_cuda(torch) if cuda_info is None else cuda_info
    errors = list(cuda_info["device_errors"])
    device = cuda_info["selected_device"]
    cuda_available = cuda_info["cuda_available"]
    mps_available = False
    try:
        mps_available = torch.backends.mps.is_available()
    except (AttributeError, OSError, RuntimeError) as exc:
        errors.append(f"MPS: {exc}")
    if mps_available and not cuda_available:
        device = "mps"
    return dict(selected_device=device, cuda_available=cuda_available,
                mps_available=mps_available, device_errors=errors)
