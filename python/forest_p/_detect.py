"""Startup inventory and the default training device for each Python process."""

from copy import deepcopy
from importlib import metadata, util
import os
from pathlib import Path
import shutil
import sys
from threading import Lock

from ._cuda_probe import startup_cuda
from ._hardware import detect_hardware
from ._optional import optional_torch, torch_devices


def _find_nvcc():
    compiler = shutil.which("nvcc")
    if compiler:
        return compiler
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable)
        if root:
            binary = Path(root) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            if binary.is_file() and os.access(binary, os.X_OK):
                return str(binary)
    return None


def _probe_pytorch(torch, reason, cuda_info):
    if torch is None:
        try:
            version = metadata.version("torch")
            installed = True
        except metadata.PackageNotFoundError:
            version = getattr(sys.modules.get("torch"), "__version__", None)
            installed = sys.modules.get("torch") is not None or util.find_spec("torch") is not None
        return dict(installed=installed, version=version, available=False, reason=reason,
                    cuda_available=False, mps_available=False, selected_device=None, device_errors=[])

    return dict(installed=True, version=str(torch.__version__), available=True,
                reason=None, **torch_devices(torch, cuda_info=cuda_info))


def _scan_environment():
    torch, reason = optional_torch()
    driver, cuda_info = startup_cuda(torch)
    return dict(hardware=detect_hardware(), cuda_driver=driver,
                cuda_toolkit={"nvcc": _find_nvcc()}, pytorch=_probe_pytorch(torch, reason, cuda_info))


_snapshot = None
_startup_lock = Lock()


def _after_fork():
    # Both the selection and a lock held by another thread belong to the parent.
    global _snapshot, _startup_lock
    _snapshot = None
    _startup_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _startup():
    global _snapshot
    if _snapshot is None:
        with _startup_lock:
            if _snapshot is None:
                report = _scan_environment()
                name = report["pytorch"]["selected_device"]
                device = sys.modules["torch"].device(name) if name is not None else "cpu"
                _snapshot = report, device
    return _snapshot


def default_device():
    return _startup()[1]


def pytorch_status():
    return _startup()[0]["pytorch"]


def detect_environment() -> dict:
    """Read an independent copy of the startup inventory, without repeating device probes."""
    return deepcopy(_startup()[0])
