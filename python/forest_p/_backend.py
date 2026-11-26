import json
import os
import re
import sys
from contextlib import nullcontext
from functools import cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import torch


_PACKAGE = Path(__file__).parent


def _read_build(path):
    try:
        build = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(build, dict) or not all(isinstance(build.get(key), str)
                                              for key in ("torch_version", "cuda_version", "arch_list")):
        return None
    if not all(re.fullmatch(r"[1-9][0-9]*\.[0-9](?:\+PTX)?", target) for target in build["arch_list"].split(";")):
        return None
    return build


_BUILD = _read_build(_PACKAGE / "_cuda_build.json")


def _load_extension() -> tuple[bool, str | None]:
    # Use this interpreter's extension suffixes (including Windows .pyd ABI
    # tags). Importing the extension would look for a Python module initializer.
    candidates = (_PACKAGE / ("_C" + suffix) for suffix in EXTENSION_SUFFIXES)
    library = next((path for path in candidates if path.is_file()), None)
    if library is None:
        return False, "This installation has no forest-p CUDA extension."
    if _BUILD is None:
        return False, "The CUDA extension's build metadata is missing or invalid. Reinstall the CUDA wheel."
    if (
        _BUILD["torch_version"] != torch.__version__
        or _BUILD["cuda_version"] != torch.version.cuda
    ):
        return False, (
            f"Extension built for torch {_BUILD['torch_version']} and CUDA {_BUILD['cuda_version']}; "
            f"installed torch is {torch.__version__} with CUDA {torch.version.cuda}."
        )
    if "cxx11_abi" in _BUILD and _BUILD["cxx11_abi"] != torch.compiled_with_cxx11_abi():
        return False, "The installed PyTorch C++ ABI differs from the ABI used to build the CUDA wheel."
    try:
        dll_search = nullcontext()
        if sys.platform == "win32":
            # Windows resolves pyd dependencies from explicitly registered
            # directories. PyTorch provides its matching DLLs in torch/lib.
            torch_lib = Path(torch._C.__file__).resolve().parent / "lib"
            if torch_lib.is_dir():
                dll_search = os.add_dll_directory(str(torch_lib))
        with dll_search:
            torch.ops.load_library(str(library))
    except (OSError, RuntimeError) as error:
        return False, f"Could not load {library.name}: {error}"
    return True, None


EXTENSION_LOADED, _LOAD_ERROR = _load_extension()


def _supports_capability(capability: tuple[int, int], arch_list: str) -> bool:
    for target in arch_list.split(";"):
        arch = tuple(int(part) for part in target.removesuffix("+PTX").split("."))
        if capability == arch or (target.endswith("+PTX") and capability >= arch):
            return True
    return False


@cache
def _supported_devices() -> tuple[bool, ...]:
    return tuple(
        _supports_capability(torch.cuda.get_device_capability(index), _BUILD["arch_list"])
        for index in range(torch.cuda.device_count())
    )


def supported_devices() -> tuple[bool, ...]:
    return _supported_devices()


if EXTENSION_LOADED:
    # Wheel targets and visible device capabilities are fixed once CUDA is initialized.
    # Keep the query outside the graph, leaving only a constant lookup by tensor device.
    supported_devices = torch.compiler.assume_constant_result(supported_devices)


def backend_info(device_index: int | None = None) -> dict:
    """Report the CUDA wheel and support for one visible NVIDIA device."""
    available = torch.version.cuda is not None and torch.cuda.is_available()
    reason = _LOAD_ERROR
    if reason is None and not available:
        reason = "PyTorch cannot use CUDA on this host. Check GPU visibility and the NVIDIA driver."
    if reason is None:
        index = torch.cuda.current_device() if device_index is None else device_index
        devices = supported_devices()
        if not 0 <= index < len(devices):
            reason = f"CUDA device index {index} is outside the {len(devices)} visible devices."
        elif not devices[index]:
            major, minor = torch.cuda.get_device_capability(index)
            reason = f"GPU compute capability {major}.{minor} is outside wheel targets {_BUILD['arch_list']}."
    return {
        "extension_loaded": EXTENSION_LOADED,
        "cuda_available": available,
        "device_supported": reason is None,
        "reason": reason,
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "build": dict(_BUILD) if _BUILD else None,
    }
