"""Enumerate visible NVIDIA devices through the installed CUDA driver."""

import ctypes
import json
import os
import subprocess
import sys


def _bind(driver, name, *types):
    function = getattr(driver, name)
    function.argtypes = types
    function.restype = ctypes.c_int  # CUresult
    return function


def _check(code, operation):
    if code == 100:  # CUDA_ERROR_NO_DEVICE
        raise RuntimeError("No CUDA devices are visible to the NVIDIA driver.")
    if code:
        raise RuntimeError(f"{operation} returned CUDA driver error {code}.")


def probe_cuda_driver() -> dict:
    """Report Driver API enumeration, independently of any toolkit or tensor framework.

    driver_cuda_version is the maximum CUDA version advertised by the driver.
    Device indices are visible ordinals in this process.
    """
    result = dict(available=False, driver_loaded=False, driver_cuda_version=None, devices=[], reason=None)
    try:
        if sys.platform == "win32":
            # The NVIDIA driver installs nvcuda.dll into the Windows system directory.
            driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        elif sys.platform.startswith("linux"):
            driver = ctypes.CDLL("libcuda.so.1")
        else:
            result["reason"] = f"NVIDIA CUDA driver detection is supported on Linux and Windows ({sys.platform})."
            return result
        result["driver_loaded"] = True
        init = _bind(driver, "cuInit", ctypes.c_uint)
        _check(init(0), "cuInit")

        int_pointer = ctypes.POINTER(ctypes.c_int)
        if hasattr(driver, "cuDriverGetVersion"):
            get_version = _bind(driver, "cuDriverGetVersion", int_pointer)
            version = ctypes.c_int()
            if get_version(ctypes.byref(version)) == 0 and version.value > 0:
                major, rest = divmod(version.value, 1000)
                result["driver_cuda_version"] = f"{major}.{rest // 10}"

        get_count = _bind(driver, "cuDeviceGetCount", int_pointer)
        count = ctypes.c_int()
        _check(get_count(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value <= 0:
            result["reason"] = "No CUDA devices are visible to the NVIDIA driver."
            return result

        get_device = _bind(driver, "cuDeviceGet", int_pointer, ctypes.c_int)
        get_name = _bind(driver, "cuDeviceGetName", ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int)
        devices = []
        for index in range(count.value):
            handle = ctypes.c_int()
            _check(get_device(ctypes.byref(handle), index), "cuDeviceGet")
            name = ctypes.create_string_buffer(256)
            # The ordinal remains useful when the driver cannot provide its display name.
            got_name = get_name(name, len(name), handle) == 0
            devices.append(dict(index=index, name=name.value.decode("utf-8", errors="replace") if got_name else None))
        result.update(available=True, devices=devices)
    except (OSError, AttributeError, RuntimeError) as exc:
        result["reason"] = str(exc)
    return result


def _torch_cuda(torch):
    result = dict(cuda_available=False, selected_device="cpu", device_errors=[])
    if torch is None or torch.version.cuda is None:
        return result
    try:
        if torch.cuda.is_available():
            rank = os.environ.get("LOCAL_RANK")
            if rank is None:
                index = torch.cuda.current_device()
            else:
                index = int(rank)
                if not 0 <= index < torch.cuda.device_count():
                    raise ValueError(f"LOCAL_RANK={rank} is outside the visible CUDA devices")
            result.update(cuda_available=True, selected_device=f"cuda:{index}")
    except (AttributeError, OSError, RuntimeError, AssertionError, ValueError) as exc:
        result["device_errors"].append(f"CUDA: {exc}")
    return result


def startup_cuda(torch):
    """Probe CUDA without initializing a fresh Linux training process before it forks."""
    cuda = getattr(torch, "cuda", None)
    if not sys.platform.startswith("linux") or getattr(cuda, "is_initialized", lambda: False)():
        return probe_cuda_driver(), _torch_cuda(torch)

    # cuInit (including PyTorch's default is_available) is unsafe to inherit across fork.
    # Execute this file directly: using -m would run forest_p's package startup again.
    bad_fork = cuda is not None and getattr(cuda, "_is_in_bad_fork", lambda: False)()
    with_torch = torch is not None and torch.version.cuda is not None and not bad_fork
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-S", "-B", __file__],
            input=json.dumps([with_torch, [p for p in sys.path if isinstance(p, str)]]),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=True, timeout=30,
        )
        driver, training = json.loads(child.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, IndexError) as exc:
        error = f"Isolated CUDA probe failed: {exc}"
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            error += f" ({exc.stderr.strip()[-500:]})"
        driver = dict(available=False, driver_loaded=False, driver_cuda_version=None, devices=[], reason=error)
        training = dict(cuda_available=False, selected_device="cpu", device_errors=[error])
    if bad_fork:
        training["device_errors"].append("CUDA was initialized before fork. Use spawn for CUDA training.")
    return driver, training


if __name__ == "__main__":
    with_torch, paths = json.load(sys.stdin)
    driver = probe_cuda_driver()
    training = _torch_cuda(None)
    if with_torch:
        # Match source checkouts, virtual environments and -S in the launching interpreter.
        sys.path[:] = paths
        try:
            import torch
            training = _torch_cuda(torch)
        except Exception as exc:
            training["device_errors"].append(f"Could not probe CUDA with PyTorch: {exc}")
    print(json.dumps([driver, training]))
