"""Operating-system hardware inventory. This module uses only the standard library."""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess


_PCI_DEVICES = Path("/sys/bus/pci/devices")
_CPUINFO = Path("/proc/cpuinfo")
_VENDORS = {"0x1002": "AMD", "0x106b": "Apple", "0x10de": "NVIDIA", "0x8086": "Intel"}


def _output(command):
    result = subprocess.run(command, capture_output=True, encoding="utf-8-sig", errors="replace", timeout=8)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited with {result.returncode}: {result.stderr.strip()[:250]}")
    return result.stdout


def _optional_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip() or None
    except OSError:
        return None


def _linux_cpu():
    info = _optional_text(_CPUINFO) or ""
    fields = {}
    for line in info.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields.setdefault(key.strip(), value.strip())
    return fields.get("model name") or fields.get("cpu model") or fields.get("Hardware")


def _linux_gpus():
    devices = {}
    error = None
    for entry in sorted(_PCI_DEVICES.iterdir()):
        try:
            pci_class = (entry / "class").read_text(encoding="ascii").strip()
        except FileNotFoundError:
            continue  # A hot-unplugged device can disappear during enumeration.
        except OSError as exc:
            error = str(exc)
            continue
        if not pci_class.startswith("0x03"):
            continue
        vendor_id = _optional_text(entry / "vendor")
        device_id = _optional_text(entry / "device")
        devices[entry.name] = dict(name=_optional_text(entry / "product_name"), vendor=_VENDORS.get(vendor_id),
                                   vendor_id=vendor_id, device_id=device_id, pci_address=entry.name)

    # pciutils can resolve product names from the local PCI database even without a GPU driver.
    lspci = shutil.which("lspci") if devices else None
    if lspci:
        try:
            inventory = _output([lspci, "-D", "-vmm"])
        except (OSError, subprocess.TimeoutExpired, RuntimeError):
            inventory = ""
        for block in inventory.strip().split("\n\n"):
            fields = dict(line.split(":\t", 1) for line in block.splitlines() if ":\t" in line)
            gpu = devices.get(fields.get("Slot"))
            if gpu is not None:
                gpu["name"] = gpu["name"] or fields.get("Device")
                gpu["vendor"] = gpu["vendor"] or fields.get("Vendor")
    for gpu in devices.values():
        if not gpu["name"]:
            vendor = gpu["vendor"] or gpu["vendor_id"] or "Unknown vendor"
            gpu["name"] = f"{vendor} PCI device {gpu['device_id'] or gpu['pci_address']}"
    return list(devices.values()), error


def _windows_cpu():
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return os.environ.get("PROCESSOR_IDENTIFIER") or None


def _windows_gpus():
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    query = (
        "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
        "$g=@(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,PNPDeviceID); "
        "ConvertTo-Json -InputObject $g -Compress"
    )
    rows = json.loads(_output([str(shell), "-NoProfile", "-NonInteractive", "-Command", query]))
    if not isinstance(rows, list):
        raise ValueError("Unexpected Win32_VideoController response")
    return [dict(name=row.get("Name") or "Unknown adapter", vendor=row.get("AdapterCompatibility"),
                 pnp_device_id=row.get("PNPDeviceID")) for row in rows]


def detect_hardware():
    """Report CPU and OS-visible display controllers, independently of accelerator usability."""
    system = platform.system()
    machine = platform.machine() or None
    cpu_name = None
    gpus = []
    error = None
    try:
        if system == "Linux":
            cpu_name = _linux_cpu()
            gpus, error = _linux_gpus()
        elif system == "Windows":
            cpu_name = _windows_cpu()
            gpus = _windows_gpus()
        elif system == "Darwin":
            inventory = json.loads(_output(["/usr/sbin/system_profiler", "-json", "SPHardwareDataType",
                                            "SPDisplaysDataType", "-timeout", "5"]))
            hardware = next(iter(inventory.get("SPHardwareDataType", [])), {})
            cpu_name = hardware.get("chip_type") or hardware.get("cpu_type")
            displays = inventory.get("SPDisplaysDataType")
            if not isinstance(displays, list):
                raise ValueError("system_profiler did not return SPDisplaysDataType")
            for row in displays:
                vendor = row.get("spdisplays_vendor") or ""
                gpus.append(dict(name=row.get("sppci_model") or row.get("_name") or "Unknown adapter",
                                 vendor=vendor.removeprefix("sppci_vendor_") or None))
        else:
            error = f"GPU inventory is unavailable on {system or 'this system'}."
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError, AttributeError, TypeError) as exc:
        error = str(exc)
    return dict(system=system, machine=machine, cpu=dict(name=cpu_name, architecture=machine, available=True),
                gpus=gpus, gpu_probe_error=error)
