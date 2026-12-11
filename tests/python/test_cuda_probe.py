"""Driver detection is independent of the presence or build of PyTorch."""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _cuda_probe


def write_integer(output, value):
    ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = value
    return 0


def sample_driver(count=2):
    def get_name(buffer, size, handle):
        buffer.value = f"GPU handle {handle.value}".encode()
        return 0

    return SimpleNamespace(
        cuInit=Mock(return_value=0),
        cuDriverGetVersion=Mock(side_effect=lambda out: write_integer(out, 12080)),
        cuDeviceGetCount=Mock(side_effect=lambda out: write_integer(out, count)),
        cuDeviceGet=Mock(side_effect=lambda out, index: write_integer(out, index + 7)),
        cuDeviceGetName=Mock(side_effect=get_name),
    )


class DriverProbeTests(unittest.TestCase):
    def test_linux_devices_are_named_using_handles(self):
        with patch.object(_cuda_probe.sys, "platform", "linux"), \
             patch.object(ctypes, "CDLL", return_value=sample_driver()) as load:
            result = _cuda_probe.probe_cuda_driver()
        load.assert_called_once_with("libcuda.so.1")
        self.assertTrue(result["available"])
        self.assertTrue(result["driver_loaded"])
        self.assertEqual(result["driver_cuda_version"], "12.8")
        self.assertEqual(result["devices"], [dict(index=0, name="GPU handle 7"), dict(index=1, name="GPU handle 8")])
        self.assertIsNone(result["reason"])

    def test_windows_system_driver_and_optional_version(self):
        driver = sample_driver(count=1)
        del driver.cuDriverGetVersion
        driver.cuDeviceGetName.side_effect = None
        driver.cuDeviceGetName.return_value = 1
        with patch.object(_cuda_probe.sys, "platform", "win32"), \
             patch.object(ctypes, "WinDLL", return_value=driver, create=True) as load:
            result = _cuda_probe.probe_cuda_driver()
        load.assert_called_once_with("nvcuda.dll", winmode=0x00000800)
        self.assertTrue(result["available"])
        self.assertIsNone(result["driver_cuda_version"])
        self.assertEqual(result["devices"], [dict(index=0, name=None)])

    def test_missing_driver_or_no_visible_device(self):
        driver = sample_driver(count=0)
        with patch.object(_cuda_probe.sys, "platform", "linux"), \
             patch.object(ctypes, "CDLL", side_effect=[OSError("missing driver"), driver, driver]):
            missing = _cuda_probe.probe_cuda_driver()
            empty = _cuda_probe.probe_cuda_driver()
            driver.cuInit.return_value = 100
            no_device = _cuda_probe.probe_cuda_driver()
        for result in (missing, empty, no_device):
            self.assertFalse(result["available"])
            self.assertEqual(result["devices"], [])
            self.assertTrue(result["reason"])
        self.assertFalse(missing["driver_loaded"])
        self.assertTrue(empty["driver_loaded"])
        self.assertEqual(no_device["reason"], empty["reason"])

    def test_driver_enumeration_error_is_reported(self):
        driver = sample_driver()
        driver.cuDeviceGet.side_effect = None
        driver.cuDeviceGet.return_value = 101
        with patch.object(_cuda_probe.sys, "platform", "linux"), patch.object(ctypes, "CDLL", return_value=driver):
            result = _cuda_probe.probe_cuda_driver()
        self.assertFalse(result["available"])
        self.assertTrue(result["driver_loaded"])
        self.assertIn("cuDeviceGet", result["reason"])
        self.assertIn("101", result["reason"])

    def test_macos_does_not_load_driver(self):
        with patch.object(_cuda_probe.sys, "platform", "darwin"), patch.object(ctypes, "CDLL") as load:
            result = _cuda_probe.probe_cuda_driver()
        load.assert_not_called()
        self.assertFalse(result["available"])
        self.assertFalse(result["driver_loaded"])
        self.assertIn("darwin", result["reason"])

    def test_new_linux_process_probes_in_subprocess_using_its_visibility(self):
        fake_torch = """import os, sys
from types import SimpleNamespace
assert "forest_p" not in sys.modules
assert os.environ["CUDA_VISIBLE_DEVICES"] == "7,3"
version = SimpleNamespace(cuda="12.8")
cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, current_device=lambda: 0)
"""
        parent_torch = SimpleNamespace(version=SimpleNamespace(cuda="12.8"),
                                       cuda=SimpleNamespace(is_initialized=lambda: False))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "torch.py").write_text(fake_torch, encoding="utf-8")
            with patch.object(_cuda_probe.sys, "platform", "linux"), \
                 patch.object(sys, "path", [tmp, *sys.path]), \
                 patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7,3", LOCAL_RANK="1"), \
                 patch.object(_cuda_probe, "probe_cuda_driver", side_effect=AssertionError("parent cuInit")):
                _, training = _cuda_probe.startup_cuda(parent_torch)
        self.assertEqual(training, dict(cuda_available=True, selected_device="cuda:1", device_errors=[]))

    def test_initialized_linux_process_uses_current_gpu_and_rank_override(self):
        cuda = SimpleNamespace(is_initialized=lambda: True, is_available=lambda: True,
                               current_device=lambda: 1, device_count=lambda: 2)
        torch = SimpleNamespace(version=SimpleNamespace(cuda="12.8"), cuda=cuda)
        with patch.object(_cuda_probe.sys, "platform", "linux"), patch.dict(os.environ), \
             patch.object(_cuda_probe, "probe_cuda_driver", return_value={}) as probe, \
             patch.object(subprocess, "run", side_effect=AssertionError("unexpected child")):
            os.environ.pop("LOCAL_RANK", None)
            self.assertEqual(_cuda_probe.startup_cuda(torch)[1]["selected_device"], "cuda:1")
            os.environ["LOCAL_RANK"] = "0"
            self.assertEqual(_cuda_probe.startup_cuda(torch)[1]["selected_device"], "cuda:0")
            os.environ["LOCAL_RANK"] = "2"
            training = _cuda_probe.startup_cuda(torch)[1]
            self.assertFalse(training["cuda_available"])
            self.assertIn("LOCAL_RANK=2", training["device_errors"][0])
        self.assertEqual(probe.call_count, 3)

    def test_isolated_probe_timeout_does_not_initialize_parent(self):
        with patch.object(_cuda_probe.sys, "platform", "linux"), \
             patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("probe", 30)), \
             patch.object(_cuda_probe, "probe_cuda_driver", side_effect=AssertionError("parent cuInit")):
            driver, training = _cuda_probe.startup_cuda(None)
        self.assertFalse(driver["available"])
        self.assertIn("timed out", driver["reason"])
        self.assertFalse(training["cuda_available"])
        self.assertEqual(training["selected_device"], "cpu")

    def test_cpu_build_and_bad_fork_keep_native_driver_inventory(self):
        visible_driver = dict(available=True, devices=[dict(index=0, name="NVIDIA")])
        cpu = dict(selected_device="cpu", cuda_available=False, device_errors=[])
        completed = subprocess.CompletedProcess([], 0, stdout=json.dumps([visible_driver, cpu]))
        for version, bad_fork in [(None, False), ("12.8", True)]:
            cuda = SimpleNamespace(is_initialized=lambda: False, _is_in_bad_fork=lambda: bad_fork)
            torch = SimpleNamespace(version=SimpleNamespace(cuda=version), cuda=cuda)
            with self.subTest(version=version, bad_fork=bad_fork), \
                 patch.object(_cuda_probe.sys, "platform", "linux"), \
                 patch.object(subprocess, "run", return_value=completed) as run:
                driver, training = _cuda_probe.startup_cuda(torch)
                self.assertFalse(json.loads(run.call_args.kwargs["input"])[0])
                self.assertEqual(driver, visible_driver)
                self.assertEqual(training["selected_device"], "cpu")
                self.assertEqual(bool(training["device_errors"]), bad_fork)
