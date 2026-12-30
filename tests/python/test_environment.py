"""Verify the core in fresh interpreters, even on machines with PyTorch installed."""

import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import forest_p
from forest_p import _detect
from forest_p._optional import torch_devices


class EnvironmentTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_concurrent_child_readers_share_a_fresh_selection(self):
        # Run without third-party modules so this test never forks an active training runtime.
        program = """
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import forest_p
assert "torch" not in sys.modules
parent_report = forest_p.environment
pid = os.fork()
if pid == 0:
    def scan():
        time.sleep(0.02)
        return dict(parent_report, child=os.getpid())
    with patch('forest_p._detect._scan_environment', side_effect=scan) as probe:
        with ThreadPoolExecutor(max_workers=4) as threads:
            reports = list(threads.map(lambda _: forest_p.environment, range(4)))
        ok = probe.call_count == 1 and all(r.get('child') == os.getpid() for r in reports)
    os._exit(0 if ok else 1)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
assert forest_p.environment == parent_report
"""
        with tempfile.TemporaryDirectory() as tmp:
            copytree(Path(forest_p.__file__).resolve().parent, Path(tmp) / "forest_p")
            subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program, tmp],
                           timeout=30, check=True)

    def inspect(self, stub=None):
        with tempfile.TemporaryDirectory() as tmp:
            # Adding the installed package's parent would also re-enable all
            # of site-packages, including the real torch, even under -I -S.
            copytree(Path(forest_p.__file__).resolve().parent, Path(tmp) / "forest_p")
            if stub is not None:
                (Path(tmp) / "torch.py").write_text(stub, encoding="utf-8")
            program = """
import contextlib, io, json, runpy, sys
sys.path[:0] = sys.argv[1:]
sys.argv[1:] = []
probes = {('forest_p._detect', '_scan_environment'), ('forest_p._hardware', 'detect_hardware'),
          ('forest_p._cuda_probe', 'startup_cuda'), ('forest_p._detect', '_probe_pytorch'),
          ('forest_p._detect', '_find_nvcc')}
calls = []
def count_probes(frame, event, arg):
    if event == 'call':
        key = (frame.f_globals.get('__name__'), frame.f_code.co_name)
        if key in probes:
            calls.append(key)
sys.setprofile(count_probes)
import forest_p
assert sorted(calls) == sorted(probes), ('Incomplete startup detection', calls)
assert forest_p.device == 'cpu'
assert 'forest_p._torch_ops' not in sys.modules
from forest_p import *
try:
    residual_rms_norm(None, None, None)
except ImportError as exc:
    assert 'PyTorch' in str(exc)
else:
    raise AssertionError('Expected the tensor adapter to explain its dependency')
out = io.StringIO()
with contextlib.redirect_stdout(out):
    runpy.run_module('forest_p', run_name='__main__')
inventory = json.loads(out.getvalue())
assert inventory == forest_p.environment == forest_p.detect_environment()
forest_p.environment['hardware']['cpu'].clear()
forest_p.detect_environment()['pytorch'].clear()
assert inventory == forest_p.environment
assert forest_p.select_device() == 'cpu'
assert not forest_p.backend_info('cpu')['available']
assert 'forest_p._torch_ops' not in sys.modules
sys.setprofile(None)
assert sorted(calls) == sorted(probes), ('Inspection and selection repeated startup detection', calls)
print(json.dumps(inventory))
"""
            run = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program, tmp],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(run.stdout)

    def test_no_optional_dependencies(self):
        result = self.inspect()
        self.assertTrue(result["hardware"]["cpu"]["available"])
        self.assertIsInstance(result["hardware"]["gpus"], list)
        self.assertIsInstance(result["cuda_driver"]["devices"], list)
        self.assertIn("nvcc", result["cuda_toolkit"])
        self.assertFalse(result["pytorch"]["installed"])
        self.assertFalse(result["pytorch"]["available"])
        self.assertIsNone(result["pytorch"]["selected_device"])

    def test_unusable_framework_does_not_hide_hardware(self):
        for stub, reason in [("raise OSError('DLL initialization failed')", "DLL initialization failed"),
                             ("__version__ = '2.6.0'", "2.6.0")]:
            with self.subTest(reason=reason):
                result = self.inspect(stub)
                self.assertTrue(result["hardware"]["cpu"]["available"])
                self.assertTrue(result["pytorch"]["installed"])
                self.assertFalse(result["pytorch"]["available"])
                self.assertIn(reason, result["pytorch"]["reason"])
                self.assertIsNone(result["pytorch"]["selected_device"])

    def test_cpu_torch_with_visible_nvidia_driver(self):
        cpu_torch = SimpleNamespace(__version__="2.7.1+cpu", version=SimpleNamespace(cuda=None),
                                    backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        driver = dict(available=True, devices=[dict(index=0, name="Test NVIDIA card")])
        cuda = dict(cuda_available=False, selected_device="cpu", device_errors=[])
        with patch.object(_detect, "optional_torch", return_value=(cpu_torch, None)), \
             patch.object(_detect, "startup_cuda", return_value=(driver, cuda)), \
             patch.object(_detect, "detect_hardware", return_value={"gpus": []}):
            result = _detect._scan_environment()
        self.assertTrue(result["cuda_driver"]["available"])
        self.assertFalse(result["pytorch"]["cuda_available"])
        self.assertEqual(result["pytorch"]["selected_device"], "cpu")

    def test_failed_cuda_initialization_keeps_cpu_usable(self):
        cuda = SimpleNamespace(is_available=lambda: True,
                               current_device=Mock(side_effect=RuntimeError("driver failed")))
        torch = SimpleNamespace(__version__="2.7.1", version=SimpleNamespace(cuda="12.8"), cuda=cuda,
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        with patch.dict(os.environ):
            os.environ.pop("LOCAL_RANK", None)
            report = torch_devices(torch)
        self.assertEqual(report["selected_device"], "cpu")
        self.assertFalse(report["cuda_available"])
        self.assertIn("driver failed", report["device_errors"][0])
