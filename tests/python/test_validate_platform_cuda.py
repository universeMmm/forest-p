"""Exercise CUDA admission without training or importing a real tensor framework."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_platform as platform


class CudaPreflightTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(passed=True, version="0.5.0.dev7", modules=91,
                         import_path="/private/forest_p/__init__.py",
                         optional_versions=dict(torch="2.9.0", transformers=None),
                         wheel=dict(sha256="f" * 64, extensions=["_C"]))
        mock = patch.object(platform, "check_installation", return_value=self.info)
        self.check = mock.start()
        self.addCleanup(mock.stop)
        mock = patch.object(platform, "_transformer", side_effect=AssertionError("No training"))
        self.train = mock.start()
        self.addCleanup(mock.stop)

    def failure(self, error):
        with redirect_stdout(StringIO()) as output:
            status = platform.main(["--device", "cuda:1", "--hf", "--wheel", "private.whl"])
        self.assertNotIn("private", output.getvalue())
        result = json.loads(output.getvalue())
        self.assertEqual(status, 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["stage"], "cuda_preflight")
        self.assertEqual(result["error"], error)
        self.assertEqual(result["runs"], {})
        self.assertEqual(result["hf"]["status"], "not_run")
        self.train.assert_not_called()
        return result["cuda"]

    def probe(self, **changes):
        row = dict(device="cuda:1", torch_cuda_version="12.8", available=True, device_count=2,
                   compute_capability=[8, 9], extension_loaded=True, device_supported=True,
                   reason="/private/log", build="/private/temp")
        row.update(changes)
        return subprocess.CompletedProcess([], 0, json.dumps(row).encode(), b"private")

    def test_missing_dependency_and_invalid_workspace_stop_before_probe(self):
        with patch.object(platform.subprocess, "run") as child:
            with TemporaryDirectory() as root:
                result = platform.validate("cuda:0", work_dir=Path(root) / "missing")
            self.assertEqual(result["error"], "invalid_work_dir")
            self.info["optional_versions"]["torch"] = None
            self.assertEqual(platform.validate("cuda:0")["error"], "torch_not_installed")
            self.check.side_effect = ValueError("private path")
            self.assertEqual(platform.validate("cuda:0")["error"], "installation_mismatch")
            child.assert_not_called()

    @patch.dict(os.environ, PYTHONSAFEPATH="")
    def test_real_preflight_subprocess_with_synthetic_installation(self):
        # Start the real child with an isolated fake installation on its
        # example search path. No local torch package or hardware is needed.
        with TemporaryDirectory() as folder, patch.object(platform, "ROOT", Path(folder)):
            root = Path(folder) / "examples"
            root.mkdir()
            package = root / "forest_p.py"
            self.info["import_path"] = str(package.resolve())
            for name, version in [("forest_p", self.info["version"]), ("torch", "2.9.0")]:
                dist = root / f"{name}-{version}.dist-info"
                dist.mkdir()
                (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
            package.write_text("""
def backend_info(device):
    assert device == "cuda:1"
    return dict(extension_loaded=True, device_supported=False, reason="/private/driver")
""", encoding="utf-8")
            torch = root / "torch.py"
            torch.write_text("raise ImportError('/private/torch')", encoding="utf-8")
            self.failure("torch_import_failed")
            torch.write_text("class version: cuda = None", encoding="utf-8")
            report = self.failure("torch_no_cuda")
            self.assertIsNone(report["torch_cuda_version"])
            self.assertFalse(report["available"])
            for available, count, error in [(False, 0, "cuda_unavailable"), (True, 0, "cuda_unavailable"),
                                            (True, 1, "cuda_index_out_of_range"),
                                            (True, 2, "cuda_extension_unsupported")]:
                torch.write_text(f"""
class version: cuda = '12.8'
class cuda:
    def is_available(): return {available}
    def device_count(): return {count}
    def get_device_capability(index):
        assert index == 1 and index < {count}
        return 8, 9
""", encoding="utf-8")
                report = self.failure(error)
                self.assertEqual(report["torch_cuda_version"], "12.8")
                if available:
                    self.assertEqual(report["device_count"], count)
            self.assertEqual(report["compute_capability"], [8, 9])
            self.assertTrue(report["extension_required"])
            self.assertTrue(report["extension_loaded"])
            self.assertFalse(report["device_supported"])
            self.info["optional_versions"]["torch"] = "2.8.1"
            self.failure("child_installation_mismatch")
            self.info["import_path"] += ".private"
            self.info["optional_versions"]["torch"] = "2.9.0"
            self.failure("child_installation_mismatch")

    def test_extension_required_only_for_explicit_cuda_wheel(self):
        missing = self.probe(extension_loaded=False, device_supported=False)
        with patch.object(platform.subprocess, "run", return_value=missing):
            report = self.failure("cuda_extension_not_loaded")
        self.assertFalse(report["extension_loaded"])
        for wheel, extensions, child, required in (
            (None, ["_C"], missing, False),
            (Path("common.whl"), [], missing, False),
            (Path("codec.whl"), ["_exponent_rice"], missing, False),
            (Path("combined.whl"), ["_C", "_exponent_rice"], self.probe(), True),
        ):
            self.info["wheel"]["extensions"] = extensions
            self.train.reset_mock()
            self.train.side_effect = KeyboardInterrupt
            with patch.object(platform.subprocess, "run", return_value=child):
                result = platform.validate("cuda:1", wheel=wheel)
            self.assertEqual((result["stage"], result["error"]), ("cpu_reference", "interrupted"))
            self.assertEqual(result["cuda"]["extension_required"], required)
            self.assertNotIn("private", json.dumps(result))
            self.train.assert_called_once()

    def test_reject_invalid_fields_before_training(self):
        for changes in (dict(torch_cuda_version="12.8+private"), dict(available=1),
                        dict(torch_cuda_version=None), dict(device_count=-1), dict(device_count=True),
                        dict(compute_capability="private"), dict(compute_capability=[8, True]),
                        dict(compute_capability=[0, 0]), dict(extension_loaded=1), dict(device_supported=None),
                        dict(extension_loaded=False, device_supported=True)):
            with self.subTest(changes=changes), patch.object(platform.subprocess, "run",
                                                           return_value=self.probe(**changes)):
                self.failure("invalid_cuda_probe")
        with patch.object(platform.subprocess, "run", return_value=self.probe(device="private")):
            self.failure("device_mismatch")

    def test_child_failures_reject_without_logs(self):
        for code, output, error in ((1, b"private", "cuda_probe_failed"),
                                    (0, b"[]", "invalid_cuda_probe"),
                                    (0, b'{"a":1, "a":2}', "invalid_cuda_probe"),
                                    (0, b'{"a":NaN}', "invalid_cuda_probe"),
                                    (0, b"private", "invalid_cuda_probe")):
            child = subprocess.CompletedProcess([], code, output, b"/private/driver")
            with patch.object(platform.subprocess, "run", return_value=child):
                self.failure(error)
        for exc, error in [(subprocess.TimeoutExpired("private", 1), "timeout"),
                           (KeyboardInterrupt(), "interrupted"), (OSError("private"), "stage_failed")]:
            with patch.object(platform.subprocess, "run", side_effect=exc):
                self.failure(error)
