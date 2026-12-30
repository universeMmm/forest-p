"""Exercise the offline release check with a tiny synthetic archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from benchmarks.check_wheel import _release, check_wheel


class WheelMetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "forest_p"
        self.source.mkdir()
        (self.source / "__init__.py").write_bytes(b"raise AssertionError('must not import wheel')\n")
        (self.source / "__main__.py").write_bytes(b"raise AssertionError('must not load CLI')\n")
        (self.source / "training.py").write_bytes(b"api = 2\n")
        (self.source / "prepare_imports.py").write_bytes(b"def main(): pass\n")
        self.launcher = self.root / "forest_p_prepare.py"
        self.launcher.write_bytes(b"raise AssertionError('must not import launcher')\n")
        self.cli = "forest-p = forest_p.__main__:main\n"
        self.prepare = "forest-p-prepare-imports = forest_p_prepare:main\n"
        self.entry = "[console_scripts]\n" + self.cli + self.prepare
        self.metadata = """Metadata-Version: 2.4
Name: forest-p
Version: {version}
Requires-Python: >=3.10
Provides-Extra: torch
Requires-Dist: torch >=2.7; extra == 'torch'
Provides-Extra: ddp
Requires-Dist: torch>=2.7; extra == "ddp"
Requires-Dist: numpy; extra == "ddp"
Provides-Extra: hf
Requires-Dist: torch>=2.7; extra == "hf"
Requires-Dist: transformers>=4.51,<5; extra == "hf"
Provides-Extra: lora
Requires-Dist: torch>=2.7; extra == "lora"
Requires-Dist: transformers<5,>=4.51; extra == "lora"
Requires-Dist: peft (<0.19, >=0.17); extra == "lora"
Provides-Extra: load
Requires-Dist: psutil>=5.9; extra == "load"
"""

    def check(self, *, metadata=None, omit=(), extra=None, local=""):
        version = _release() + local
        prefix = f"forest_p-{version}"
        path = self.root / f"{prefix}-py3-none-any.whl"
        with ZipFile(path, "w") as wheel:
            wheel.writestr(f"{prefix}.dist-info/METADATA", (metadata or self.metadata).format(version=version))
            if "entry_points.txt" not in omit:
                wheel.writestr(f"{prefix}.dist-info/entry_points.txt", self.entry)
            if self.launcher.name not in omit:
                wheel.write(self.launcher, self.launcher.name)
            for module in self.source.glob("*.py"):
                if module.name not in omit:
                    wheel.write(module, f"forest_p/{module.name}")
            for name, value in (extra or {}).items():
                wheel.writestr(name, value)
        return check_wheel(path, source=self.source)

    def test_reordered_constraints_and_mixed_quotes_are_supported(self):
        report = self.check()
        self.assertEqual(report["modules"], 5)
        self.assertEqual(report["extras"]["ddp"], {"torch": (">=2.7",), "numpy": ()})
        self.assertEqual(report["extras"]["lora"]["peft"], ("<0.19", ">=0.17"))
        self.assertEqual(report["extras"]["load"], {"psutil": (">=5.9",)})
        self.assertEqual(len(report["sha256"]), 64)

    def test_changed_declarations_and_base_dependencies_fail(self):
        for wrong in (self.metadata + "Requires-Dist: torch>=2.7\n",
                      self.metadata.replace('Requires-Dist: numpy; extra == "ddp"\n', ''),
                      self.metadata.replace('numpy; extra == "ddp"', 'numpy; extra == "torch"'),
                      self.metadata.replace('torch>=2.7; extra == "ddp"', 'torch; extra == "ddp"'),
                      self.metadata + "Requires-Dist: psutil>=5.9\n",
                      self.metadata + 'Requires-Dist: torch>=2.7; extra == "load"\n',
                      self.metadata.replace("psutil>=5.9", "psutil>=5.8"),
                      self.metadata.replace("Provides-Extra: load\n", ""),
                      self.metadata.replace(">=4.51", ">=4.0"),
                      self.metadata.replace(">=3.10", ">=3.11"),
                      self.metadata.replace("Provides-Extra: hf\n", "")):
            with self.subTest(metadata=wrong), self.assertRaises(ValueError):
                self.check(metadata=wrong)

    def test_missing_changed_and_extra_modules_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing Python modules"):
            self.check(omit=["training.py"])
        with self.assertRaisesRegex(ValueError, "Stale Python module"):
            self.check(omit=["training.py"], extra={"forest_p/training.py": "api = 1"})
        for bad in ("forest_p/stale.py", "stale.py", "forest_p/_C.so", "forest_p/_cuda_build.json"):
            with self.subTest(entry=bad), self.assertRaises(ValueError):
                self.check(extra={bad: "stale"})

    def test_console_entries_require_scripts_launchers_and_targets(self):
        for missing in ("__main__.py", "prepare_imports.py", "forest_p_prepare.py", "entry_points.txt"):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                self.check(omit=[missing])
        with self.assertRaisesRegex(ValueError, "Stale Python module"):
            self.check(omit=[self.launcher.name], extra={self.launcher.name: "stale"})
        entry = self.entry
        self.entry = "[console_scripts]\n" + self.prepare + self.cli
        self.assertEqual(self.check()["modules"], 5)
        for wrong in (entry.replace("forest_p_prepare", "forest_p.prepare_imports"),
                      entry.replace("forest_p.__main__", "forest_p.training"),
                      entry.replace(self.cli, ""), entry.replace(self.prepare, ""), entry + self.cli,
                      entry.replace("console_scripts", "gui_scripts"), entry + "other = pkg:main\n"):
            with self.subTest(entry=wrong), self.assertRaisesRegex(ValueError, "entry points"):
                self.entry = wrong
                self.check()

    def test_cli_source_is_required_even_when_missing_from_both_wheel_and_source(self):
        (self.source / "__main__.py").unlink()
        with self.assertRaisesRegex(ValueError, "CLI source"):
            self.check()

    def test_apple_codecs_must_not_embed_user_paths(self):
        binary = "forest_p/_exponent_rice.cpython-313-darwin.so"
        self.assertEqual(self.check(extra={binary: b"codec"}, local="+rice")["extensions"], ["_exponent_rice"])
        with self.assertRaisesRegex(ValueError, "local user path"):
            self.check(extra={binary: b"debug\x00/Users/builder/test.o"}, local="+rice")

    def test_cuda_extra_must_match_the_build(self):
        files = {"forest_p/_C.cp312-win_amd64.pyd": b"", "forest_p/_cuda_build.json": '{"torch_version":"2.9+cu128"}'}
        local = "+torch2.9.cu128.sm89"
        with self.assertRaisesRegex(ValueError, "optional dependencies"):
            self.check(extra=files, local=local)
        cuda = self.metadata.replace(">=2.7", "==2.9+cu128")
        self.assertEqual(self.check(metadata=cuda, extra=files, local=local)["extensions"], ["_C"])
