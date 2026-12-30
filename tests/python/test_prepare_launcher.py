"""Test the wheel's lightweight preparation entry points in fresh interpreters."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class PrepareLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="prepare launcher ")
        self.addCleanup(temp.cleanup)
        self.site = Path(temp.name)
        root = Path(__file__).resolve().parents[2] / "python"
        (self.site / "forest_p_prepare.py").write_bytes((root / "forest_p_prepare.py").read_bytes())
        package = self.site / "forest_p"
        package.mkdir()
        (package / "prepare_imports.py").write_bytes((root / "forest_p/prepare_imports.py").read_bytes())
        for path in (package / "__init__.py", self.site / "torch.py"):
            path.write_text("raise AssertionError('parent must not import training libraries')\n")

    def launch(self, *args):
        return subprocess.run([sys.executable, "-B", "-S", *args], env=dict(os.environ, PYTHONPATH=str(self.site)),
                              cwd=self.site, capture_output=True, text=True, timeout=15)

    def test_module_and_console_help_avoid_training_imports(self):
        for argv in (("-m", "forest_p_prepare", "--help"),
                     ("-c", "from forest_p_prepare import main; main(['--help'])")):
            with self.subTest(argv=argv):
                result = self.launch(*argv)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--output", result.stdout)
                self.assertFalse(result.stderr)

    def test_launcher_forwards_private_directory_error(self):
        result = self.launch("-m", "forest_p_prepare", "--output", str(self.site))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(str(self.site), result.stderr)
        self.assertNotIn("AssertionError", result.stderr)
        self.assertFalse(result.stdout)
