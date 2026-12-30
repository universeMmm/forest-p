"""Check private bytecode preparation without importing PyTorch or starting training."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import prepare_imports as cli


class PrepareImportsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "private cache"
        child = patch.object(cli.subprocess, "run")
        self.run_child = child.start()
        self.addCleanup(child.stop)

    def test_existing_directory_is_never_used_or_modified(self):
        self.output.mkdir()
        marker = self.output / "existing"
        marker.write_bytes(b"untouched")
        with self.assertRaises(FileExistsError):
            cli.prepare(self.output)
        self.assertEqual(list(self.output.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"untouched")
        self.run_child.assert_not_called()

    def test_failed_child_leaves_no_receipt_and_cannot_seed_a_retry(self):
        partial = self.output / "torch" / "__init__.cpython-313.pyc"

        def fail(*args, **kwargs):
            partial.parent.mkdir()
            partial.write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, "failed child")

        self.run_child.side_effect = fail
        with (redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err,
              self.assertRaises(SystemExit) as failure):
            cli.main(["--output", str(self.output)])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("failed child", err.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertTrue(partial.exists())
        with self.assertRaises(FileExistsError):
            cli.prepare(self.output)
        self.run_child.assert_called_once()

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_group_or_world_access_rejected_before_imports(self):
        mkdir = Path.mkdir
        for bits in (0o010, 0o004):
            def insecure(path, *args, **kwargs):
                mkdir(path, *args, **kwargs)
                path.chmod(0o700 | bits)

            with (self.subTest(bits=bits), patch.object(Path, "mkdir", insecure),
                  self.assertRaisesRegex(OSError, "private")):
                cli.prepare(self.output.with_name(str(bits)))
        self.run_child.assert_not_called()

    def test_empty_or_unrelated_artifacts_cannot_confirm_preparation(self):
        for index, files in enumerate(({}, {"torch/__init__.cpython-313.pyc": b""},
                                       {"torch/__init__.py": b"source"},
                                       {"other/__init__.cpython-313.pyc": b"other", "torch/utils.pyc": b"utils"})):
            directory = self.output / str(index)

            def populate(*args, **kwargs):
                for name, data in files.items():
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)

            self.run_child.side_effect = populate
            with self.subTest(files=files), self.assertRaisesRegex(RuntimeError, "PyTorch bytecode"):
                cli.prepare(directory)

    def test_child_writes_privately_despite_parent_flags_and_reports_only_totals(self):
        def populate(command, *, env, check):
            self.assertEqual(command, [sys.executable, "-c", cli._IMPORTS])
            self.assertTrue(check)
            self.assertNotIn("PYTHONDONTWRITEBYTECODE", env)
            path = Path(env["PYTHONPYCACHEPREFIX"])
            self.assertTrue(path.is_absolute())
            self.assertEqual(path, self.output.absolute())
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            torch = path / "site" / "torch"
            torch.mkdir(parents=True)
            (torch / "__init__.cpython-313.pyc").write_bytes(b"torch")
            (path / "lib.pyc").write_bytes(b"lib")
            (path / "unrelated.txt").write_bytes(b"ignored")

        self.run_child.side_effect = populate
        parent = dict(PYTHONPYCACHEPREFIX="original", PYTHONDONTWRITEBYTECODE="1")
        with (patch.dict(os.environ, parent), patch.object(sys, "dont_write_bytecode", True),
              patch.object(cli.time, "perf_counter", side_effect=[1., 1.75]), redirect_stdout(StringIO()) as out):
            cli.main(["--output", str(self.output)])
            self.assertTrue(sys.dont_write_bytecode)
            for key, value in parent.items():
                self.assertEqual(os.environ[key], value)
        self.run_child.assert_called_once()
        self.assertEqual(json.loads(out.getvalue()), dict(seconds=.75, files=2, bytes=8))


if __name__ == "__main__":
    unittest.main()
