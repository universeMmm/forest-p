"""Exercise the sdist command on disposable release trees with no build dependencies."""
from contextlib import contextmanager
import gzip
import os
from pathlib import Path
import runpy
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class _Sdist:
    dry_run = False

    def make_archive(self, base_name, format, *args):
        return f"default-{format}"


class ReproducibleSdistTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.setup = self.root / "setup.py"
        shutil.copyfile(Path(__file__).resolve().parents[2] / "setup.py", self.setup)

    @contextmanager
    def _commands(self, epoch):
        setup = Mock()
        modules = {
            "setuptools": SimpleNamespace(setup=setup, Extension=Mock()),
            "setuptools.command.sdist": SimpleNamespace(sdist=_Sdist),
            "setuptools.command.build_ext": SimpleNamespace(build_ext=object),
            "setuptools.command.build_py": SimpleNamespace(build_py=object),
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ):
            for key in ("FOREST_P_BUILD_CUDA", "FOREST_P_BUILD_RICE", "FOREST_P_BUILD_EXACT_GRADIENT",
                        "SOURCE_DATE_EPOCH"):
                os.environ.pop(key, None)
            if epoch is not None:
                os.environ["SOURCE_DATE_EPOCH"] = epoch
            runpy.run_path(str(self.setup))
            yield setup.call_args.kwargs["cmdclass"]

    def test_default_and_other_formats_keep_setuptools_behavior(self):
        with self._commands(None) as commands:
            self.assertNotIn("sdist", commands)
        with self._commands("42") as commands:
            command = commands["sdist"]()
            self.assertEqual(command.make_archive("output", "zip", base_dir="release"), "default-zip")
            command.dry_run = True
            path = command.make_archive(self.root / "output", "gztar", base_dir="release")
            self.assertFalse(Path(path).exists())

    def test_different_roots_file_times_modes_and_creation_orders_match(self):
        epoch = 1797292800
        outputs = []
        files = {"setup.py": b"setup()", "bin/tool": b"#!/bin/sh\n",
                 "data/" + "x" * 90 + ".txt": b"long path", "data/note.txt": b"\x00\xff"}
        with self._commands(str(epoch)) as commands:
            for i in range(2):
                work = self.root / f"private-builder-{i}"
                tree = work / "forest_p-test"
                for name in sorted(files, reverse=bool(i)):
                    path = tree / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(files[name])
                    path.chmod((0o700 if i else 0o755) if name.startswith("bin/") else (0o600 if i else 0o644))
                    os.utime(path, (epoch - 100 - i,) * 2)
                old = (tree / "setup.py").stat()
                output = commands["sdist"]().make_archive(work / "dist" / f"builder-{i}", "gztar",
                                                          root_dir=work, base_dir=tree.name)
                current = (tree / "setup.py").stat()
                self.assertEqual((old.st_mode, old.st_mtime_ns), (current.st_mode, current.st_mtime_ns))
                outputs.append(Path(output).read_bytes())
        self.assertEqual(*outputs)
        blob = outputs[0]
        self.assertEqual(blob[3], 0)  # No gzip filename, comment or extra fields.
        self.assertEqual(int.from_bytes(blob[4:8], "little"), epoch)
        self.assertNotIn(b"private-builder-", gzip.decompress(blob))
        with tarfile.open(output, "r:gz") as archive:
            payload = {}
            for member in archive:
                self.assertEqual((member.uid, member.gid, member.uname, member.gname), (0, 0, "", ""))
                self.assertEqual(member.mtime, epoch)
                self.assertFalse({"mtime", "atime", "ctime", "uname", "gname"} & member.pax_headers.keys())
                if member.isdir():
                    self.assertEqual(member.mode, 0o755)
                    continue
                self.assertTrue(member.isfile())
                name = member.name.removeprefix("forest_p-test/")
                if name != "bin/tool" or os.name != "nt":
                    self.assertEqual(member.mode, 0o755 if name == "bin/tool" else 0o644)
                payload[name] = archive.extractfile(member).read()
            self.assertEqual(payload, files)

    def test_invalid_or_unrepresentable_epoch_is_rejected_before_writing(self):
        for value in ("", "-1", "1.5", "1_000", "4294967296", "１２"):
            with self.subTest(value=value), self._commands(value) as commands:
                with self.assertRaisesRegex(ValueError, "SOURCE_DATE_EPOCH"):
                    commands["sdist"]().make_archive(self.root / "dist/test", "gztar", base_dir="release")
            self.assertFalse((self.root / "dist").exists())

    def test_epoch_boundaries_and_failed_publication(self):
        tree = self.root / "src"
        tree.mkdir()
        for epoch in (0, 2**32 - 1):
            with self._commands(str(epoch)) as commands:
                path = commands["sdist"]().make_archive(self.root / "dist/test", "gztar", base_dir=tree)
                blob = Path(path).read_bytes()
                self.assertEqual(int.from_bytes(blob[4:8], "little"), epoch)
                with tarfile.open(path) as archive:
                    self.assertEqual(archive.getmember("src").mtime, epoch)
                with patch.object(tarfile.TarFile, "add", side_effect=OSError), self.assertRaises(OSError):
                    commands["sdist"]().make_archive(self.root / "dist/test", "gztar", base_dir=tree)
                self.assertEqual(Path(path).read_bytes(), blob)
                self.assertEqual(list((self.root / "dist").iterdir()), [Path(path)])
