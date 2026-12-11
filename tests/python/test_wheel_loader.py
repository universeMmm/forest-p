"""Platform-independent checks of the platform wheel loader's decisions."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from forest_p import _backend


class WheelLoaderTests(unittest.TestCase):
    def test_bad_optional_extension_metadata_leaves_native_training_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "_cuda_build.json"
            (meta.parent / "_C.so").touch()
            for content in ("{", "[]", '{"torch_version":"2.7","cuda_version":"12","arch_list":"bad"}'):
                meta.write_text(content, encoding="utf-8")
                build = _backend._read_build(meta)
                self.assertIsNone(build)
                with patch.multiple(_backend, _PACKAGE=meta.parent, _BUILD=build, EXTENSION_SUFFIXES=[".so"]):
                    ready, reason = _backend._load_extension()
                self.assertFalse(ready)
                self.assertIn("metadata", reason)

    def test_windows_dispatcher_library_uses_abi_suffix_and_torch_dll_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            suffix = ".cp313-win_amd64.pyd"
            library = package / ("_C" + suffix)
            library.touch()
            build = dict(torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
            with patch.multiple(_backend, _PACKAGE=package, _BUILD=build, EXTENSION_SUFFIXES=[suffix],
                                sys=SimpleNamespace(platform="win32")), \
                 patch.object(_backend.os, "add_dll_directory", return_value=nullcontext(), create=True) as search, \
                 patch.object(torch.ops, "load_library") as load:
                self.assertEqual(_backend._load_extension(), (True, None))
                search.assert_called_once()
                load.assert_called_once_with(str(library))

    def test_incompatible_build_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "_C.so").touch()
            with patch.multiple(_backend, _PACKAGE=package, _BUILD={"torch_version": "different", "cuda_version": "X"},
                                EXTENSION_SUFFIXES=[".so"]), patch.object(torch.ops, "load_library") as load:
                ready, reason = _backend._load_extension()
                self.assertFalse(ready)
                self.assertIn("built for torch", reason)
                load.assert_not_called()
