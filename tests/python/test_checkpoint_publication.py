"""File publication and cleanup, independent of torch and training devices."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _training_checkpoint as checkpoint


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.torch = Mock()
        self.torch.save.side_effect = lambda state, output: output.write(b"snapshot")
        self.torch.load.return_value = dict(schema=dict(params=[]), optimizer={})

    def test_windows_validation_avoids_mapping_and_other_platforms_keep_it(self):
        for cursor, platform in enumerate(("win32", "linux", "darwin"), 1):
            with self.subTest(platform=platform), patch.object(checkpoint, "sys", SimpleNamespace(platform=platform)):
                name = checkpoint._publish(self.torch, self.folder, dict(cursor=cursor))
                self.assertEqual(self.torch.load.call_args.kwargs, dict(
                    map_location="cpu", weights_only=True, mmap=platform != "win32"))
                self.assertEqual((self.folder / name).read_bytes(), b"snapshot")
        self.assertFalse(list(self.folder.glob(".pending-*")))

    def test_windows_validation_failure_cleans_up_before_publishing(self):
        with patch.object(checkpoint, "sys", SimpleNamespace(platform="win32")), \
                patch.object(checkpoint, "_check_snapshot", side_effect=checkpoint._NonFiniteCheckpoint("unsafe")):
            with self.assertRaisesRegex(checkpoint._NonFiniteCheckpoint, "unsafe"):
                checkpoint._publish(self.torch, self.folder, dict(cursor=2))
        self.assertFalse(self.torch.load.call_args.kwargs["mmap"])
        self.assertFalse(list(self.folder.iterdir()))

    def test_cleanup_cannot_mask_a_publication_failure(self):
        with patch.object(checkpoint.os, "link", side_effect=FileExistsError("already published")), \
                patch.object(Path, "unlink", side_effect=PermissionError("file in use")):
            with self.assertRaisesRegex(FileExistsError, "already published"):
                checkpoint._publish(self.torch, self.folder, dict(cursor=2))
        self.assertFalse(list(self.folder.glob("*.pt")))

    def test_cleanup_failure_after_success_is_not_silent(self):
        with patch.object(Path, "unlink", side_effect=PermissionError("file in use")):
            with self.assertRaisesRegex(PermissionError, "file in use"):
                checkpoint._publish(self.torch, self.folder, dict(cursor=2))
        published, = self.folder.glob("*.pt")
        self.assertEqual(published.read_bytes(), b"snapshot")
