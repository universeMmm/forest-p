"""Exercise SSH recovery without connecting to a machine or loading torch."""
from copy import deepcopy
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from benchmarks import qwen_ssh_session as session
from benchmarks.check_qwen_ssh import ARCHIVE, _load, verify


class ProcessChecks(TestCase):
    def test_observer_must_be_an_independent_socket(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(ValueError):
                session.observer_for(SimpleNamespace(socket=path, observer_socket=path))

    def test_never_poll_untrusted_group(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "peer.log"
            for bad in ("1", "0", "-3", "02", "3 4", "7;"):
                path.write_text("forest-p-group token " + bad + "\n")
                self.assertIsNone(session.peer_group(path, "token"))
            path.write_text("forest-p-group wrong 41\nforest-p-group token 43")
            self.assertIsNone(session.peer_group(path, "token"))
            path.write_text("alarm\nforest-p-group token 431\nlog")
            self.assertEqual(session.peer_group(path, "token"), 431)
        with patch.object(session.os, "killpg") as probe:
            for value in (0, 1, -1, None, True, "12"):
                with self.assertRaises(ValueError):
                    session.group_present(value)
            probe.assert_not_called()

    def test_never_convert_observer_error_into_exit(self):
        observer = SimpleNamespace(expected_host="peer")
        with patch.object(session, "remote", return_value=["ssh"]), patch.object(session, "unchanged"), patch.object(
                subprocess, "check_output", side_effect=[b"peer\npresent", b"peer\nabsent", b"", b"other\nabsent",
                                                        subprocess.TimeoutExpired("ssh", 6)]):
            self.assertTrue(session.group_present(43, observer))
            self.assertFalse(session.group_present(43, observer))
            with self.assertRaises(ValueError):
                session.group_present(43, observer)
            with self.assertRaises(ValueError):
                session.group_present(43, observer)
            with self.assertRaises(subprocess.TimeoutExpired):
                session.group_present(43, observer)

    def test_no_replaced_or_missing_master(self):
        if not hasattr(socket, "AF_UNIX") or sys.platform == "win32":
            self.skipTest("Unix master sockets required")
        with TemporaryDirectory(dir="/tmp") as folder, socket.socket(socket.AF_UNIX) as original, socket.socket(
                socket.AF_UNIX) as replacement:
            path = Path(folder) / "control"
            original.bind(str(path))
            args = SimpleNamespace(socket=path, master_id=session.socket_id(path))
            self.assertTrue(session.unchanged(args))
            path.unlink()
            self.assertFalse(session.unchanged(args, allow_missing=True))
            with self.assertRaises(FileNotFoundError):
                session.unchanged(args)
            replacement.bind(str(path))
            with self.assertRaises(ValueError):
                session.unchanged(args, allow_missing=True)

    def test_one_controller_across_restarts(self):
        if sys.platform == "win32":
            self.skipTest("Mac controller only")
        with TemporaryDirectory() as folder:
            path = Path(folder)
            with session.exclusive_launch(path, False):
                with self.assertRaises(RuntimeError), session.exclusive_launch(path, False):
                    self.fail()
                (path / "forest-p-v1-test").mkdir()
            with self.assertRaises(ValueError), session.exclusive_launch(path, False):
                self.fail()
            with session.exclusive_launch(path, True):
                with self.assertRaises(RuntimeError), session.exclusive_launch(path, True):
                    self.fail()
            (path / "forest-p-v1-other").mkdir()
            with self.assertRaises(ValueError), session.exclusive_launch(path, True):
                self.fail()

    def test_both_groups_must_exit(self):
        for presence in ([True], [False, True]):
            with patch.object(session, "group_present", side_effect=presence), self.assertRaises(TimeoutError):
                session.await_exit(40, 41, object(), timeout=0)

    def test_shutdown_refuses_uncertain_status(self):
        good = dict(exit_codes=[-15, 255], after=[dict(intact=True)], master_lost=True,
                    peer_observed=True, groups_gone=True, report_published=False, adapter_published=False)
        self.assertTrue(session.can_take_over(good))
        for key in ("master_lost", "peer_observed", "groups_gone", "report_published", "adapter_published"):
            self.assertFalse(session.can_take_over(dict(good, **{key: not good[key]})))
        for codes in ([0, 255], [1, 0], [1, 1], [1, 254], [None, 1], [1], [-15, None]):
            self.assertFalse(session.can_take_over(dict(good, exit_codes=codes)))
        for rows in ([], [dict(intact=False)]):
            self.assertFalse(session.can_take_over(dict(good, after=rows)))


class SSHStudy(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _load(ARCHIVE)

    def test_original(self):
        result = verify(self.archive, check_sources=True)
        self.assertEqual(len(result["trials"]), 3)
        self.assertLessEqual(result["max_validation_gap"], .0002)

    def test_reject_unsafe_or_corrupted_handover(self):
        for path, changed in (
            ("lost.groups_gone", False), ("lost.master_lost", False), ("lost.exit_codes", [0, 255]),
            ("lost.confirmed_seconds", 0.), ("lost.cut.committed", 8), ("lost.adapter_published", True),
            ("resumed.before", []), ("resumed.export", False), ("resumed.exit_codes", [1]),
            ("interrupted.seconds", .25), ("interrupted.automatic", False),
            ("audit.lost.content.rng", "a"*64), ("audit.shrink.adapter", "b"*64),
            ("audit.control.content.optimizer", "c"*64), ("audit.lost.history_sha256", "d"*64),
            ("inputs.engine", "e"*64), ("seed", 0),
        ):
            copy = deepcopy(self.archive)
            row = copy["trials"][0]
            *keys, field = path.split(".")
            for key in keys:
                row = row[key]
            row[field] = changed
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(copy)


