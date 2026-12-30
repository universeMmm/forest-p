"""Exercise the dev53 branch guards without connecting to another machine."""
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_qwen_root as run


class BranchGuard(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "fault"
        self.workload = self.source / ("forest-p-v1-" + "a"*64)
        self.workload.mkdir(parents=True)
        for index in (8, 16):
            content = bytes([index])
            digest = sha256(content).hexdigest()
            (self.workload / f"{index:020d}-{index:020d}-{digest}.pt").write_bytes(content)
        self.snapshots = run.generations(self.source)
        self.job = self.root / "jobs/fault"
        self.job.mkdir(parents=True)
        run.write(self.job / "exit.json", dict(groups_gone=True, host_matched=True, seconds=.1))

    def test_fresh_copies_without_linking_to_original(self):
        for branch in ("same", "shrink"):
            run.copy_prefix(self.root, branch, self.snapshots)
            self.assertEqual(run.generations(self.root / branch), self.snapshots)
            for path in self.workload.glob("*.pt"):
                self.assertFalse(path.samefile(self.root / branch / self.workload.name / path.name))
        with self.assertRaises(FileExistsError):
            run.copy_prefix(self.root, "same", self.snapshots)

    def test_incomplete_or_changed_snapshot(self):
        with self.assertRaises(ValueError):
            run.copy_prefix(self.root, "same", self.snapshots[:1])
        next(self.workload.glob("*.pt")).write_bytes(b"different")
        with self.assertRaises(ValueError):
            run.copy_prefix(self.root, "same", self.snapshots)
        self.assertFalse((self.root / "same").exists())

    def test_no_copy_from_supervised_or_unconfirmed_job(self):
        with patch.object(run, "_load", return_value={"groups_gone": False}):
            with self.assertRaises(ValueError):
                run.copy_prefix(self.root, "shrink", self.snapshots)
        (self.source / ".forest-p-ssh.json").write_text("{}")
        with self.assertRaises(ValueError):
            run.copy_prefix(self.root, "shrink", self.snapshots)
        self.assertFalse((self.root / "shrink").exists())


class PhysicalCheck(unittest.TestCase):
    def check(self, responses, local=False):
        with patch.object(run, "peer_group", return_value=123), patch.object(run, "unchanged"), \
                patch.object(run, "group_present", return_value=local), patch.object(run, "sleep"), \
                patch.object(run, "remote", return_value=["unused"]), \
                patch.object(run.subprocess, "check_output", side_effect=responses):
            return run.verify_exit(SimpleNamespace(), 42, None, "test", "correct")

    def test_absence_needs_positive_matching_response(self):
        for response in (b"other\nabsent\n", b"", b"correct\nunknown\n", b"correct\nabsent\nextra\n"):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.check([response])
        checked = self.check([b"correct\npresent\n", b"correct\nabsent\n"])
        self.assertTrue(checked["host_matched"] and checked["groups_gone"])

    def test_lost_session_never_confirms_exit(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.check([subprocess.TimeoutExpired("test", 10)])
        with self.assertRaises(subprocess.TimeoutExpired):
            self.check([b"correct\nabsent\n", subprocess.TimeoutExpired("test", 10)], local=True)

