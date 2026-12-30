"""Test isolated Qwen recovery with local files, no SSH, workers or PyTorch."""
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from benchmarks import qwen_ssh_session as session
from examples import qwen_offline as offline
from forest_p._training_checkpoint import _writer_lock


@skipUnless(os.name == "posix", "The two-Mac controller uses POSIX directory locks")
class OfflineRecoveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "checkpoints"
        self.namespace = self.folder / ("forest-p-v1-" + "d" * 64)
        self.namespace.mkdir(parents=True)
        self.journal = self.folder / session.JOURNAL
        self.pair = self.root / "first" / "pair"
        self.pair.mkdir(parents=True)
        self.command = self.pair / "command.json"
        self.worker_file = self.pair.parent / "workers.json"
        self.workers = dict(hosts=["a" * 64, "b" * 64], engine="c" * 64,
                            versions={"forest-p": session.VERSION}, files={"fixture/train.txt": "e" * 64})
        self.local = dict(self.workers, hosts=self.workers["hosts"][:1])
        session.write(self.worker_file, self.workers)
        self.args = SimpleNamespace(checkpoint_dir=self.folder, output=self.root / "branch", seed=17,
                                    worker_python=self.root / "python", fixture=self.root / "fixture",
                                    model_dir=self.root / "model", accept_unknown_peer=True)
        self.snapshot(8)
        self.latest = self.snapshot(16)
        self.record_failure()

        self.present = self.mock("group_present", return_value=False)
        self.inspect = self.mock("inspect_workers", return_value=self.local)
        self.train = self.mock("run_job", side_effect=AssertionError("Unsafe launch"))
        self.verify = self.mock("verify_result")
        process = patch("subprocess.Popen", side_effect=AssertionError("Unexpected process or SSH command"))
        self.addCleanup(process.stop)
        process.start()

    def mock(self, name, **kwargs):
        patcher = patch.object(offline, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def snapshot(self, step, timestamp=None, folder=None):
        data = f"state {step}".encode()
        stamp = step if timestamp is None else timestamp
        path = (folder or self.namespace) / f"{step:020d}-{stamp:020d}-{sha256(data).hexdigest()}.pt"
        path.write_bytes(data)
        return path

    def record_failure(self):
        self.inventory = session.generations(self.folder)
        self.attempt = session._attempt(self.args, self.pair, 121)
        self.attempt.update(peer_group=222, inventory=session._digest(self.inventory))
        session._store_state(self.folder, status="pending", **self.attempt)
        self.failed = dict(exit_codes=[-15, 255], cut=None, master_lost=True, detected_seconds=11.,
                           stop_seconds=12., exit_seconds=14., confirmed_seconds=14.1, peer_observed=True,
                           groups_gone=False, before=[], after=self.inventory, report_published=False,
                           adapter_published=False)
        self.command.write_text(json.dumps(self.failed))

    def originals(self):
        return {p: (p.lstat().st_ino, p.read_bytes() if p.is_file() else None)
                for root in (self.folder, self.pair.parent) for p in root.rglob("*")}

    def rejected(self, **changes):
        args = copy(self.args)
        vars(args).update(changes)
        before = self.originals()
        with self.assertRaises((ValueError, RuntimeError, OSError)):
            offline.execute(args)
        self.train.assert_not_called()
        self.verify.assert_not_called()
        self.assertEqual(self.originals(), before)

    def test_explicit_acknowledgement_and_same_seed_required(self):
        self.rejected(accept_unknown_peer=False)
        self.rejected(accept_unknown_peer=1)
        self.rejected(seed=self.args.seed + 1)

    def test_local_group_present_or_ambiguous(self):
        self.present.return_value = True
        self.rejected()
        self.present.assert_called_with(121)
        self.present.side_effect = PermissionError("Local status inaccessible")
        self.rejected()

    def test_controller_and_training_locks_each_exclude_recovery(self):
        with session.exclusive_launch(self.folder, resume=True):
            self.rejected()
        with _writer_lock(self.namespace):
            self.rejected()

    def test_original_checkpoint_directory_only(self):
        clone = copytree(self.folder, self.root / "copied")
        self.rejected(checkpoint_dir=clone)
        (self.folder / ("forest-p-v1-" + "e" * 64)).mkdir()
        self.rejected()

    def test_requires_pending_journal_with_intact_checksum(self):
        valid = json.loads(self.journal.read_bytes())
        self.journal.unlink()
        self.rejected()
        for data in ("{", "[]", json.dumps(dict(valid, local_group=122))):
            self.journal.write_text(data)
            self.rejected()
        for status in ("starting", "watching", "verified", "unknown"):
            with self.subTest(status=status):
                session._store_state(self.folder, status=status, **self.attempt)
                self.rejected()

    def test_worker_and_input_fingerprints_must_match(self):
        for change in (dict(hosts=self.workers["hosts"][1:]), dict(engine="f" * 64),
                       dict(files={"fixture/train.txt": "0" * 64}), dict(versions={})):
            with self.subTest(change=change):
                self.inspect.return_value = dict(self.local, **change)
                self.rejected()
        self.inspect.return_value = self.local
        self.worker_file.write_text(json.dumps(dict(self.workers, hosts=["a" * 64, "e" * 64])))
        self.rejected()

    def test_no_missing_or_conflicting_failure_receipt(self):
        self.command.unlink()
        self.rejected()
        for change in (dict(master_lost=False), dict(peer_observed=False), dict(groups_gone=True),
                       dict(report_published=True), dict(adapter_published=True), dict(exit_codes=[0, 255]),
                       dict(exit_codes=[-15, 1]), dict(after=self.inventory[:1])):
            with self.subTest(change=change):
                self.command.write_text(json.dumps(dict(self.failed, **change)))
                self.rejected()

    def test_partial_or_completed_original_delivery_is_never_forked(self):
        for file in (self.pair / "report.json", self.pair / "adapter", self.pair.parent / "completed.json",
                     self.pair.parent / "single"):
            with self.subTest(file=file.name):
                file.touch()
                self.rejected()
                file.unlink()

    def test_output_must_be_new_and_disjoint_from_both_originals(self):
        taken = self.root / "existing"
        taken.mkdir()
        marker = taken / "untouched"
        marker.write_bytes(b"keep")
        alias = self.root / "alias"
        alias.symlink_to(self.folder, target_is_directory=True)
        for output in (taken, self.root / "missing" / "new", self.folder / "new", self.namespace / "new", alias / "new",
                       self.pair.parent / "new", self.pair / "new"):
            with self.subTest(output=output):
                self.rejected(output=output)
        self.assertEqual(marker.read_bytes(), b"keep")

    def test_changed_inventory_or_corrupt_file_is_rejected(self):
        extra = self.snapshot(24)
        self.rejected()
        extra.unlink()
        self.latest.write_bytes(b"truncated")
        self.rejected()
        # Even a failure receipt taken after the corruption cannot bless it.
        self.record_failure()
        self.rejected()

    def test_duplicate_steps_rejected_even_if_receipt_agrees(self):
        self.snapshot(16, timestamp=99)
        self.record_failure()
        self.rejected()

    def test_discontinuous_prefix_or_already_completed_job_rejected(self):
        self.snapshot(32)
        self.record_failure()
        self.rejected()
        self.snapshot(24)
        self.record_failure()
        self.rejected()

    def test_symlinks_to_same_bytes_do_not_count_as_private_inputs(self):
        for path in (self.worker_file, self.command, self.journal, self.latest):
            with self.subTest(name=path.name):
                original = path.rename(self.root / "elsewhere")
                path.symlink_to(original)
                self.rejected()
                path.unlink()
                original.rename(path)

    def test_filename_timestamp_is_checked_independently_of_the_inventory(self):
        # The original inventory includes step and content, not the timestamp.
        step, _, digest = self.latest.name.split("-")
        self.latest.rename(self.namespace / f"{step}-bogus-{digest}")
        self.assertEqual(session.generations(self.folder), self.inventory)
        self.rejected()

    def simulate_training(self, args, folder, checkpoint, hosts, *, pair, resume, shrink):
        self.assertEqual((pair, resume, shrink), (False, True, True))
        self.assertEqual(hosts, self.local["hosts"])
        self.assertEqual(folder, self.args.output / "single")
        self.assertEqual(args.checkpoint_dir, checkpoint)
        self.assertEqual(checkpoint, self.args.output / "checkpoints")
        self.assertEqual(session.generations(checkpoint), self.inventory)
        self.assertFalse((checkpoint / session.JOURNAL).exists())
        # Both original locks must stay held for the full training interval.
        with self.assertRaises(RuntimeError), session.exclusive_launch(self.folder, resume=True):
            self.fail("The original controller lock is free")
        with self.assertRaises(RuntimeError), _writer_lock(self.namespace):
            self.fail("The original writer lock is free")
        target = checkpoint / self.namespace.name
        for path in self.namespace.glob("*.pt"):
            duplicate = target / path.name
            self.assertFalse(duplicate.samefile(path))
            self.assertEqual(duplicate.read_bytes(), path.read_bytes())
        cursor = self.inventory[-1]["step"]
        folder.mkdir()
        for step in range(cursor + 8, 33, 8):
            self.snapshot(step, folder=target)
        self.verify.return_value = dict(recovery=dict(resumed_from_step=cursor, executed_steps=32 - cursor),
                                        transport="FileStore", validation_loss=4.5)

    def test_each_incomplete_prefix_can_form_a_separate_lineage(self):
        self.latest.unlink()
        self.train.side_effect = self.simulate_training
        for cursor in (8, 16, 24):
            with self.subTest(cursor=cursor):
                if cursor != 8:
                    self.snapshot(cursor)
                self.record_failure()
                before = self.originals()
                self.args.output = output = self.root / f"branch-{cursor}"
                result = offline.execute(self.args)
                branch = session._load(output / "branch.json")
                self.assertEqual(branch, result["branch"])
                self.assertEqual(branch["source_step"], cursor)
                self.assertEqual(branch["source_sha256"], self.inventory[-1]["sha256"])
                self.assertEqual(branch["inventory_sha256"], session._digest(self.inventory))
                self.assertEqual(branch["peer_exit"], "unknown")
                self.assertEqual(branch["original_status"], "pending")
                self.assertTrue(branch["independent_files"] and branch["source_unchanged"])
                done = session._load(output / "completed.json")
                self.assertFalse(done["automatic"])
                self.assertEqual((done["phase"], done["resumed_from_step"]), ("single", cursor))
                self.assertEqual(self.args.checkpoint_dir, self.folder)
                self.assertEqual(self.originals(), before)
                self.inspect.assert_called_with(self.args, single=True)
                self.assertTrue(all(call.args == (121,) and not call.kwargs for call in self.present.call_args_list))

    def test_local_group_reappearing_after_copy_blocks_launch(self):
        self.present.side_effect = [False, True]
        self.rejected()
        self.assertFalse((self.args.output / "completed.json").exists())

    def test_late_delivery_from_original_job_blocks_success(self):
        def late_publication(*args, **kwargs):
            self.simulate_training(*args, **kwargs)
            (self.pair / "report.json").touch()

        self.train.side_effect = late_publication
        with self.assertRaises(ValueError):
            offline.execute(self.args)
        self.verify.assert_called_once()
        self.assertEqual(session._saved_state(self.folder)["status"], "pending")
        self.assertFalse((self.args.output / "branch.json").exists())
        self.assertFalse((self.args.output / "completed.json").exists())
