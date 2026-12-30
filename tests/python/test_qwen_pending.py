"""Offline tests of the two-Mac controller's persistent SSH recovery state."""
from contextlib import nullcontext
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from benchmarks import qwen_ssh_session as session


class PendingRecoveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "checkpoints"
        self.journal = self.folder / session.JOURNAL
        self.pair = self.root / "first" / "pair"
        self.pair.mkdir(parents=True)
        self.workers = dict(hosts=["a" * 64, "b" * 64], engine="c" * 64, versions={}, files={})
        session.write(self.pair.parent / "workers.json", self.workers)
        config = self.root / "ssh.conf"
        config.touch()
        self.args = SimpleNamespace(seed=17, checkpoint_dir=self.folder, resume=True,
                                    output=self.root / "second", host="helper", port=29598,
                                    ssh_config=config, observer_socket=self.root / "watch",
                                    socket=self.root / "train", single=True, takeover_on_disconnect=False)
        self.namespace = self.folder / ("forest-p-v1-" + "d" * 64)
        self.namespace.mkdir(parents=True)
        self.snapshot(8)
        self.latest = self.snapshot(16)
        self.inventory = session.generations(self.folder)
        self.attempt = session._attempt(self.args, self.pair, 121)
        self.attempt.update(peer_group=222, inventory=session._digest(self.inventory))
        session._store_state(self.folder, status="pending", **self.attempt)

        # Keep the socket and host checks in the call path. No actual processes,
        # network connections, training environments or PyTorch are required.
        self.identity = self.mock(session, "socket_id", return_value=(1, 2, 3))
        self.inspect = self.mock(session, "inspect_workers", return_value=self.workers)
        self.local = self.mock(session.os, "killpg", create=True, side_effect=ProcessLookupError)
        self.absent = self.workers["hosts"][1].encode() + b"\nabsent\n"
        self.remote = self.mock(session.subprocess, "check_output", return_value=self.absent)

    def mock(self, obj, name, **kwargs):
        patcher = patch.object(obj, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def snapshot(self, step):
        data = f"state {step}".encode()
        target = self.namespace / f"{step:020d}-{step:020d}-{sha256(data).hexdigest()}.pt"
        target.write_bytes(data)
        return target

    def assert_blocked(self, error=session.ObservationPending):
        previous = self.journal.read_bytes()
        with self.assertRaises(error):
            session.recheck_pending(self.args)
        self.assertEqual(self.journal.read_bytes(), previous)
        self.assertFalse(self.args.output.exists())

    def test_unresolved_launch_cannot_start_either_route(self):
        self.args.observer_socket = None
        pair = self.mock(session, "train_pair")
        single = self.mock(session, "run_job")
        for self.args.single in (True, False):
            with self.subTest(single=self.args.single), self.assertRaises(session.ObservationPending):
                session._execute(self.args, interrupt=None)
            self.assertEqual(session._saved_state(self.folder)["status"], "pending")
            self.assertFalse(self.args.output.exists())
        self.inspect.assert_not_called()
        pair.assert_not_called()
        single.assert_not_called()

    def test_fresh_launch_wrong_seed_and_copied_directory_blocked(self):
        self.args.resume = False
        self.assert_blocked()
        self.args.resume = True
        self.args.seed += 1
        self.assert_blocked(ValueError)
        self.args.seed -= 1
        other = self.root / "copied"
        other.mkdir()
        self.journal = other / session.JOURNAL
        self.journal.write_bytes((self.folder / session.JOURNAL).read_bytes())
        self.args.checkpoint_dir = other
        self.assert_blocked(ValueError)
        self.inspect.assert_not_called()

    def test_corrupt_or_unfinished_journal_never_permits_restart(self):
        valid = json.loads(self.journal.read_bytes())
        for data in (b"{", b"[]", b"{}", json.dumps(dict(valid, peer_group=42)).encode()):
            with self.subTest(data=data[:10]):
                self.journal.write_bytes(data)
                self.assert_blocked(ValueError)
        session._store_state(self.folder, status="unknown", **self.attempt)
        self.assert_blocked(ValueError)
        for status in ("starting", "watching"):
            session._store_state(self.folder, status=status, **self.attempt)
            self.assert_blocked()
        self.inspect.assert_not_called()

    def test_partial_delivery_or_completion_is_never_restarted(self):
        for path in (self.pair / "report.json", self.pair / "adapter", self.pair.parent / "completed.json"):
            with self.subTest(filename=path.name):
                path.touch()
                self.assert_blocked(ValueError)
                path.unlink()
        self.assertEqual(session.generations(self.folder), self.inventory)
        self.inspect.assert_not_called()

    def test_inventory_is_rechecked_after_remote_verification(self):
        def racing_commit(*args, **kwargs):
            self.snapshot(24)
            return self.absent

        self.remote.side_effect = racing_commit
        self.assert_blocked(ValueError)
        self.remote.assert_called_once()

    def test_publication_during_recheck_blocks_takeover(self):
        def late_delivery(*args, **kwargs):
            (self.pair / "report.json").touch()
            return self.absent

        self.remote.side_effect = late_delivery
        self.assert_blocked(ValueError)
        self.remote.assert_called_once()

    def test_interrupted_verification_preserves_pending_journal_for_next_retry(self):
        self.assertEqual(session._saved_state(self.folder), dict(self.attempt, status="pending"))
        with patch("benchmarks.report.os.replace", side_effect=OSError("write failed")):
            self.assert_blocked(OSError)
        self.assertEqual(session._saved_state(self.folder), dict(self.attempt, status="pending"))
        self.assertTrue(session.recheck_pending(self.args)["groups_gone"])
        self.assertEqual(session._saved_state(self.folder), {"status": "verified"})

    def test_failure_journal_precedes_observation_attempt(self):
        folder = self.pair.parent / "other-attempt"
        self.journal.unlink()
        args = copy(self.args)
        args.worker_python = "python"
        root, peer = Mock(pid=121), Mock()
        root.poll.side_effect = [None, -15]
        peer.poll.side_effect = [None, 255]
        self.mock(session, "flags", side_effect=lambda *a, **kw: ["--timeout", "120"])
        self.mock(session, "remote", return_value=["ssh"])
        self.mock(session, "tunnel", return_value=nullcontext())
        self.mock(session, "launch", side_effect=[nullcontext(root), nullcontext(peer)])
        self.mock(session, "_wait_for_listener")
        self.mock(session, "unchanged", side_effect=[True, False])
        self.mock(session, "peer_group", return_value=222)
        self.mock(session, "group_present", return_value=True)
        self.mock(session, "sleep")

        def lost(local_group, peer_group, observer):
            self.assertFalse((folder / "command.json").exists())
            state = session._saved_state(self.folder)
            self.assertEqual(state, dict(self.attempt, status="pending", output=str(folder.resolve())))
            self.assertEqual((local_group, peer_group), (121, 222))
            raise FileNotFoundError("observer disconnected")

        self.mock(session, "await_exit", side_effect=lost)
        with self.assertRaises(session.ObservationPending):
            session.train_pair(args, folder, object())
        receipt = session._load(folder / "command.json")
        self.assertTrue(receipt["master_lost"] and receipt["peer_observed"])
        self.assertFalse(receipt["groups_gone"] or session.can_take_over(receipt))
        self.assertEqual(receipt["after"], self.inventory)
        self.assertEqual(session._saved_state(self.folder)["status"], "pending")

    def test_new_and_corrupt_generations_refused_before_contacting_observer(self):
        extra = self.snapshot(24)
        self.assert_blocked(ValueError)
        extra.unlink()
        self.latest.write_bytes(b"truncated")
        self.assert_blocked(ValueError)
        self.inspect.assert_not_called()

    def test_observer_errors_and_worker_changes_leave_state_pending(self):
        for change in (dict(hosts=self.workers["hosts"][::-1]), dict(files={"train": "changed"}),
                       dict(engine="f" * 64)):
            with self.subTest(change=change):
                self.inspect.return_value = dict(self.workers, **change)
                self.assert_blocked()
        self.remote.assert_not_called()
        self.inspect.return_value = self.workers
        self.identity.side_effect = FileNotFoundError
        self.assert_blocked()
        self.identity.side_effect = None
        self.remote.side_effect = subprocess.TimeoutExpired("ssh", 1)
        self.assert_blocked()
        self.remote.side_effect = None
        self.remote.return_value = b"unrelated\nabsent\n"
        self.assert_blocked()

    def test_live_process_on_either_machine_blocks_retry(self):
        self.local.side_effect = None
        self.assert_blocked()
        self.remote.assert_not_called()
        self.local.side_effect = ProcessLookupError
        self.remote.return_value = self.absent.replace(b"absent", b"present")
        self.assert_blocked()
        self.assertEqual(self.local.call_args_list, [call(121, 0), call(121, 0)])
        self.assertIn("222", self.remote.call_args.args[0][-1])

    def test_confirmed_exit_clears_ids_and_does_not_repeat_checks(self):
        receipt = session.recheck_pending(self.args)
        self.assertTrue(receipt["hosts_match"] and receipt["groups_gone"])
        self.assertEqual(receipt["inventory_sha256"], session._digest(self.inventory))
        self.assertEqual(session._saved_state(self.folder), {"status": "verified"})
        self.assertIsNone(session.recheck_pending(self.args))
        self.assertEqual(session.generations(self.folder), self.inventory)
        self.assertEqual(self.inspect.call_args.args[0].socket, self.args.observer_socket)
        self.local.assert_called_once_with(121, 0)
        self.remote.assert_called_once()
        self.assertNotEqual(self.args.socket, self.args.observer_socket)

    def test_verified_retry_launches_only_the_selected_route(self):
        pair = self.mock(session, "train_pair", return_value={"exit_codes": [0, 0]})
        single = self.mock(session, "run_job")
        self.mock(session, "verify_result", return_value=dict(recovery={"resumed_from_step": 16},
                                                             validation_loss=4.5))
        for use_single in (False, True):
            with self.subTest(single=use_single):
                args = copy(self.args)
                args.single = use_single
                args.output = self.root / ("local" if use_single else "both")
                session._store_state(self.folder, status="pending", **self.attempt)
                receipt = session._execute(args, interrupt=None)
                self.assertFalse(receipt["automatic"])
                self.assertEqual(receipt["phase"], "single" if use_single else "pair")
                self.assertEqual(receipt["resumed_from_step"], 16)
                self.assertTrue(session._load(args.output / "rechecked.json")["groups_gone"])
                self.assertEqual(session._saved_state(self.folder), {"status": "verified"})
                self.assertEqual((pair.called, single.called), (not use_single, use_single))
                if use_single:
                    self.assertTrue(single.call_args.kwargs["shrink"])
                pair.reset_mock()
                single.reset_mock()
