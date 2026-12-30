"""Offline process monitoring, routing and isolated checkpoint-branch checks."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from examples.qwen_recover import generations, peer_failure, route
from benchmarks.run_qwen_link import Interrupt, branch


class LinkControlTests(unittest.TestCase):
    def test_route_requires_explicit_shrink(self):
        self.assertEqual(route(False, True, False, False), "pair")
        self.assertEqual(route(True, True, False, True), "pair")
        self.assertEqual(route(True, False, False, True), "single")
        self.assertEqual(route(True, True, True, False), "single")
        for flags in [(False, False, False, False), (False, False, False, True),
                      (False, True, True, False), (True, False, False, False)]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                route(*flags)

    def test_ssh_disconnect_unknown_peer_not_terminated(self):
        root = Mock()
        for codes in ([None], [None, None], [None, -9], [None, 0], [None, 255], [0, 1], [1, 1]):
            self.assertIsNone(peer_failure(root, codes, 8., None))
        root.terminate.assert_not_called()

    def test_error_grace_and_single_signal(self):
        root = Mock()
        root.poll.return_value = None
        notice = peer_failure(root, [None, 1], 2., None)
        self.assertEqual(notice["exit_code"], 1)
        peer_failure(root, [None, 1], 2.99, notice)
        root.terminate.assert_not_called()
        peer_failure(root, [None, 1], 3., notice)
        peer_failure(root, [None, 1], 4., notice)
        root.terminate.assert_called_once_with()
        self.assertEqual(notice["requested_seconds"], 3.)

    def test_finishing_coordinator_not_signalled(self):
        root = Mock()
        root.poll.return_value = 1
        notice = peer_failure(root, [None, 7], 1., None)
        peer_failure(root, [None, 7], 2., notice)
        root.terminate.assert_not_called()

    def _snapshot(self, directory, step):
        data = str(step).encode() * 512
        filename = f"{step:020d}-{step:020d}-{sha256(data).hexdigest()}.pt"
        path = directory / "forest-p-v1-test" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_interruption_waits_for_commit(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            link = Mock()
            link.disconnect.return_value = 2
            trigger = Interrupt()
            self._snapshot(folder, 8)
            self.assertIsNone(trigger.check(link, folder, 0.))
            self._snapshot(folder, 16)
            self.assertIsNone(trigger.check(link, folder, 0.))
            link.disconnect.assert_not_called()
            trigger.committed -= 1.
            self.assertEqual(trigger.check(link, folder, 0.)["closed"], 2)
            link.disconnect.assert_called_once_with()

    def test_damage_only_affects_disposable_copy(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            self._snapshot(root / "fault", 8)
            last = self._snapshot(root / "fault", 16)
            before = generations(root / "fault")
            self.assertEqual(branch(root, "same"), before)
            damaged = branch(root, "damaged", damage=True)
            self.assertEqual(damaged[0], before[0])
            self.assertFalse(damaged[1]["intact"])
            self.assertEqual(damaged[1]["bytes"], 128)
            self.assertEqual(generations(root / "fault"), before)
            self.assertFalse(last.samefile(root / "same" / last.parent.name / last.name))
            with self.assertRaises(FileExistsError):
                branch(root, "same", damage=True)


if __name__ == "__main__":
    unittest.main()
