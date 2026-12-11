"""Checks for the lifetime and admission of the auxiliary gradient reader."""

from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from forest_p._group_gradient_prefetch import GroupGradientPrefetch


class PrefetchTests(TestCase):
    def make_reader(self):
        client = SimpleNamespace(set_timeout=Mock())
        store = SimpleNamespace(timeout=timedelta(seconds=3), clone=Mock(return_value=client))
        hint = GroupGradientPrefetch(store, rank=2, chunk_limit=8)
        self.addCleanup(hint.close)
        return store, client, hint

    def test_only_consecutive_committed_slow_reads_open_and_fast_reads_close(self):
        store, client, hint = self.make_reader()
        frame = {"phase": 2}, b"gradient", 5
        receive = Mock(return_value=frame)
        clock = []
        hint.observe(.018)
        hint.observe(.003)
        hint.observe(.018)
        self.assertIsNone(hint.start(receive, "train/2/host2", clock))
        store.clone.assert_not_called()

        hint.observe(.018)
        future = hint.start(receive, "train/2/host2", clock)
        self.assertEqual(hint.finish(future, clock), frame)
        receive.assert_called_once_with(client, "train/2/host2", batch_gradient_chunks=8,
                                        gradient_clock=clock, strict_gradient_bound=True)
        self.assertIsNotNone(hint.executor)
        hint.observe(.005)
        self.assertIsNotNone(hint.executor)
        hint.observe(.005)
        self.assertIsNone(hint.executor)
        self.assertFalse(hint.enabled)
        client.set_timeout.assert_called_once_with(timedelta(seconds=1))
        self.assertEqual(store.timeout, timedelta(seconds=3))

    def test_failed_read_discards_its_sample_and_stops_further_speculation(self):
        store, _, hint = self.make_reader()
        hint.observe(.018)
        hint.observe(.018)
        clock = [.019]
        receive = Mock(side_effect=RuntimeError("reader error"))
        future = hint.start(receive, "train/2/host2", clock)
        self.assertIsNone(hint.finish(future, clock))
        self.assertFalse(clock)
        self.assertTrue(hint.failed)
        self.assertIsNone(hint.executor)
        hint.observe(.018)
        hint.observe(.018)
        self.assertIsNone(hint.start(receive, "train/3/host2", []))
        store.clone.assert_called_once()
