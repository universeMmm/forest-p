"""Competing evidence from complete probes and partially observed real jobs."""

from importlib.util import find_spec
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as selection, _selection_history as history
from forest_p._cluster_membership import ClusterMembership, ClusterRank


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class HistoryFallbackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pool = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "a", "mps"),
                                             ClusterRank(1, 1, 0, "a", "cpu")))
        self.policy = selection.AutoDevices(probe=self.fail, steps=100, workload="job",
                                            cache_dir=directory.name, history_dir=directory.name,
                                            probe_budget_seconds=0.)
        self.key = self.choose()["history_key"]
        self.record([1], 30.)
        self.record([0, 1], 20.)

    def record(self, ranks, seconds, count=3, error=None):
        for _ in range(count):
            self.assertTrue(history.record(self.policy.history_dir, self.key, self.policy.steps, ranks,
                                           source="manual", elapsed_seconds=seconds, error=error))

    def choose(self, *, cached=False):
        # The complete probe puts MPS first, with CPU and pair estimates
        # consistent with their subsequent real launches.
        profiles = [dict(ranks=ranks, setup_seconds=.01, step_seconds=[per_step] * 4)
                    for ranks, per_step in [([0], .05), ([1], .30), ([0, 1], .20)]]
        values = {}
        def put(key, value):
            values[key] = value.encode() if isinstance(value, str) else value

        scope = SimpleNamespace(set=put, get=values.__getitem__)
        torch = SimpleNamespace(get_num_threads=lambda: 2, version=SimpleNamespace(git_version="v"))
        with patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}), \
                patch.object(selection, "_read", return_value=profiles if cached else None):
            return selection.select(self.pool, self.policy, scope, self.fail, lambda _: None, ()).selection

    def test_unobserved_cache_winner_is_preserved_until_enough_jobs_disprove_it(self):
        for count in range(3):
            with self.subTest(previous_jobs=count):
                result = self.choose(cached=True)
                self.assertEqual((result["source"], result["selected_ranks"]), ("cache", [0]))
                self.assertEqual(result["history"]["reason"], "insufficient_cached_winner_history")
            self.record([0], 25., count=1)
        result = self.choose(cached=True)
        self.assertEqual((result["source"], result["selected_ranks"]), ("history", [0, 1]))

    def test_faster_partial_history_vetoes_a_recommendation_without_becoming_the_winner(self):
        self.assertEqual(self.choose()["source"], "history")
        for count in (1, 2):
            self.record([0], 5., count=1)
            for cached in (True, False):
                with self.subTest(previous_jobs=count, cached=cached):
                    result = self.choose(cached=cached)
                    self.assertEqual(result["history"]["reason"], "faster_partial_history")
                    self.assertIsNone(result["history"]["recommended_ranks"])
                    self.assertEqual(result["source"], "cache" if cached else "budget")
                    self.assertEqual(result["selected_ranks"], [0])

    def test_failure_still_invalidates_the_complete_profile(self):
        self.record([0, 1], 1., count=1, error=TimeoutError())
        result = self.choose(cached=True)
        self.assertEqual(result["source"], "budget")
        self.assertEqual(result["history"]["reason"], "recent_failure")
