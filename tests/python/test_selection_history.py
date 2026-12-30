"""Private, bounded evidence for device selection. No hardware or torch required."""

from contextlib import closing
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


KEY = "ab" * 32
GROUPS = ((0,), (1,), (0, 1))


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class SelectionHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "private"
        self.path = self.folder / history._FILE

    def save(self, ranks=(0,), elapsed=10., source="cache", **kwargs):
        self.assertTrue(history.record(self.folder, KEY, 100, ranks, source=source,
                                       elapsed_seconds=elapsed, **kwargs))

    def read(self, candidates=GROUPS, **kwargs):
        result = history.inspect(self.folder, KEY, 100, candidates, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_opt_in_only_and_missing_dependency(self):
        self.assertFalse(history.record(None, KEY, 100, [0], source="cache", elapsed_seconds=1))
        self.assertFalse(self.read()["observations"])
        with patch.dict("sys.modules", {"sqlite3": None}):
            self.assertFalse(history.record(self.folder, KEY, 100, [0], source="cache", elapsed_seconds=1))
            self.assertFalse(self.read()["observations"])
        self.assertFalse(self.folder.exists())

    def test_first_batch_only_keeps_numeric_timing_and_partition(self):
        batch = dict(allocations=[3, 2], times_s=[.12, .25])
        self.save((0, 1), first_batch={**batch, "input": "not-stored"})
        self.assertEqual(self.read()["observations"][0]["first_batch"], batch)
        self.assertNotIn(b"not-stored", self.path.read_bytes())
        self.save((0,), first_batch={"allocations": ["not-stored"], "times_s": [.2]})
        self.assertIsNone(self.read()["observations"][0]["first_batch"])

    def test_isolate_environment_budget_ranks_and_time(self):
        with patch.object(history.time, "time", return_value=1000):
            self.save(ranks=[0, 1])
            self.assertEqual(self.read()["observations"][0]["ranks"], [0, 1])
            self.assertFalse(self.read(candidates=((1, 0),))["observations"])
            for digest, steps in (("11" * 32, 100), (KEY, 99)):
                self.assertFalse(history.inspect(self.folder, digest, steps, GROUPS)["observations"])
        for now in (999, 1011):
            with patch.object(history.time, "time", return_value=now):
                self.assertFalse(self.read(max_age_seconds=10)["observations"])

    def test_needs_independent_runs_and_single_device_baseline(self):
        for elapsed in (8.1, 8.0, 7.9):
            self.save((0, 1), elapsed)
            self.save((1, 0), elapsed + 5)
        self.assertIsNone(self.read(GROUPS + ((1, 0),))["recommended_ranks"])
        for source in ("cache", "budget", "history", "history"):
            self.save(source=source)
        self.assertIsNone(self.read()["recommended_ranks"])
        self.save(source="manual")
        decision = self.read()
        self.assertEqual(decision["recommended_ranks"], [0, 1])
        self.assertEqual(decision["observations"][0]["runs"], 3)
        self.assertEqual(decision["observations"][1]["median_seconds"], 8.)
        self.assertAlmostEqual(decision["observations"][1]["mad_seconds"], .1)
        self.assertIsNone(self.read(min_gain=.2)["recommended_ranks"])

    def test_window_discards_old_runs_and_abstains_on_noise(self):
        for t in (12., 12., 12., 10., 10., 10., 10., 10.):
            self.save(elapsed=t)
        for t in (7., 9., 11.):
            self.save((0, 1), t)
        decision = self.read()
        self.assertEqual(decision["observations"][0]["runs"], 5)
        self.assertEqual(decision["reason"], "uncertain_gain")
        self.assertIsNone(decision["recommended_ranks"])

    def test_repeated_same_direction_prediction_error_expires_profile(self):
        for actual in (16., 4., 10., 5.):
            self.save(elapsed=actual, predicted_seconds=10.)
            self.assertFalse(self.read()["invalidate"])
        self.save(ranks=(1,), elapsed=18., predicted_seconds=10.)
        self.assertFalse(self.read()["invalidate"])
        self.save(elapsed=4., predicted_seconds=10.)
        self.assertEqual(self.read()["reason"], "prediction_drift")
        self.save(source="budget")
        self.assertTrue(self.read()["invalidate"])
        self.save(source="measured", predicted_seconds=5.)
        self.assertFalse(self.read()["invalidate"])
        self.save(predicted_seconds=5.)
        self.assertTrue(self.read()["invalidate"])

    def test_failed_launch_records_category_only_and_recovers_after_trial(self):
        import sqlite3

        self.save(source="path-to-data", error=RuntimeError("private sample"), elapsed=0.)
        self.assertTrue(self.read()["invalidate"])
        self.assertFalse(self.read(((1,),))["invalidate"])
        self.assertEqual(self.read()["observations"][0]["failures"], 1)
        with closing(sqlite3.connect(self.path)) as db:
            source, failure = db.execute("SELECT source, failure FROM launches").fetchone()
        self.assertEqual((source, failure), ("other", "RuntimeError"))
        self.assertNotIn(b"private sample", self.path.read_bytes())
        self.assertNotIn(b"path-to-data", self.path.read_bytes())
        if os.name == "posix":
            self.assertFalse(self.path.stat().st_mode & 0o077)
        self.save(source="measured", error=TimeoutError("still failed"))
        self.assertEqual(self.read()["reason"], "recent_failure")
        self.save(ranks=(1,), source="measured")
        self.assertFalse(self.read()["invalidate"])

    def test_global_capacity_and_lock_contention(self):
        import sqlite3

        with patch.object(history, "_LIMIT", 3):
            self.save(error=TimeoutError())
            for steps in (5, 10, 20):
                self.assertTrue(history.record(self.folder, KEY, steps, [0], source="cache", elapsed_seconds=3))
        self.assertFalse(self.read()["invalidate"])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM launches").fetchone(), (3,))
            db.execute("BEGIN EXCLUSIVE")
            self.assertFalse(history.record(self.folder, KEY, 100, [0], source="cache", elapsed_seconds=2))
            self.assertFalse(self.read()["observations"])

    def test_invalid_or_unreadable_records_do_not_block_training(self):
        for key, ranks, elapsed in (("private", [0], 1), (KEY, [], 1), (KEY, [0, 0], 1),
                                    (KEY, [True], 1), (KEY, [0], float("nan")), (KEY, [0], 0)):
            self.assertFalse(history.record(self.folder, key, 100, ranks, source="cache", elapsed_seconds=elapsed))
        self.save()
        self.path.write_bytes(b"corrupt database")
        self.assertFalse(self.read()["observations"])
        for root in (self.folder, self.path):
            self.assertFalse(history.record(root, KEY, 100, [0], source="cache", elapsed_seconds=2))
