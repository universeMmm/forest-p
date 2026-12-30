"""Cold manual controls and automatic fallback outcomes stay separate."""

from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


KEY = "98" * 32
GROUPS = ((0,), (1,), (2,), (0, 1))
TRIAL = dict(seconds=2., candidates=[
    dict(ranks=list(group), setup_seconds=.5, step_seconds=[.1] * 4) for group in GROUPS])


@unittest.skipUnless(find_spec("sqlite3"), "optional SQLite history")
class ManualTimings(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.now = 1000.
        clock = patch.object(history.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def save(self, source="manual", elapsed=10., ranks=(0,), steps=256, *, key=KEY, **settings):
        self.assertTrue(history.record(self.folder, key, steps, ranks, source=source, elapsed_seconds=elapsed,
                                       calibration=TRIAL, **settings))

    def read(self, expected, **options):
        args = self.folder, KEY, 256, GROUPS
        settings = dict(max_age_seconds=3600., min_gain=.05, cached_winner=None, reuse_first_batch=True)
        settings.update(options)
        control = history.inspect(*args, **settings)
        for reader in (history.inspect, history.inspect_with_calibrations, history.inspect_calibration_samples):
            with self.subTest(reader=reader.__name__):
                manual = {(9,): [99.]}
                row = reader(*args, manual_timings=manual, repeats=3, **settings)
                self.assertEqual(control, row if reader is history.inspect else row[0])
                self.assertEqual(manual, expected)
        return control

    def test_only_explicit_singletons_at_the_same_horizon_in_commit_order(self):
        for elapsed in (4., 5., 7., 6., 10., 12., 9.):
            self.save(elapsed=elapsed)
        self.save(elapsed=8., ranks=(1,), first_batch=dict(allocations=[8], times_s=[.5]))
        self.save(ranks=(0, 1))
        self.save(steps=128)
        self.save(key="73" * 32)
        for source in ("measured", "target", "cache", "budget", "profiles", "history", "direct", "only_device"):
            self.save(source, 13.)
        self.read({(0,): [7., 6., 10., 12., 9.], (1,): [8.]}, root_costs={0: 20.})

    def test_single_snapshot_and_no_fallback_votes_costs_errors_or_splits(self):
        import sqlite3

        self.save("manual", 9.)
        self.save("measured", 8., (1,), predicted_seconds=8.)
        self.save("target", 7., (1,))
        for _ in range(3):
            self.save("fallback", 12., (1,), predicted_seconds=2., training_seconds=8.,
                      first_batch=dict(allocations=[8], times_s=[.1]))
            self.save("fallback", 12., (0, 1), first_batch=dict(allocations=[4, 4], times_s=[.2, .5]))
        errors, manual, warm = {}, {}, {}
        with patch.object(history, "_launch_window", wraps=history._launch_window) as window:
            current, samples = history.inspect_calibration_samples(
                self.folder, KEY, 256, GROUPS, repeats=3, min_gain=.05, max_age_seconds=3600.,
                cached_winner=None, reuse_first_batch=True, errors=errors, observed=True,
                manual_timings=manual, target_timings=warm)
        self.assertEqual(window.call_count, 1)
        self.assertEqual(manual, {(0,): [9.]})
        self.assertEqual(warm, {(1,): [8., 7.]})
        self.assertEqual(errors, {(1,): [0.]})
        self.assertEqual(samples, [(256, TRIAL)])
        self.assertEqual([r["runs"] for r in current["observations"]], [1, 1])
        with closing(history._connect(sqlite3, self.folder, write=False)) as db:
            rows = db.execute("SELECT predicted, first_batch, calibration FROM launches WHERE source='fallback'")
            self.assertEqual(list(rows), [(None, None, None)] * 6)

    def test_fallback_failure_but_not_success_is_a_cross_horizon_barrier(self):
        self.save()
        self.save("fallback", 0., steps=128, error=TimeoutError())
        self.save("fallback", 8.)
        self.save("manual", 11.)
        self.assertEqual(self.read({})["reason"], "recent_failure")
        self.save("measured", steps=128)
        self.read({(0,): [11.]})
        self.save("cache", 16., predicted_seconds=10.)
        self.save("fallback", 10., predicted_seconds=10.)
        self.save("cache", 16., steps=128, predicted_seconds=10.)
        self.assertEqual(self.read({})["reason"], "prediction_drift")
        self.save("measured", predicted_seconds=10.)
        self.read({})

    def test_relative_veto_cuts_prior_manual_controls_without_preventing_recovery(self):
        for _ in range(3):
            self.save()
            self.save("manual", 8., (1,))
        for _ in range(2):
            self.save("history", 11., (1,), predicted_seconds=8.)
        self.assertEqual(self.read({})["reason"], "contrary_training_times")
        for _ in range(3):
            self.save("manual", 7.)
            self.save("manual", 11., (1,))
        current = self.read({(0,): [7.] * 3, (1,): [11.] * 3})
        self.assertEqual(current["recommended_ranks"], [0])

    def test_current_ttl_covers_the_worker_start_and_late_errors_clear_output(self):
        import sqlite3

        self.save("manual", 11.)
        self.save("manual", 10.)
        self.now += 50.
        self.read({(0,): [10.]}, max_age_seconds=60.)
        self.now -= 51.
        self.assertEqual(self.read({})["reason"], "history_clock_rollback")
        self.now += 51.
        self.save("manual", 12.)
        with closing(history._connect(sqlite3, self.folder, write=True)) as db, db:
            db.execute("UPDATE launches SET first_batch='{' WHERE rowid=(SELECT max(rowid) FROM launches)")
        self.assertEqual(self.read({})["reason"], "history_unavailable")

    def test_profile_veto_removes_only_the_matching_ordinary_cache_constraint(self):
        for _ in range(3):
            self.save()
            self.save("manual", 14., (2,))
        self.save("profiles", 11., (1,), predicted_seconds=8.)
        expected = {(0,): [10.] * 3, (2,): [14.] * 3}
        first = self.read(expected, cached_winner=[1])
        self.assertEqual(first["reason"], "insufficient_cached_winner_history")
        self.save("profiles", 11., (1,), predicted_seconds=8.)
        row = self.read(expected, cached_winner=[1])
        self.assertTrue(row["discard_cache"])
        self.assertEqual(row["recommended_ranks"], [0])
        self.assertEqual(row["profile_vetoes"][0]["ranks"], [1])
        strict = self.read(expected, cached_winner=[1], strict_cache=True)
        self.assertNotIn("discard_cache", strict)
        self.assertEqual(strict["reason"], "insufficient_cached_winner_history")
        other = self.read(expected, cached_winner=[2])
        self.assertNotIn("discard_cache", other)
        self.save("measured")
        refreshed = self.read(expected, cached_winner=[1])
        self.assertNotIn("discard_cache", refreshed)
        self.assertNotIn("profile_vetoes", refreshed)
