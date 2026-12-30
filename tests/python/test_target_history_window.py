"""The target floor uses warm formal launches without admitting new votes."""

from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


KEY = "42" * 32
GROUPS = ((0,), (1,), (0, 1))


def trial(groups=GROUPS, span=4):
    return dict(seconds=1., candidates=[
        dict(ranks=list(group), setup_seconds=.5, step_seconds=[.1] * span) for group in groups])


@unittest.skipUnless(find_spec("sqlite3"), "optional SQLite history")
class TargetWindow(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.now = 1000.
        clock = patch.object(history.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def save(self, source="target", elapsed=8., group=(1,), steps=256, key=KEY, **kwargs):
        if source == "measured":
            kwargs.setdefault("calibration", trial())
        self.assertTrue(history.record(self.path, key, steps, group, source=source,
                                       elapsed_seconds=elapsed, **kwargs))

    def read(self, expected, *, steps=256, age=3600., repeats=3, width=1, **kwargs):
        args = self.path, KEY, steps, GROUPS
        settings = dict(max_age_seconds=age, min_gain=.05, cached_winner=None, reuse_first_batch=True, **kwargs)
        original = history.inspect(*args, **settings)
        settings.update(repeats=repeats, probe_window_steps=width)
        for reader in (history.inspect, history.inspect_with_calibrations, history.inspect_calibration_samples):
            with self.subTest(reader=reader.__name__):
                output = {(9,): [99.]}
                result = reader(*args, target_timings=output, **settings)
                self.assertEqual(output, expected)
                self.assertEqual(result if reader is history.inspect else result[0], original)
        return original

    def test_target_has_no_vote_error_calibration_or_partition(self):
        for elapsed in range(1, 8):
            self.save(elapsed=elapsed, predicted_seconds=.01, calibration=trial(),
                      first_batch=dict(allocations=[8], times_s=[1.]))
        self.save(group=(0,), elapsed=2.)
        self.save(group=(0, 1))
        self.save(steps=128)
        self.save(key="31" * 32)
        expected = {(1,): [3., 4., 5., 6., 7.], (0,): [2.]}
        current = self.read(expected, root_costs={1: 40.})
        self.assertEqual((current["reason"], current["observations"]), ("no_history", []))
        errors, times = {(0,): [3.]}, {}
        with patch.object(history, "_launch_window", wraps=history._launch_window) as window:
            decision, samples = history.inspect_calibration_samples(
                self.path, KEY, 256, GROUPS, repeats=3, min_gain=.05, max_age_seconds=3600.,
                cached_winner=None, reuse_first_batch=True, errors=errors, observed=True, target_timings=times)
        self.assertEqual(window.call_count, 1)
        self.assertEqual((decision, samples, errors, times), (current, [], {}, expected))

    def test_only_selected_warm_singletons_in_commit_order(self):
        self.save("measured", 6., group=(0,))
        self.save("target", 11.)
        for source in ("manual", "cache", "budget", "profiles", "history", "direct", "only_device"):
            self.save(source, 70.)
        self.save("measured", 7., group=(0, 1))
        self.save("measured", 8., steps=128)
        self.save("measured", 12., predicted_seconds=52., training_seconds=10.)
        self.save("target", 9.)
        self.read({(0,): [6.], (1,): [11., 12., 9.]}, root_costs={1: 40.})
        self.read({(1,): [8.]}, steps=128)

    def test_missing_reordered_wrapped_and_incompatible_trials_are_not_warm(self):
        for value in (None, trial(GROUPS[:2]), trial(GROUPS[::-1]), trial(span=7)):
            self.save("measured", calibration=value)
        self.read({})
        self.read({(1,): [8.]}, repeats=6, width=2)
        self.save("measured", steps=2)
        self.read({}, steps=2)
        self.save("measured", calibration=trial(span=7))
        import sqlite3
        with closing(sqlite3.connect(self.path / history._FILE)) as db, db:
            db.execute("""UPDATE launches SET first_batch='{"allocations":[8],"times_s":[1],"reference":[7]}'
                          WHERE rowid=(SELECT max(rowid) FROM launches)""")
        self.read({(1,): [8.]}, repeats=6, width=2)

    def test_cross_length_failure_and_drift_cut_times_before_recovery(self):
        self.save()
        self.save(error=RuntimeError(), steps=128)
        self.save(elapsed=20.)
        self.assertEqual(self.read({})["reason"], "recent_failure")
        self.save("measured", 9.)
        self.save("cache", 17., predicted_seconds=10.)
        self.save(elapsed=10.)
        self.read({(1,): [9., 10.]})
        self.save("cache", 16., steps=128, predicted_seconds=10.)
        self.assertEqual(self.read({})["reason"], "prediction_drift")
        self.save("measured", 11., predicted_seconds=11.)
        self.read({(1,): [11.]})

    def test_same_length_veto_cannot_be_undone_by_early_acceptance(self):
        for _ in range(3):
            self.save("manual", 10., group=(0,))
            self.save("measured", 8.)
        self.save("history", 11., predicted_seconds=8.)
        self.save(elapsed=9.)
        self.save("history", 11., predicted_seconds=8.)
        self.save(elapsed=7.)
        self.save("measured", 6., steps=128)
        self.assertEqual(self.read({})["reason"], "contrary_training_times")
        self.read({(1,): [6.]}, steps=128)
        self.save("measured", 10.)
        self.read({(1,): [10.]})

    def test_expired_worker_start_and_unavailable_store_leave_no_stale_output(self):
        self.save(elapsed=11.)
        self.save("measured", 10.)
        self.now += 50.
        self.read({(1,): [10.]}, age=60.)
        self.now -= 51.
        self.assertEqual(self.read({})["reason"], "history_clock_rollback")
        self.now += 51.
        with patch.object(history, "_connect", side_effect=OSError):
            self.assertEqual(self.read({})["reason"], "history_unavailable")
        self.save("manual", 12.)
        import sqlite3
        with closing(sqlite3.connect(self.path / history._FILE)) as db, db:
            db.execute("UPDATE launches SET first_batch='{' WHERE source='manual'")
        # A late parse error must erase the already collected target.
        self.assertEqual(self.read({})["reason"], "history_unavailable")

    def test_plain_reader_keeps_legacy_controls_without_a_calibration_column(self):
        import sqlite3
        with closing(history._connect(sqlite3, self.path, write=True)) as db, db:
            db.execute("""CREATE TABLE launches (timestamp REAL, digest TEXT, steps INTEGER, ranks TEXT,
                        source TEXT, elapsed REAL, predicted REAL, failure TEXT, first_batch TEXT)""")
            db.execute("INSERT INTO launches VALUES (?, ?, 256, '1', 'measured', 10., 10., NULL, NULL)",
                       (self.now, KEY))
        output = {(0,): [9.]}
        row = history.inspect(self.path, KEY, 256, GROUPS, target_timings=output)
        self.assertEqual(output, {})
        self.assertEqual(row["observations"][0]["runs"], 1)
