"""Only complete, independent, comparable calibrations can replace a new probe."""

from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


KEY = "ab" * 32
GROUPS = [(0,), (1,), (0, 1)]


def trial(seconds=6., repeats=3, groups=GROUPS):
    return dict(seconds=seconds, candidates=[
        dict(ranks=list(group), setup_seconds=.1, step_seconds=[.25] + [.1] * repeats)
        for group in groups
    ])


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class CalibrationProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "profiles"
        self.path = self.folder / history._FILE

    def save(self, profile=None, *, steps=128, group=(0,), source="measured", elapsed=10., **kwargs):
        self.assertTrue(history.record(self.folder, KEY, steps, group, source=source, elapsed_seconds=elapsed,
                                       calibration=profile, **kwargs))

    def read(self, *, steps=512, key=KEY, groups=GROUPS, repeats=3, age=3600):
        return history.calibration_profiles(self.folder, key, steps, groups, repeats=repeats, max_age_seconds=age)

    def snapshot(self, age, *, steps=128, costs=False):
        controls, profiles, costs_seen = history.inspect_with_calibrations(
            self.folder, KEY, steps, GROUPS, repeats=3, max_age_seconds=age,
            min_gain=.05, cached_winner=None, reuse_first_batch=False, age_from_probe=costs)
        self.assertEqual(controls, history.inspect(self.folder, KEY, steps, GROUPS, max_age_seconds=age))
        self.assertEqual(profiles, self.read(steps=steps, age=age))
        return controls, profiles, costs_seen

    def test_cross_budget_returns_latest_five_complete_trials_in_order(self):
        self.save(trial())
        for source in ("manual", "budget", "cache", "history", "profiles", "direct", "only_device"):
            self.save(trial(), source=source)
        self.assertEqual(self.read(), [])
        second = trial(8.)
        second["candidates"][0]["note"] = "private-input"
        self.save(second, steps=256, group=(0, 1))
        self.assertEqual(self.read(), [(128, trial()), (256, trial(8.))])
        self.assertNotIn(b"private-input", self.path.read_bytes())
        for i in range(7):
            self.save(trial(seconds=10. + i), steps=130 + i)
        expected = [(130 + i, trial(seconds=10. + i)) for i in range(2, 7)]
        self.assertEqual(self.read(groups=iter(GROUPS)), expected)
        self.assertEqual(self.read(steps=1024), expected)

    def test_inputs_candidates_and_probe_length_must_match(self):
        self.save(trial())
        self.save(trial())
        for invalid in (dict(key="other"), dict(key="bb" * 32), dict(steps=0), dict(steps=True),
                        dict(groups=GROUPS[::-1]), dict(groups=GROUPS[:2]), dict(groups=GROUPS + [(0,)]),
                        dict(groups=[(0,), (1,), (1, 0)]), dict(groups=None), dict(age=0.), dict(age=True),
                        dict(age=float("nan")), dict(repeats=4), dict(repeats=True), dict(repeats=None),
                        dict(repeats=3.), dict(repeats=2), dict(repeats=101)):
            with self.subTest(invalid=invalid):
                self.assertEqual(self.read(**invalid), [])
        for _ in range(2):
            self.save(trial(repeats=100), steps=101)
        self.assertEqual(self.read(), [])
        self.assertEqual(self.read(repeats=100), [(101, trial(repeats=100))] * 2)

    def test_short_wrapped_sources_never_stand_in_for_new_measurement(self):
        self.save(trial(), steps=2)
        self.save(trial(), steps=3)
        self.assertEqual(self.read(), [])
        self.assertEqual(self.read(steps=2), [])
        # A probe-cost estimate at the same short budget remains valid.
        self.assertIsNotNone(history.calibration_prior(self.folder, KEY, 2, GROUPS))
        self.save(trial(), steps=4)
        self.assertEqual(self.read(), [])
        self.save(trial(), steps=4)
        self.assertEqual(self.read(), [(4, trial())] * 2)

    def test_a_bad_measurement_restarts_the_contiguous_window(self):
        self.save(trial())
        self.save(trial())
        nonfinite = trial()
        nonfinite["candidates"][0]["step_seconds"][1] = float("nan")
        for bad in (None, nonfinite, trial(repeats=4), trial(groups=GROUPS[::-1]), trial(groups=GROUPS[:2]),
                    trial(groups=[(0,), (1,), (0,)])):
            with self.subTest(bad=bad):
                self.save(bad)
                self.assertEqual(self.read(), [])
                self.save(trial())
                self.assertEqual(self.read(), [])
                self.save(trial())
                self.assertEqual(self.read(), [(128, trial())] * 2)

    def test_unreadable_payload_does_not_hide_subsequent_valid_runs(self):
        import sqlite3

        self.save(trial())
        self.save(trial())
        for payload in ("'invalid json'", "CAST(x'ff' AS TEXT)", "NULL"):
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute(f"UPDATE launches SET calibration={payload} WHERE rowid=(SELECT MAX(rowid) FROM launches)")
            self.assertEqual(self.read(), [])
            self.save(trial())
            self.assertEqual(self.read(), [])
            self.save(trial())
            self.assertEqual(len(self.read()), 2)
            self.assertEqual(history.calibration_prior(self.folder, KEY, 512, GROUPS)["runs"], 2)

    def test_profile_decisions_do_not_confirm_themselves_or_train_the_first_split(self):
        import sqlite3

        control = dict(allocations=[10, 10], times_s=[.5, 1.])
        synthetic = dict(allocations=[12, 8], times_s=[.3, .4])
        for _ in range(3):
            self.save(source="manual")
        for _ in range(2):
            self.save(group=(0, 1), source="cache", elapsed=8., first_batch=control)
        for _ in range(4):
            self.save(trial(), source="profiles", group=(0, 1), elapsed=5., first_batch=synthetic)
        decision = history.inspect(self.folder, KEY, 128, GROUPS, reuse_first_batch=True)
        self.assertIsNone(decision["recommended_ranks"])
        pair = decision["observations"][1]
        self.assertEqual((pair["runs"], pair["median_seconds"]), (2, 8.))
        self.assertEqual(pair["first_batch"], control)
        self.assertEqual(pair["partition"]["reason"], "insufficient_batches")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT first_batch, calibration FROM launches WHERE source='profiles'").fetchall()
        self.assertEqual(rows, [(None, None)] * 4)
        self.assertEqual(self.read(), [])

    def test_profile_failures_and_repeated_directional_drift_invalidate_both_uses(self):
        self.save(trial())
        self.save(trial())
        for actual in (15., 5.):
            self.save(source="profiles", error=RuntimeError("private-error"))
            self.assertEqual(self.read(), [])
            self.assertIsNone(history.calibration_prior(self.folder, KEY, 512, GROUPS))
            self.assertEqual(history.inspect(self.folder, KEY, 128, GROUPS)["reason"], "recent_failure")
            self.assertNotIn(b"private-error", self.path.read_bytes())
            self.save(trial(), predicted_seconds=10.)
            self.save(trial(), predicted_seconds=10.)
            self.save(source="profiles", elapsed=actual, predicted_seconds=10.)
            self.assertEqual(len(self.read()), 2)
            self.save(source="profiles", elapsed=actual, predicted_seconds=10.)
            self.assertEqual(history.inspect(self.folder, KEY, 128, GROUPS)["reason"], "prediction_drift")
            self.assertEqual(self.read(), [])
            self.assertIsNone(history.calibration_prior(self.folder, KEY, 512, GROUPS))
            self.save(trial(), steps=256, elapsed=actual, predicted_seconds=10.)
            self.save(trial(), predicted_seconds=10.)
            self.assertEqual(self.read(), [])

    def test_profile_age_includes_training_but_formal_controls_age_from_commit(self):
        with patch.object(history.time, "time", return_value=200.):
            self.save(trial(6.), elapsed=20.)
        with patch.object(history.time, "time", return_value=221.):
            self.save(trial(7.), elapsed=20.)
            self.save(source="manual", group=(1,), elapsed=90.)
            for costs in (False, True):
                controls, profiles, seen = self.snapshot(30., costs=costs)
                self.assertEqual([(r["ranks"], r["runs"], r["median_seconds"]) for r in controls["observations"]],
                                 [([0], 2, 20.), ([1], 1, 90.)])
                self.assertEqual(profiles, [])
                self.assertEqual(seen, [(128, 7.)] if costs else [])
                self.assertEqual(len(self.snapshot(41., costs=costs)[1]), 2)
            self.assertIsNone(history.calibration_prior(self.folder, KEY, 512, GROUPS, max_age_seconds=30.))
            prior = history.calibration_prior(self.folder, KEY, 512, GROUPS, max_age_seconds=41.)
            self.assertEqual(prior["runs"], 2)

    def test_future_failure_blocks_cross_budget_reuse_until_new_samples(self):
        with patch.object(history.time, "time", return_value=1000.):
            self.save(trial())
            self.save(trial())
        with patch.object(history.time, "time", return_value=1001.):
            self.save(steps=256, source="manual", error=TimeoutError())
        with patch.object(history.time, "time", return_value=1000.):
            controls, profiles, seen = self.snapshot(60., costs=True)
            self.assertEqual(controls["reason"], "history_clock_rollback")
            self.assertTrue(controls["invalidate"])
            self.assertEqual((profiles, seen), ([], []))
            self.assertIsNone(history.calibration_prior(self.folder, KEY, 512, GROUPS, max_age_seconds=60.))
        with patch.object(history.time, "time", return_value=1002.):
            self.save(trial())
            self.assertEqual(self.snapshot(60., costs=True)[1:], ([], [(128, 6.)]))
            self.save(trial())
            self.assertEqual(len(self.snapshot(60.)[1]), 2)

    def test_expired_intervening_failure_cannot_resurrect_pre_rollback_rows(self):
        with patch.object(history.time, "time", return_value=1000.):
            self.save(trial())
            self.save(trial())
        with patch.object(history.time, "time", return_value=900.):
            self.save(steps=256, source="manual", error=TimeoutError())
        with patch.object(history.time, "time", return_value=1001.):
            controls, profiles, seen = self.snapshot(60., costs=True)
            self.assertEqual((controls["reason"], profiles, seen), ("no_history", [], []))
            self.assertEqual(self.snapshot(3600.)[0]["reason"], "history_clock_rollback")
            self.save(trial(8.))
            self.save(trial(9.))
            self.assertEqual(self.snapshot(60.)[1], [(128, trial(8.)), (128, trial(9.))])

    def test_time_window_missing_unreadable_and_optional_storage(self):
        self.assertEqual(self.read(), [])
        self.assertFalse(self.folder.exists())
        with patch.object(history.time, "time", return_value=1000.):
            self.save(trial())
            self.save(trial())
        for now in (999.99, 1010.01):
            with patch.object(history.time, "time", return_value=now):
                self.assertEqual(self.read(age=20.), [])
        with patch.object(history.time, "time", return_value=1010.):
            self.assertEqual(self.read(age=10.), [])
            self.assertEqual(len(self.read(age=20.)), 2)
            with patch.dict("sys.modules", {"sqlite3": None}):
                self.assertEqual(self.read(), [])
            self.path.write_bytes(b"not a database")
            self.assertEqual(self.read(), [])
