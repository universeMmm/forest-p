"""A stale recommendation cannot fall through to older timings for the same job."""

from contextlib import closing
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history

if __package__:
    from . import test_selection_load as load
else:
    import test_selection_load as load


@unittest.skipUnless(find_spec("sqlite3"), "optional SQLite history")
class FallbackSafety(unittest.TestCase):
    def setUp(self):
        self.fixture = load.SelectionLoadTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.folder = self.fixture.history
        self.path = self.folder / history._FILE
        self.now = 10000.
        clock = patch.object(history.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        # Real JSON cache and SQLite files, synthetic worker and probe times.
        measured = self.fixture.choose(checked=False)
        self.assertEqual(measured["source"], "measured")
        self.key = measured["history_key"]
        self.groups = [row["ranks"] for row in measured["candidates"]]
        self.trial = dict(seconds=measured["calibration_seconds"], candidates=measured["candidates"])
        self.now += 10

    def choose(self, **settings):
        return self.fixture.choose(checked=False, probe_budget_seconds=0., **settings)

    def save(self, source, elapsed, *, ranks=(0, 1), steps=512, prediction=None, **settings):
        self.assertTrue(history.record(self.folder, self.key, steps, ranks, source=source,
                                       elapsed_seconds=elapsed, predicted_seconds=prediction,
                                       calibration=self.trial, **settings))

    def seed(self):
        for _ in range(3):
            self.save("measured", 26., prediction=26.)
            self.save("manual", 34., ranks=(0,))
        return self.choose()

    def block(self):
        self.assertEqual(self.seed()["source"], "history")
        for elapsed in (37., 38.):
            choice = self.choose()
            self.assertEqual(choice["source"], "history")
            self.fixture.record(choice, elapsed)

    def test_missing_history_permits_cache_but_unreadable_store_cannot_hide_failure(self):
        import sqlite3

        for exists in (False, True):
            if exists:
                self.folder.mkdir(exist_ok=True)
            with patch.dict("sys.modules", {"sqlite3": None}):
                for reuse in (False, True):
                    self.assertEqual(self.choose(reuse_calibrations=reuse)["source"], "cache")
        self.assertFalse(self.path.exists())
        self.save("manual", 0., error=TimeoutError())
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN EXCLUSIVE")
            for reuse in (False, True):
                row = self.choose(reuse_calibrations=reuse)
                self.assertEqual((row["source"], row["history"]["reason"]), ("budget", "history_unavailable"))
            self.assertEqual(self.choose(fixed_ranks=(1,))["source"], "manual")
        with patch.dict("sys.modules", {"sqlite3": None}):
            self.assertEqual(self.choose()["source"], "budget")
        self.assertEqual(self.choose()["history"]["reason"], "recent_failure")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE launches SET ranks='unreadable'")
        self.assertEqual(self.choose()["history"]["reason"], "history_unavailable")
        self.path.write_bytes(b"broken")
        self.assertEqual(self.choose()["source"], "budget")

    def test_clock_reversal_cannot_hide_a_failure_behind_an_expired_commit(self):
        self.save("manual", 0., error=RuntimeError())
        self.now -= 4000
        self.save("measured", 26.)
        self.now += 4010
        for reuse in (False, True):
            row = self.choose(reuse_calibrations=reuse)
            self.assertEqual((row["source"], row["history"]["reason"]), ("budget", "history_clock_rollback"))
        self.save("measured", 26.)
        # The raw cache could belong to either side of the clock change.
        self.assertEqual(self.choose()["source"], "budget")
        self.save("measured", 26.)
        # Both post-gap profiles are identifiable in SQLite commit order.
        self.assertEqual(len(history.calibration_profiles(self.folder, self.key, 512, self.groups, repeats=3)), 2)
        self.assertEqual(self.choose(reuse_calibrations=True)["source"], "profiles")

    def test_history_veto_blocks_cache_profiles_and_probe_cost_until_remeasured(self):
        self.block()
        args = self.folder, self.key, 512, self.groups
        for settings in ({}, {"reuse_calibrations": True}, {"require_calibration_agreement": True}):
            row = self.choose(**settings)
            current = row["history"]
            self.assertEqual((row["source"], current["reason"]), ("budget", "contrary_training_times"))
            self.assertTrue(current["invalidate"] and current["discard_cache"])
            self.assertIsNone(current["recommended_ranks"])
            self.assertEqual(current["observations"], [])
            self.assertEqual(current["history_veto"]["last_seconds"], [37., 38.])
        self.assertEqual(self.choose(fixed_ranks=(1,))["source"], "manual")
        self.assertEqual(history.calibration_profiles(*args, repeats=3), [])
        self.assertIsNone(history.calibration_prior(*args))
        self.assertEqual(self.choose(steps=256)["source"], "cache")
        self.save("measured", 14., steps=256, prediction=14.)
        self.assertEqual(self.choose()["source"], "budget")
        # Commits may share a timestamp. Keep exactly the post-veto window.
        self.save("measured", 26., prediction=26.)
        current = self.choose()["history"]
        self.assertFalse(current["invalidate"])
        self.assertTrue(current["discard_cache"])
        self.assertEqual([r["runs"] for r in current["observations"]], [1])
        self.assertEqual([n for n, _ in history.calibration_profiles(*args, repeats=3)], [256, 512])
        self.assertEqual(history.calibration_prior(*args)["runs"], 2)
        self.assertEqual(self.choose()["source"], "budget")
        self.now += 1
        self.assertEqual(self.fixture.choose(checked=False)["source"], "measured")
        self.assertEqual(self.choose()["source"], "cache")

    def test_independent_new_controls_can_recover_without_old_votes(self):
        self.block()
        for _ in range(3):
            self.save("manual", 38.)
            self.save("manual", 31., ranks=(0,))
        row = self.choose()
        self.assertEqual((row["source"], row["selected_ranks"]), ("history", [0]))
        self.assertEqual([r["runs"] for r in row["history"]["observations"]], [3, 3])
        self.assertEqual(history.calibration_profiles(self.folder, self.key, 512, self.groups, repeats=3), [])
        for _ in range(2):
            self.save("history", 44., ranks=(0,), prediction=31.)
        self.assertEqual(self.choose()["history"]["history_veto"]["ranks"], [0])

    def test_same_length_veto_cannot_break_cross_length_drift_detection(self):
        self.save("cache", 18., ranks=(1,), prediction=10., steps=128)
        self.block()
        self.save("measured", 18., ranks=(1,), prediction=10.)
        for steps in (128, 512):
            row = self.choose(steps=steps, reuse_calibrations=True)
            self.assertEqual(row["history"]["reason"], "prediction_drift")
        self.save("measured", 10., ranks=(1,), prediction=10.)
        self.assertFalse(self.choose()["history"]["invalidate"])
        self.assertEqual(history.calibration_profiles(self.folder, self.key, 512, self.groups, repeats=3), [])

    def test_unmatched_forecasts_applied_splits_and_intermittent_noise_do_not_vote(self):
        before = self.seed()["history"]["observations"]
        self.save("history", 37., steps=256, prediction=26.)
        for elapsed in (37., 26., 37.):
            self.save("history", elapsed, prediction=26.)
            self.assertEqual(self.choose()["source"], "history")
        self.save("history", 37., prediction=None)
        self.save("history", 37., prediction=26.)
        self.assertEqual(self.choose()["history"]["observations"], before)
        self.save("history", 37., prediction=26.,
                  first_batch=dict(allocations=[18, 14], reference=[16, 16], times_s=[1., 2.]))
        self.assertEqual(self.choose()["source"], "history")
        self.save("history", 35., prediction=26.)
        self.save("history", 35., prediction=26.)
        self.assertEqual(self.choose()["source"], "history")
        self.assertEqual(self.choose(min_gain=.01)["history"]["reason"], "contrary_training_times")
        self.assertEqual(history.calibration_profiles(self.folder, self.key, 512, self.groups,
                                                      repeats=3, min_gain=.01), [])

    def test_target_is_diagnostic_only_and_its_failure_applies_to_all_lengths(self):
        self.seed()
        for _ in range(3):
            self.save("target", 100., prediction=26.,
                      first_batch=dict(allocations=[16, 16], times_s=[1., 2.]))
        row = self.choose(reuse_first_batch=True)
        self.assertEqual(row["source"], "history")
        self.assertNotIn("partition_hint", row)
        self.assertEqual([r["runs"] for r in row["history"]["observations"]], [3, 3])
        self.assertEqual(len(history.calibration_profiles(self.folder, self.key, 512, self.groups, repeats=3)), 3)
        self.save("target", 0., steps=256, error=RuntimeError())
        self.assertEqual(self.choose()["history"]["reason"], "recent_failure")


class RelativeTiming(unittest.TestCase):
    def test_root_fees_and_noise_must_be_covered_by_both_misses(self):
        groups = {"0": [0], "1": [1]}

        def read(controls, fees):
            rows = [("0", "manual", t, None, None, None) for t in controls]
            rows += [("1", "manual", 8., None, None, None)] * 3
            rows += [("1", "history", 10., 8., None, None)] * 2
            return history._decision(groups, rows, .05, root_costs=fees)

        self.assertNotIn("history_veto", read([10.] * 3, {1: 1., 0: 1.}))
        self.assertNotIn("history_veto", read([8., 10., 12.], {1: 1.}))
        veto = read([10.] * 3, {1: 1., 0: .1})["history_veto"]
        self.assertEqual((veto["root_cost_seconds"], veto["control_root_cost_seconds"]), (1., .1))
        self.assertAlmostEqual(veto["margin_seconds"], .505)
