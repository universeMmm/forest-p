"""Clock and evidence boundaries with a real on-disk observation store."""
from contextlib import closing, contextmanager
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_execution, _experiment_store, _series_execution
from forest_p.experiments import ExperimentHistory, RunEstimate, SeriesSpec


PAIR = {"a": ("cpu",), "b": ("mps",)}
JOBS = {name: [RunEstimate(group)] for name, group in PAIR.items()}
SINGLE = {"a": JOBS["a"]}


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "private"
        self.history = ExperimentHistory(self.directory, "model", "host", max_age_seconds=10.)
        self.now = 100.
        self.t = 0.
        for hook in (patch("time.time", lambda: self.now),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.t),
                     patch.object(_series_execution, "perf_counter", lambda: self.t)):
            hook.start()
            self.addCleanup(hook.stop)

    def tick(self, seconds, ok=True):
        self.t += seconds
        return dict(quality_ok=ok)

    def solo(self, name="a", seconds=10., *, ok=True):
        return self.history.run({name: PAIR[name]}, lambda *_: self.tick(seconds, ok))

    def pair(self, seconds=12.):
        barrier = Barrier(2, action=lambda: self.tick(seconds), timeout=4)

        def run(*args):
            barrier.wait()
            return dict(quality_ok=True)

        self.history.run(PAIR, run)

    def inspect(self, **kwargs):
        return self.history.plan(JOBS, diagnose=True, inspect_batches=[PAIR], **kwargs)["history"]["diagnostics"]

    def test_first_use_single_snapshot_and_no_implicit_training(self):
        with patch.object(_experiment_store, "recent", wraps=_experiment_store.recent) as read:
            cold = self.inspect()
            read.assert_called_once()
        self.assertFalse(self.directory.exists())
        self.assertEqual(cold["state"], "miss")
        self.assertIsNone(cold["next_expiry_seconds"])
        self.assertEqual([m["assignments"] for m in cold["measurements"]], [{"a": ["cpu"]}, {"b": ["mps"]}])
        self.assertNotIn("diagnostics", self.history.plan(JOBS)["history"])
        for flag in (1, None, "yes"):
            with self.assertRaises(ValueError):
                self.history.plan(JOBS, diagnose=flag)

    def test_partial_expiry_at_exact_boundary_excludes_irrelevant_expired_timings(self):
        self.solo()
        self.now = 104.
        self.solo("b")
        self.now = 110.
        hot = self.inspect()
        self.assertEqual((hot["current_records"], hot["expired_records"], hot["next_expiry_seconds"]), (2, 0, 0.))
        self.assertEqual(hot["measurements"][0]["reason"], "missing_overlap")
        self.now = 111.
        partial = self.inspect()
        self.assertEqual((partial["state"], partial["current_records"], partial["expired_records"]),
                         ("partially_expired", 1, 1))
        self.assertEqual(partial["next_expiry_seconds"], 3.)
        self.assertEqual(partial["newest_age_seconds"], 7.)
        self.assertEqual(partial["measurements"], [dict(mode="run", assignments={"a": ["cpu"]}, reason="expired",
                                                       needed=1, expired_records=1)])
        self.now = 115.
        expired = self.inspect()
        self.assertEqual(expired["state"], "expired")
        self.assertEqual(expired["newest_age_seconds"], 11.)
        self.assertIsNone(expired["next_expiry_seconds"])

    def test_do_not_suggest_conflicts_failures_or_unauthorized_overlap(self):
        self.solo(ok=False)
        self.solo("b")
        self.assertEqual(self.inspect()["measurements"], [])
        self.solo()
        self.assertEqual(self.inspect(max_concurrent=1)["measurements"], [])
        self.assertEqual(self.inspect(strategy="single")["measurements"], [])
        self.assertEqual(self.inspect()["measurements"][0]["assignments"], {"a": ["cpu"], "b": ["mps"]})
        explicit = {"a": [RunEstimate(("cpu",), 1., True)], "b": [RunEstimate(("mps",), available=False)]}
        info = self.history.plan(explicit, diagnose=True, inspect_batches=[PAIR])["history"]
        self.assertEqual(info["diagnostics"]["measurements"], [])

    def test_unavailable_profile_has_unknown_counts_and_does_not_touch_disk(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "uncertain"}) as observe, \
                patch.object(_experiment_store, "recent", side_effect=AssertionError):
            cold = self.inspect()
        observe.assert_called_once()
        self.assertEqual(cold["state"], "cpu_load_uncertain")
        self.assertIsNone(cold["expired_records"])
        self.assertIsNone(cold["current_records"])
        self.assertEqual(cold["measurements"], [])

    def test_profile_requires_two_stable_overlaps_and_drift_is_visible(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            self.solo()
            self.solo("b")
            self.pair()
            self.assertEqual(self.inspect()["measurements"][0]["reason"], "insufficient_samples")
            self.pair(19.)
            info = self.inspect()
            self.assertEqual(info["measurements"][0]["reason"], "timing_changed")
            self.assertEqual(info["measurements"][0]["needed"], 1)
            self.assertEqual(info["changed_assignments"], [{"a": ["cpu"], "b": ["mps"]}])
            self.pair(19.)
            self.assertEqual(self.inspect()["changed_assignments"], [])
            self.assertEqual(self.inspect()["measurements"], [])

    def test_legacy_pair_does_not_revive_when_prior_solo_expires(self):
        self.solo()
        self.now = 101.
        self.solo("b", 20.)
        self.now = 102.
        self.pair()
        self.assertEqual(self.history.plan(JOBS)["selected"], "independent")
        self.now = 103.
        self.solo(seconds=20.)
        self.assertEqual(self.inspect()["changed_assignments"], [{"a": ["cpu"]}])
        self.now = 111.
        plan = self.history.plan(JOBS)
        self.assertEqual(plan["plans"][plan["selected"]]["makespan_seconds"], 40.)
        self.assertEqual(self.inspect()["measurements"][0]["reason"], "missing_overlap")

    def test_no_suggestions_when_fixed_groups_or_quality_make_strategy_impossible(self):
        for strategy, jobs in (("single", JOBS), ("joint", {
                "a": [RunEstimate(("cpu", "mps"))], "b": [RunEstimate(("cpu", "cuda"))]})):
            plan = self.history.plan(jobs, strategy=strategy, diagnose=True)
            diagnostics = plan["history"]["diagnostics"]
            self.assertTrue(diagnostics["no_common_group"])
            self.assertEqual(diagnostics["measurements"], [])
        invalid = dict(JOBS, a=[RunEstimate(("cpu",), quality_ok=False)])
        for strategy in ("auto", "independent", "mixed"):
            plan = self.history.plan(invalid, strategy=strategy, diagnose=True)
            diagnostics = plan["history"]["diagnostics"]
            self.assertEqual(diagnostics["blocked_tasks"], ["a"])
            self.assertEqual(diagnostics["measurements"], [])

    def test_drift_requires_a_new_confirmation_even_when_the_old_median_changes(self):
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            for separate in (False, True):
                self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=separate)
                self.now = 100.
                self.pair(10.)
                self.now = 101.
                self.pair(11.5)
                self.now = 102.
                self.solo("a", 20.)
                self.now = 103.
                self.solo("b", 20.)
                self.now = 104.
                self.pair(12.9)
                for self.now in (104., 110., 110.1, 111.1):
                    pending = self.inspect()["measurements"]
                    self.assertEqual(pending[0]["reason"], "timing_changed")
                    self.assertEqual(pending[0]["needed"], 1)
                    self.assertAlmostEqual(self.history.plan(JOBS)["plans"]["independent"]["makespan_seconds"], 40.)
                self.pair(13.1)
                self.assertEqual(self.inspect()["measurements"], [])
                self.assertAlmostEqual(self.history.plan(JOBS)["plans"]["independent"]["makespan_seconds"], 13.)

    def test_rollback_cannot_hide_failure_or_unblock_fallback(self):
        self.solo()
        plan = self.history.plan(SINGLE)
        self.now = 106.
        self.solo(ok=False)
        self.now = 104.
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "Plan again"):
            self.history.execute(plan, callback)
        blocked = self.history.plan(SINGLE, diagnose=True, fallbacks={"chosen": {"a": ("cpu",)}})
        self.assertEqual(blocked["history"]["diagnostics"]["state"], "clock_conflict")
        self.assertIsNone(blocked["history"]["fallback"]["suggested"])
        self.assertIsNone(blocked["selected"])
        with self.assertRaises(ValueError):
            self.history.execute_fallback(blocked, callback)
        callback.assert_not_called()
        self.assertTrue(self.solo()["quality_ok"])
        self.now = 107.
        self.assertEqual(self.inspect()["current_records"], 1)

    def test_clock_change_cannot_hide_new_failure_after_rollback_write(self):
        self.solo()
        self.now = 96.
        self.solo(ok=False)
        for self.now in (101., 107.):
            self.assertIsNone(self.history.plan(SINGLE)["selected"])

    def test_clock_reversal_before_first_dispatch_and_equal_cost_refresh(self):
        self.solo()
        self.now = 109.
        plan = self.history.plan(SINGLE)
        callback = Mock()
        for self.now in (108., 111.):
            with self.assertRaises(ValueError):
                self.history.execute(plan, callback)
        self.solo()
        self.assertEqual(self.history.plan(SINGLE)["history"]["snapshot"], plan["history"]["snapshot"])
        with self.assertRaisesRegex(ValueError, "expired"):
            self.history.execute(plan, callback)
        callback.assert_not_called()

    def test_seal_covers_diagnostics_and_ttl_even_with_identical_history(self):
        self.solo()
        plan = self.history.plan(SINGLE, diagnose=True)
        callback = Mock(side_effect=lambda *_: self.tick(10.))
        self.now = 111.
        with self.assertRaisesRegex(ValueError, "validity"):
            replace(self.history, max_age_seconds=20.).execute(plan, callback)
        self.now = 100.
        changed = json.loads(json.dumps(plan))
        changed["history"]["diagnostics"]["expired_records"] = 999
        with self.assertRaisesRegex(ValueError, "modified"):
            self.history.execute(changed, callback)
        callback.assert_not_called()
        self.assertTrue(self.history.execute(json.loads(json.dumps(plan)), callback)["quality_ok"])
        callback.assert_called_once_with("a", ("cpu",), 1)

    def test_legacy_reversed_timestamps_block_until_manual_work(self):
        import sqlite3
        self.solo()
        self.solo(ok=False)
        with closing(sqlite3.connect(self.directory / _experiment_store._FILE)) as db, db:
            db.execute("UPDATE observations SET timestamp=99 WHERE quality_ok=0")
        self.assertEqual(self.inspect()["state"], "clock_conflict")
        self.solo()
        self.assertEqual(self.inspect()["current_records"], 1)

    def test_invalid_wall_clock_cannot_enable_a_fallback_or_store_a_timing(self):
        self.solo(ok=False)
        for self.now in (float("inf"), float("nan"), -1.):
            plan = self.history.plan(SINGLE, fallbacks={"one": {"a": ("cpu",)}})
            self.assertIsNone(plan["history"]["fallback"]["suggested"])
            self.assertEqual(self.solo()["history"]["status"], "unavailable")

    def test_series_evidence_keeps_order_and_never_starts_an_expired_session(self):
        @contextmanager
        def session(spec):
            yield lambda *_: self.tick(1.)

        spec = SeriesSpec(("b", "a"), "cpu", "base")
        jobs = {name: SINGLE["a"] for name in PAIR}
        for _ in range(2):
            self.history.run_series(spec, session)
        plan = self.history.plan(jobs, series=spec, diagnose=True)
        self.assertEqual(plan["selected"], "series")
        self.now += 11.
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "expired"):
            self.history.execute(plan, callback, open_series=callback)
        callback.assert_not_called()
        result = self.history.plan(jobs, series=spec, strategy="series", diagnose=True)
        self.assertEqual(result["history"]["diagnostics"]["measurements"], [
            dict(mode="run_series", tasks=["b", "a"], resource="cpu", needed=2, reason="expired", expired_records=2)])
