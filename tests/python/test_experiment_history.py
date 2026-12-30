"""Public experiment history tests with controlled callback and wall clocks."""

from dataclasses import FrozenInstanceError, replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _experiment_execution as execution
from forest_p import _experiment_history as history
from forest_p.experiments import ExperimentHistory, RunEstimate, execute_plan


def jobs():
    return dict(a=[RunEstimate(("x",), None)], b=[RunEstimate(("y",), None)])


def observation(plan, *names):
    return next(o for o in plan["history"]["observations"] if set(o["assignments"]) == set(names))


def duration(plan):
    return plan["plans"][plan["selected"]]["makespan_seconds"]


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ExperimentHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "local"
        self.history = ExperimentHistory(self.folder, "private-workload", "private-machine", max_age_seconds=60)
        self.elapsed = 0.
        timer = patch.object(execution, "perf_counter", lambda: self.elapsed)
        timer.start()
        self.addCleanup(timer.stop)
        clock = patch.object(history.store.time, "time", return_value=1000.)
        self.now = clock.start()
        self.addCleanup(clock.stop)

    def tick(self, seconds, success=True):
        self.elapsed += seconds
        return dict(quality_ok=success, log="private-result")

    def solo(self, task="a", seconds=100., success=True):
        return self.history.run({task: ("x" if task == "a" else "y",)}, lambda *_: self.tick(seconds, success))

    def simultaneous(self, seconds, success=True):
        # Advance once, after both callbacks have started and before either returns.
        barrier = Barrier(2, action=lambda: self.tick(seconds), timeout=3)

        def callback(task, resources, attempt):
            barrier.wait()
            return dict(quality_ok=success or task == "a")

        return callback

    def pair(self, seconds=100., success=True):
        return self.history.run({"a": ("x",), "b": ("y",)}, self.simultaneous(seconds, success))

    def baseline(self):
        self.solo()
        self.solo("b")
        self.pair()

    def test_serial_retry_costs_parallel_measurement_and_execution_feedback(self):
        calls = []

        def train(task, resources, attempt):
            calls.append((task, resources, attempt))
            if task == "a" and attempt == 1:
                self.tick(3)
                raise RuntimeError("private-exception")
            return self.tick(7 if task == "a" else 20)

        report = self.history.run({"b": ("x",), "a": ("x",)}, train, max_retries=1)
        self.assertEqual(calls, [("a", ("x",), 1), ("a", ("x",), 2), ("b", ("x",), 1)])
        self.assertEqual(report["history"], {"status": "recorded", "batches": 2})
        self.assertEqual(report["makespan_seconds"], 30.)
        options = jobs()
        options["b"].append(RunEstimate(("x",), None))
        serial = self.history.plan(options)
        self.assertEqual(serial["selected"], "single")
        self.assertEqual(duration(serial), 30.)
        self.assertEqual(observation(serial, "a")["retries"], 1)
        self.assertEqual(observation(serial, "a")["seconds"], 10.)
        self.solo("b", 12)
        self.assertEqual(duration(self.history.plan(options)), 22.)
        self.assertEqual(self.pair(16)["history"], {"status": "recorded", "batches": 1})
        plan = self.history.plan(options)
        self.assertEqual((plan["selected"], duration(plan)), ("independent", 16.))
        report = self.history.execute(json.loads(json.dumps(plan)), self.simultaneous(17))
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["history"]["batches"], 1)
        refreshed = self.history.plan(options)
        self.assertEqual(observation(refreshed, "a", "b")["samples"], 2)
        self.assertEqual(duration(refreshed), 16.5)
        self.assertIsNone(options["a"][0].seconds)

    def test_concurrent_time_never_supplies_missing_standalone_estimates(self):
        self.pair()
        plan = self.history.plan(jobs())
        self.assertIsNone(plan["selected"])
        self.assertEqual(plan["missing_tasks"], ["a", "b"])
        self.assertEqual(len(plan["history"]["observations"]), 1)
        self.assertIsNone(self.history.plan({"a": jobs()["a"]})["selected"])
        self.solo()
        self.assertEqual(self.history.plan(jobs())["missing_tasks"], ["b"])
        run = Mock()
        with self.assertRaises(ValueError):
            self.history.run({"a": ("x", "y"), "b": ("y",)}, run)
        run.assert_not_called()

    def test_execute_splits_the_makespan_between_waves_with_retries(self):
        self.baseline()
        self.history.run({"c": ("z",)}, lambda *_: self.tick(30.))
        options = dict(jobs(), c=[RunEstimate(("z",), None)])
        plan = self.history.plan(options)
        pair = self.simultaneous(105.)

        def train(task, resources, attempt):
            if task == "c":
                return self.tick(15., attempt == 2)
            return pair(task, resources, attempt)

        report = self.history.execute(plan, train, max_retries=1)
        self.assertEqual(report["makespan_seconds"], 135.)
        self.assertEqual(report["history"]["batches"], 2)
        updated = self.history.plan(options)
        self.assertEqual(observation(updated, "c")["retries"], 1)
        self.assertEqual(observation(updated, "c")["seconds"], 30.)
        self.assertEqual(observation(updated, "a", "b")["seconds"], 102.5)
        self.assertEqual(duration(updated), 132.5)

    def test_explicit_estimates_exclusions_and_overrides_are_preserved(self):
        self.solo()
        alternatives = {"a": [RunEstimate(("x",), None), RunEstimate(("y",), 50., True)]}
        plan = self.history.plan(alternatives, overrides={"a": ("x",)})
        self.assertEqual(duration(plan), 100.)
        self.assertEqual(duration(self.history.plan({"a": [RunEstimate(("x",), 12., True)]})), 12.)
        for option in (RunEstimate(("x",), None, False), RunEstimate(("x",), None, available=False),
                       RunEstimate(("x",), None, failure="failed"), RunEstimate(("x",), 2.)):
            self.assertIsNone(self.history.plan({"a": [option]})["selected"])
        with self.assertRaises(ValueError):
            self.history.plan(jobs(), overrides={"b": ("y",)})
        with self.assertRaises(ValueError):
            self.history.plan({"a": jobs()["a"] * 2})

    def test_failed_or_nonoverlapping_runs_cannot_confirm_a_pair(self):
        self.baseline()
        self.assertFalse(self.pair(success=False)["quality_ok"])
        self.assertEqual(duration(self.history.plan(jobs())), 200.)
        self.pair()
        self.assertEqual(duration(self.history.plan(jobs())), 100.)
        # The second callback starts at exactly the first one's end.
        tasks = [dict(task=t, resources=[r], start_seconds=start, end_seconds=start + 50.,
                      quality_ok=True, retries=0) for t, r, start in [("a", "x", 0.), ("b", "y", 50.)]]
        with patch.object(history, "_assigned", return_value=dict(tasks=tasks, makespan_seconds=100.)):
            self.history.run({"a": ("x",), "b": ("y",)}, Mock())
        plan = self.history.plan(jobs())
        self.assertEqual(observation(plan, "a", "b")["rejection"], "failed_or_no_overlap")
        self.assertEqual(duration(plan), 200.)
        self.solo(success=False)
        self.assertEqual(self.history.plan(jobs())["missing_tasks"], ["a"])

    def test_parallel_drift_threshold_and_confirmation(self):
        self.baseline()
        self.pair(115.)
        self.assertEqual(duration(self.history.plan(jobs())), 107.5)
        self.pair(133.)
        plan = self.history.plan(jobs())
        self.assertEqual(observation(plan, "a", "b")["rejection"], "timing_changed")
        self.assertEqual(duration(plan), 200.)
        self.pair(133.)
        self.assertEqual(duration(self.history.plan(jobs())), 133.)

    def test_member_drift_stays_invalid_beyond_five_recent_observations(self):
        self.baseline()
        for _ in range(6):
            self.solo(seconds=120.)
            plan = self.history.plan(jobs())
            # Even when the original solo expires, the old pair must no
            # longer be present for the scheduler to reconsider.
            self.assertFalse(any(len(r["assignments"]) == 2 for r in plan["history"]["observations"]))
            self.assertEqual(duration(plan), 220.)
        self.assertEqual(observation(plan, "a")["samples"], 5)
        self.pair()
        self.assertEqual(duration(self.history.plan(jobs())), 100.)

    def test_explicit_solo_costs_outside_the_drift_band_disable_old_pairs(self):
        self.baseline()
        for seconds in (84., 85., 115., 116.):
            with self.subTest(seconds=seconds):
                options = jobs()
                options["a"] = [RunEstimate(("x",), seconds, True)]
                plan = self.history.plan(options)
                self.assertEqual(duration(plan), 100. if 85 <= seconds <= 115 else seconds + 100.)
        self.solo(seconds=110.)
        # A 122-second measurement differs from the recent median (105) by
        # over 15 percent even though it is close to the latest result (110).
        self.assertEqual(duration(self.history.plan(dict(jobs(), a=[RunEstimate(("x",), 122., True)]))), 222.)

    def test_fractional_change_threshold_includes_both_boundaries(self):
        self.solo(seconds=1.)
        self.solo("b", 1.)
        self.pair(1.)
        for seconds in (.849999, .85, 1.15, 1.150001):
            with self.subTest(seconds=seconds):
                plan = self.history.plan(dict(jobs(), a=[RunEstimate(("x",), seconds, True)]))
                self.assertEqual(duration(plan), 1. if .85 <= seconds <= 1.15 else seconds + 1.)

    def test_environment_changes_before_and_during_runs(self):
        self.solo()
        options = {"a": jobs()["a"]}
        plan = self.history.plan(options)
        with self.assertRaises(FrozenInstanceError):
            self.history.workload = "changed"
        for change in (dict(workload="new-data"), dict(environment="new-link")):
            other = replace(self.history, **change)
            self.assertEqual(other.plan(options)["history"]["status"], "miss")
            with self.assertRaises(ValueError):
                other.execute(plan, Mock())
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1234"}):
            def change_during_run(*args):
                os.environ["OMP_NUM_THREADS"] = "1235"
                return self.tick(2)

            report = self.history.run({"a": ("x",)}, change_during_run)
            self.assertEqual(report["history"], {"status": "environment_changed", "batches": 0})
        self.assertEqual(duration(self.history.plan(options)), 100.)

    def test_changed_expired_tampered_or_bypassed_plans_do_not_launch(self):
        self.solo()
        options = {"a": jobs()["a"]}
        plan = self.history.plan(options)
        callback = Mock()
        with self.assertRaises(ValueError):
            execute_plan(plan, callback)
        changed = json.loads(json.dumps(plan))
        changed["plans"]["single"]["schedule"][0]["resources"] = ["other-device"]
        with self.assertRaises(ValueError):
            self.history.execute(changed, callback)
        self.solo(seconds=110.)
        with self.assertRaises(ValueError):
            self.history.execute(plan, callback)
        fresh = self.history.plan(options)
        self.now.return_value += 61.
        self.assertEqual(self.history.plan(options)["history"]["status"], "expired")
        with self.assertRaises(ValueError):
            self.history.execute(fresh, callback)
        callback.assert_not_called()

    def test_execution_uses_a_frozen_copy_during_history_recheck(self):
        self.solo()
        plan = self.history.plan({"a": jobs()["a"]})
        recent = history.store.recent

        def mutate_original(*args, **kwargs):
            plan["plans"]["single"]["schedule"][0]["resources"][0] = "different-device"
            return recent(*args, **kwargs)

        callback = Mock(side_effect=lambda *_: self.tick(100.))
        with patch.object(history.store, "recent", side_effect=mutate_original):
            report = self.history.execute(plan, callback)
        callback.assert_called_once_with("a", ("x",), 1)
        self.assertTrue(report["quality_ok"])

    def test_sensitive_names_results_and_failures_stay_out_of_the_database(self):
        def fail(*args):
            self.tick(1.)
            raise RuntimeError("private-exception")

        assignments = {"private-task": ("private-device",)}
        self.history.run(assignments, fail)
        self.history.run(assignments, lambda *_: self.tick(1.))
        self.assertTrue(any(self.folder.iterdir()))
        for file in self.folder.iterdir():
            self.assertNotIn(b"private-", file.read_bytes())

    def test_unwritable_history_never_blocks_explicit_work(self):
        self.folder.write_text("reserved")
        report = self.solo()
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["history"], {"status": "unavailable", "batches": 0})
        options = {"a": [RunEstimate(("x",), 2., True)]}
        plan = self.history.plan(options)
        self.assertEqual(plan["history"]["status"], "unavailable")
        self.assertTrue(self.history.execute(plan, lambda *_: self.tick(2.))["quality_ok"])
        self.assertEqual(self.folder.read_text(), "reserved")
