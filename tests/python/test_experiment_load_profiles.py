"""Exercise the public scheduler against isolated CPU load histories and a fake clock."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_execution
from forest_p.experiments import ExperimentHistory, RunEstimate


GPU, CPU = ("gpu",), ("cpu",)
PAIR = {"a": GPU, "b": CPU}


def jobs(**assignments):
    return {task: [RunEstimate(group)] for task, group in assignments.items()}


def overlap(plan):
    return next(row for row in plan["history"]["observations"] if len(row["assignments"]) == 2)


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ExperimentLoadProfileTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = ExperimentHistory(Path(folder.name) / "history", "model", "host", max_age_seconds=60,
                                         cpu_resources=CPU, separate_cpu_load=True)
        self.state = "clear"
        self.elapsed = 0.
        self.now = 1000.
        for hook in (patch.object(_cpu_load, "observe", self.observe),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
                     patch("time.time", lambda: self.now)):
            hook.start()
            self.addCleanup(hook.stop)

    def observe(self):
        self.elapsed += .125
        fractions = {"clear": [.2] * 3, "busy": [.8] * 3, "uncertain": [.4] * 3, "unavailable": []}
        return dict(status=self.state, logical_cpus=0 if self.state == "unavailable" else 8,
                    busy_fractions=fractions[self.state], seconds=.125)

    def tick(self, seconds, ok=True):
        self.elapsed += seconds
        return dict(quality_ok=ok)

    def solo(self, task, group, seconds, *, ok=True):
        return self.history.run({task: group}, lambda *_: self.tick(seconds, ok))

    def pair(self, seconds, *, ok=True):
        ready = Barrier(2, action=lambda: self.tick(seconds), timeout=3)

        def run(task, resources, attempt):
            ready.wait()
            return dict(quality_ok=ok or task == "a")

        result = self.history.run(PAIR, run)
        self.assertIs(result["quality_ok"], ok)
        self.assertAlmostEqual(result["makespan_seconds"], seconds, places=12)
        self.assertEqual(result["history"]["batches"], 1)

    def assert_forecast(self, plan, status, seconds=None, samples=0, low=None, high=None):
        forecast = plan["history"]["forecast"]
        self.assertEqual(forecast, dict(status=status, seconds=seconds, min_samples=samples,
                                        low_seconds=low, high_seconds=high))
        if status == "missing":
            self.assertIsNone(plan["selected"])
        else:
            self.assertEqual(plan["plans"][plan["selected"]]["makespan_seconds"], seconds)

    def test_opt_in_and_legacy_load_check_keep_separate_evidence(self):
        with self.assertRaises(ValueError):
            replace(self.history, cpu_resources=())
        for bad in (None, 1, "true"):
            with self.assertRaises(ValueError):
                replace(self.history, separate_cpu_load=bad)
        legacy = ExperimentHistory(self.history.directory, "model", "host", cpu_resources=CPU)
        self.assertIs(legacy.separate_cpu_load, False)
        legacy.run({"a": GPU}, lambda *_: self.tick(7.))
        options = jobs(a=GPU)
        old = legacy.plan(options)
        self.assertNotIn("forecast", old["history"])
        self.assert_forecast(self.history.plan(options), "missing")
        self.solo("a", GPU, 15.)
        with self.assertRaises(ValueError):
            self.history.execute(old, self.fail)
        self.state = "busy"
        self.assertEqual(legacy.plan(options)["plans"]["single"]["makespan_seconds"], 7.)
        self.assertTrue(legacy.execute(old, lambda *_: self.tick(7.))["quality_ok"])
        self.assert_forecast(self.history.plan(options), "missing")

    def test_cpu_and_gpu_profiles_are_isolated_in_both_directions(self):
        options = {"a": [RunEstimate(GPU), RunEstimate(CPU)]}
        for state, gpu, cpu in (("clear", 10., 8.), ("busy", 20., 40.)):
            self.state = state
            self.assert_forecast(self.history.plan(options), "missing")
            self.solo("a", GPU, gpu)
            self.solo("a", CPU, cpu)
        for state, best, cost in (("clear", CPU, 8.), ("busy", GPU, 20.)):
            self.state = state
            plan = self.history.plan(options)
            self.assert_forecast(plan, "limited", cost, 1)
            run = Mock(side_effect=lambda *_: self.tick(cost))
            report = self.history.execute(json.loads(json.dumps(plan)), run)
            run.assert_called_once_with("a", best, 1)
            self.assertEqual(report["history"]["status"], "recorded")
            self.assertEqual(report["makespan_seconds"], cost)
            self.assert_forecast(self.history.plan(options), "measured", cost, 2, cost, cost)

    def test_uncertain_and_unavailable_skip_database_but_accept_explicit_work(self):
        self.solo("a", GPU, 7.)
        for state in ("uncertain", "unavailable"):
            self.state = state
            callback = Mock(side_effect=lambda *_: self.tick(3.))
            with patch("sqlite3.connect", side_effect=AssertionError("Unexpected storage access")) as connect:
                self.assert_forecast(self.history.plan(jobs(a=GPU)), "missing")
                explicit = self.history.plan({"a": [RunEstimate(CPU, 3., True)]})
                self.assert_forecast(explicit, "provided", 3.)
                results = [self.history.execute(explicit, callback), self.history.run({"b": GPU}, callback)]
                for result in results:
                    self.assertTrue(result["quality_ok"])
                    self.assertEqual(result["history"]["status"], "cpu_load_" + state)
                    self.assertEqual(result["history"]["batches"], 0)
                self.assertEqual(callback.call_count, 2)
                connect.assert_not_called()

    def test_changed_category_rejects_even_gpu_only_plans_before_dispatch(self):
        callback = Mock()
        for original in ("clear", "busy", "uncertain", "unavailable"):
            self.state = original
            plan = self.history.plan({"a": [RunEstimate(GPU, 1., True)]})
            for changed in ("clear", "busy", "uncertain", "unavailable"):
                if changed == original:
                    continue
                self.state = changed
                with (self.subTest(original=original, changed=changed),
                      self.assertRaisesRegex(ValueError, "Plan again")):
                    self.history.execute(plan, callback)
        callback.assert_not_called()

    def test_load_change_inside_callback_discards_the_entire_execution(self):
        for start, end in (("clear", "busy"), ("busy", "clear"), ("busy", "uncertain"),
                           ("unavailable", "clear")):
            self.state = start

            def change_load(*_):
                self.state = end
                return self.tick(2.)

            callback = Mock(side_effect=change_load)
            result = self.history.run({"a": GPU, "b": GPU}, callback)
            self.assertTrue(result["quality_ok"])
            self.assertEqual(callback.call_count, 2)
            self.assertEqual(result["history"]["status"], "cpu_load_changed")
            self.assertEqual(result["history"]["batches"], 0)
        self.assertFalse(self.history.directory.exists())

    def test_forecast_counts_complete_waves_and_excludes_load_sampling_time(self):
        self.state = "busy"
        self.solo("a", GPU, 10.)
        self.solo("b", CPU, 20.)
        self.pair(12.)
        first = self.history.plan(jobs(**PAIR))
        self.assertEqual(overlap(first)["rejection"], "insufficient_samples")
        self.assert_forecast(first, "limited", 30., 1)
        self.pair(13.)
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "measured", 12.5, 2, 12., 13.)
        options = jobs(**PAIR, c=GPU)
        self.solo("c", GPU, 30.)
        self.assert_forecast(self.history.plan(options), "limited", 42.5, 1)
        self.solo("c", GPU, 32.)
        self.assert_forecast(self.history.plan(options), "measured", 43.5, 2, 42., 45.)

    def test_failure_and_drift_require_new_stable_concurrent_samples(self):
        self.solo("a", GPU, 10.)
        self.solo("b", CPU, 20.)
        options = jobs(**PAIR)
        self.pair(12.)
        self.pair(12.)
        self.pair(13., ok=False)
        rejected = self.history.plan(options)
        self.assertEqual(overlap(rejected)["rejection"], "failed_or_no_overlap")
        self.assert_forecast(rejected, "limited", 30., 1)
        self.pair(12.)
        self.assertEqual(overlap(self.history.plan(options))["rejection"], "insufficient_samples")
        self.pair(12.)
        self.assert_forecast(self.history.plan(options), "measured", 12., 2, 12., 12.)
        self.pair(16.)
        self.assert_forecast(self.history.plan(options), "limited", 30., 1)
        self.pair(17.)
        self.assert_forecast(self.history.plan(options), "measured", 16.5, 2, 16., 17.)
        self.solo("b", CPU, 20., ok=False)
        self.assert_forecast(self.history.plan(options), "missing")

    def test_expired_old_solo_must_not_revive_pre_drift_concurrency(self):
        self.solo("b", CPU, 10.)
        self.now += 1.
        self.solo("a", GPU, 10.)
        for _ in range(2):
            self.now += 1.
            self.pair(12.)
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "measured", 12., 2, 12., 12.)
        self.now += 52.
        self.solo("b", CPU, 20.)
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "limited", 30., 1)
        self.now += 6.  # Only the old CPU observation has expired.
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "limited", 30., 1)
        self.pair(14.)
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "limited", 30., 1)
        self.pair(14.)
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "measured", 14., 2, 14., 14.)

    def test_drift_removal_is_atomic_and_preserves_unrelated_assignments(self):
        import sqlite3
        from contextlib import closing
        from forest_p import _experiment_store as store

        self.solo("b", CPU, 10.)
        self.solo("a", GPU, 10.)
        self.pair(12.)
        self.pair(12.)
        self.solo("c", CPU, 10.)
        self.solo("c", CPU, 20.)
        self.state = "busy"
        self.solo("b", CPU, 10.)
        self.solo("b", CPU, 20.)
        self.state = "clear"
        with closing(sqlite3.connect(self.history.directory / store._FILE)) as db, db:
            db.execute("""CREATE TRIGGER reject BEFORE INSERT ON observations
                          BEGIN SELECT RAISE(ABORT, 'injected'); END""")
        report = self.solo("b", CPU, 20.)
        self.assertEqual(report["history"]["status"], "unavailable")
        self.assert_forecast(self.history.plan(jobs(**PAIR)), "measured", 12., 2, 12., 12.)

    def test_retry_cost_is_one_sample_and_exhausted_retries_invalidate_it(self):
        self.state = "busy"
        calls = []

        def recover(task, resources, attempt):
            calls.append((task, resources, attempt))
            if attempt == 1:
                self.tick(2.)
                raise TimeoutError()
            return self.tick(8.)

        result = self.history.run({"a": CPU}, recover, max_retries=1)
        self.assertEqual(calls, [("a", CPU, 1), ("a", CPU, 2)])
        self.assertTrue(result["quality_ok"])
        self.assertEqual(result["makespan_seconds"], 10.)
        plan = self.history.plan(jobs(a=CPU))
        self.assert_forecast(plan, "limited", 10., 1)
        self.assertEqual(plan["history"]["observations"][0]["retries"], 1)
        failure = Mock(side_effect=lambda *_: self.tick(4., ok=False))
        rejected = self.history.execute(plan, failure, max_retries=1)
        self.assertEqual(failure.call_count, 2)
        self.assertEqual(rejected["failed_tasks"], ["a"])
        self.assertEqual(rejected["makespan_seconds"], 8.)
        self.assert_forecast(self.history.plan(jobs(a=CPU)), "missing")

    def test_conservative_gain_threshold_and_explicit_strategy(self):
        options = {"a": [RunEstimate(GPU)], "b": [RunEstimate(GPU), RunEstimate(CPU)]}
        for _ in range(2):
            self.solo("a", GPU, 10.)
            self.solo("b", GPU, 10.)
            self.solo("b", CPU, 10.)
        self.pair(17.)
        self.pair(19.)
        auto = self.history.plan(options, min_gain=.05)
        self.assertEqual((auto["selected"], auto["reason"]), ("single", "uncertain_gain"))
        self.assert_forecast(auto, "measured", 20., 2, 20., 20.)
        for settings in (dict(strategy="independent"), dict(min_gain=.049)):
            plan = self.history.plan(options, **settings)
            self.assertEqual(plan["selected"], "independent")
            self.assert_forecast(plan, "measured", 18., 2, 17., 19.)

    def test_explicit_costs_and_exclusions_take_precedence(self):
        self.solo("a", GPU, 10.)
        self.solo("b", GPU, 20.)
        options = {"a": [RunEstimate(GPU, 3., True)], "b": [RunEstimate(GPU)]}
        self.assert_forecast(self.history.plan(options), "provided", 23.)
        options["b"] = [RunEstimate(GPU, 8., True)]
        self.assert_forecast(self.history.plan(options), "provided", 11.)
        for excluded in (RunEstimate(GPU, quality_ok=False), RunEstimate(GPU, available=False),
                         RunEstimate(GPU, failure="error"), RunEstimate(GPU, 8.)):
            options["b"] = [excluded]
            self.assert_forecast(self.history.plan(options), "missing")

    def test_explicit_solo_estimate_cannot_suppress_measured_overlap_uncertainty(self):
        for _ in range(2):
            self.solo("a", GPU, 10.)
            self.solo("b", GPU, 10.)
        self.solo("b", CPU, 11.)
        self.pair(17.)
        self.pair(19.)
        options = {"a": [RunEstimate(GPU)], "b": [RunEstimate(GPU), RunEstimate(CPU, 11., True)]}
        auto = self.history.plan(options)
        self.assertEqual((auto["selected"], auto["reason"]), ("single", "uncertain_gain"))
        self.assert_forecast(self.history.plan(options, strategy="independent"), "measured", 18., 2, 17., 19.)

    def test_fractional_upper_bound_at_minimum_gain_is_conservative(self):
        for _ in range(2):
            self.solo("a", GPU, .1)
            self.solo("b", GPU, .2)
        self.solo("b", CPU, .22)
        self.pair(.26)
        self.pair(.285)
        options = {"a": [RunEstimate(GPU)], "b": [RunEstimate(GPU), RunEstimate(CPU)]}
        self.assertEqual(self.history.plan(options)["reason"], "uncertain_gain")

    def test_expired_or_modified_forecasts_cannot_trigger_a_callback(self):
        self.solo("a", GPU, 10.)
        plan = self.history.plan(jobs(a=GPU))
        callback = Mock()
        modified = deepcopy(plan)
        modified["history"]["forecast"]["seconds"] = 1.
        with self.assertRaisesRegex(ValueError, "modified"):
            self.history.execute(modified, callback)
        self.state = "busy"
        self.now += 60.
        self.solo("a", GPU, 20.)
        self.state = "clear"
        self.assert_forecast(self.history.plan(jobs(a=GPU)), "limited", 10., 1)
        self.now += .01
        with self.assertRaisesRegex(ValueError, "expired"):
            self.history.execute(plan, callback)
        callback.assert_not_called()
        self.assert_forecast(self.history.plan(jobs(a=GPU)), "missing")
        self.state = "busy"
        self.assert_forecast(self.history.plan(jobs(a=GPU)), "limited", 20., 1)
