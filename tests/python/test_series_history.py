"""End-to-end schedule and history checks using a deterministic in-process worker."""

from contextlib import contextmanager
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_execution, _series_execution
from forest_p.experiments import ExperimentHistory, RunEstimate, SeriesSpec, execute_plan


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class SeriesHistoryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = ExperimentHistory(Path(folder.name) / "local", "workload", "host", max_age_seconds=60.)
        self.spec = SeriesSpec(tasks=("b", "a"), resource="mps", base="private-base-r8")
        self.jobs = {name: [RunEstimate(("mps",))] for name in ("a", "b")}
        self.elapsed = 0.
        self.now = 1000.
        self.steps = []
        self.opened = []
        for hook in (patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
                     patch.object(_series_execution, "perf_counter", lambda: self.elapsed),
                     patch("time.time", lambda: self.now)):
            hook.start()
            self.addCleanup(hook.stop)

    def worker(self, seconds=100., *, fail=None, cleanup_error=False):
        @contextmanager
        def open_series(spec):
            self.opened.append(spec)
            self.elapsed += 8.

            def run(task, resources, attempt):
                self.steps.append((task, resources, attempt))
                self.elapsed += (seconds - 12.) / len(spec.tasks)
                return dict(quality_ok=task != fail, result="private-adapter")

            try:
                yield run
            finally:
                self.elapsed += 4.
                if cleanup_error:
                    raise RuntimeError("private-close-error")

        return open_series

    def record(self, seconds=100., **flags):
        report = self.history.run_series(self.spec, self.worker(seconds, **flags))
        self.assertEqual(report["history"]["status"], "recorded")
        return report

    def plan(self, **flags):
        return self.history.plan(self.jobs, series=self.spec, **flags)

    def ready(self):
        self.record()
        self.record()
        plan = self.plan()
        self.assertEqual(plan["selected"], "series")
        return plan

    def test_complete_series_is_one_cost_including_start_and_cleanup(self):
        self.assertIsNone(self.plan()["selected"])
        self.assertFalse(self.history.directory.exists())
        first = self.record()
        self.assertEqual(first["makespan_seconds"], 100.)
        self.assertEqual(first["series"]["startup_seconds"], 8.)
        self.assertEqual(first["series"]["cleanup_seconds"], 4.)
        self.assertIsNone(self.plan()["selected"])
        self.record(110.)
        plan = self.plan()
        series = plan["history"]["series"]
        self.assertEqual((series["samples"], series["seconds"], series["rejection"]), (2, 105., None))
        self.assertEqual(plan["selected"], "series")
        self.assertEqual(plan["plans"]["series"]["makespan_seconds"], 105.)
        self.assertIsNone(self.history.plan(self.jobs)["selected"])
        for name, estimates in self.jobs.items():
            self.assertIsNone(self.history.plan({name: estimates})["selected"])

        self.steps.clear()
        self.opened.clear()
        ordinary = Mock()
        report = self.history.execute(json.loads(json.dumps(plan)), ordinary, open_series=self.worker(102.))
        ordinary.assert_not_called()
        self.assertEqual(self.opened, [self.spec])
        self.assertEqual(self.steps, [("b", ("mps",), 1), ("a", ("mps",), 1)])
        self.assertTrue(report["quality_ok"])
        self.assertEqual(self.plan()["history"]["series"]["samples"], 3)
        self.assertIsNone(self.history.plan(self.jobs)["selected"])

    def test_standalone_measurements_cannot_substitute_for_series(self):
        def ordinary(*_):
            self.elapsed += 30.
            return dict(quality_ok=True)

        for _ in range(2):
            self.history.run(dict(a=("mps",), b=("mps",)), ordinary)
        self.assertIsNone(self.plan(strategy="series")["selected"])
        self.assertEqual(self.plan()["history"]["series"]["samples"], 0)
        self.record()
        self.record()
        self.assertEqual(self.plan(strategy="series")["selected"], "series")
        plan = self.plan()
        self.assertEqual(plan["selected"], "single")
        self.assertEqual(plan["plans"]["single"]["makespan_seconds"], 60.)
        unopened = Mock()
        report = self.history.execute(plan, ordinary, open_series=unopened)
        self.assertTrue(report["quality_ok"])
        unopened.assert_not_called()
        self.assertEqual(self.plan()["history"]["series"]["samples"], 2)

    def test_identity_binds_order_base_resource_and_workload(self):
        plan = self.ready()
        for spec in (replace(self.spec, tasks=("a", "b")), replace(self.spec, base="updated-weights"),
                     replace(self.spec, resource="cpu")):
            jobs = {name: [RunEstimate((spec.resource,))] for name in spec.tasks}
            with self.subTest(spec=spec):
                self.assertIsNone(self.history.plan(jobs, series=spec)["selected"])
        for changes in (dict(workload="different-data"), dict(environment="different-machine")):
            other = replace(self.history, **changes)
            self.assertIsNone(other.plan(self.jobs, series=self.spec)["selected"])
            unopened = Mock()
            with self.assertRaises(ValueError):
                other.execute(plan, self.fail, open_series=unopened)
            unopened.assert_not_called()

    def test_series_requires_distinct_names_and_a_common_declared_device(self):
        for changes in (dict(resource=" "), dict(base=""), dict(tasks=("a",)), dict(tasks=("a", "a")),
                        dict(tasks=("a", "")), dict(tasks="ab")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.spec, **changes)
        for options in ({"a": self.jobs["a"]}, dict(self.jobs, c=[RunEstimate(("mps",))]),
                        dict(self.jobs, a=[RunEstimate(("cpu",)), RunEstimate(("mps", "cpu"))])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.history.plan(options, series=self.spec)

    def test_disabled_failed_or_overridden_assignment_never_runs_as_series(self):
        self.ready()
        self.assertEqual(self.plan(overrides={"b": ("mps",)})["selected"], "series")
        for flag in (dict(available=False), dict(failure="bad weights"), dict(quality_ok=False)):
            jobs = dict(self.jobs, a=[RunEstimate(("mps",), **flag)])
            with self.subTest(flag=flag):
                self.assertIsNone(self.history.plan(jobs, series=self.spec)["selected"])
        options = {name: [RunEstimate(("mps",)), RunEstimate(("cpu",), 80., True)] for name in self.jobs}
        plan = self.history.plan(options, series=self.spec, overrides={"a": ("cpu",)})
        self.assertEqual(plan["selected"], "single")
        self.assertTrue(all(row["resources"] == ["cpu"] for row in plan["plans"]["single"]["schedule"]))

    def test_uncertain_series_gain_keeps_single_but_respects_explicit_choice(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)

        def ordinary(*_):
            self.elapsed += 55.
            return dict(quality_ok=True)

        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            for _ in range(2):
                self.history.run(dict(a=("mps",), b=("mps",)), ordinary)
            self.record(95.)
            self.record(107.)
            # Median 101 beats 110 by more than 5%, but 107 exceeds 110 * 0.95.
            plan = self.plan()
            self.assertEqual((plan["selected"], plan["reason"]), ("single", "uncertain_gain"))
            explicit = self.plan(strategy="series")
            self.assertEqual(explicit["selected"], "series")
            self.assertEqual(explicit["history"]["forecast"]["seconds"], 101.)
            self.assertEqual(self.plan(min_gain=0.)["selected"], "series")

    def test_drift_beyond_fifteen_percent_requires_another_complete_run(self):
        self.record(100.)
        self.record(115.)
        self.assertEqual(self.plan()["selected"], "series")
        self.record(125.)  # More than 15% above the median of 100 and 115.
        self.assertIsNone(self.plan()["selected"])
        self.record(125.)
        self.assertEqual(self.plan()["history"]["series"]["seconds"], 125.)
        self.assertEqual(self.plan()["selected"], "series")

    def test_drift_in_series_stays_invalid_when_oldest_sample_expires(self):
        for separate in (False, True):
            with self.subTest(separate=separate), patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
                self.history = replace(self.history, cpu_resources=("cpu",) if separate else (),
                                       separate_cpu_load=separate)
                other = replace(self.spec, base="other")
                for index, seconds in enumerate((100., 115., 125.)):
                    self.now = 1000. + index
                    self.record(seconds)
                    self.history.run_series(other, self.worker())
                self.assertIsNone(self.plan()["selected"])
                self.now = 1060.5
                plan = self.plan()
                self.assertIsNone(plan["selected"])
                self.assertEqual(plan["history"]["series"]["samples"], 1)
                self.assertEqual(self.history.plan(self.jobs, series=other)["selected"], "series")
                self.record(125.)
                self.assertEqual(self.plan()["selected"], "series")

    def test_retired_series_cannot_revive_when_earliest_solo_measurement_expires(self):
        def solo(seconds):
            def run(*_):
                self.elapsed += seconds
                return dict(quality_ok=True)

            self.history.run({"a": ("mps",)}, run)

        for separate in (False, True):
            with self.subTest(separate=separate), patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
                self.history = replace(self.history, cpu_resources=("cpu",) if separate else (),
                                       separate_cpu_load=separate)
                self.now = 1000.
                solo(10.)
                self.now += 1.
                self.record()
                self.now += 1.
                self.record()
                self.assertEqual(self.plan()["selected"], "series")
                self.now += 1.
                solo(15.)
                self.assertIsNone(self.plan()["selected"])
                # The 10 s solo has now expired. Both obsolete series would
                # still be in the 60 s window if they had not been retired.
                self.now = 1060.5
                self.assertIsNone(self.plan()["selected"])
                self.record()
                self.assertIsNone(self.plan()["selected"])
                self.record()
                self.assertEqual(self.plan()["selected"], "series")

    def test_failure_after_first_result_never_republishes_the_completed_task(self):
        self.spec = replace(self.spec, tasks=("b", "a", "c"))
        self.jobs["c"] = [RunEstimate(("mps",))]
        plan = self.ready()
        self.steps.clear()
        ordinary = Mock()
        report = self.history.execute(plan, ordinary, open_series=self.worker(fail="a"))
        self.assertFalse(report["quality_ok"])
        self.assertEqual(self.steps, [("b", ("mps",), 1), ("a", ("mps",), 1)])
        self.assertTrue(report["tasks"][0]["quality_ok"])
        self.assertEqual(report["tasks"][2]["attempts"], [])
        self.assertIsNone(self.plan()["selected"])
        unopened = Mock()
        with self.assertRaises(ValueError):
            self.history.execute(plan, ordinary, open_series=unopened)
        unopened.assert_not_called()
        ordinary.assert_not_called()
        self.assertIsNone(self.history.plan({"b": self.jobs["b"]})["selected"])
        self.record()
        self.assertIsNone(self.plan()["selected"])
        self.record()
        self.assertEqual(self.plan()["selected"], "series")

    def test_cleanup_failure_invalidates_all_prior_series_timings(self):
        self.ready()
        report = self.record(cleanup_error=True)
        self.assertFalse(report["quality_ok"])
        self.assertTrue(all(row["quality_ok"] for row in report["tasks"]))
        self.assertIsNone(self.plan()["selected"])
        for file in self.history.directory.iterdir():
            self.assertNotIn(b"private-", file.read_bytes())

    def test_changed_expired_and_tampered_plans_rejected_before_start(self):
        plan = self.ready()
        ordinary, unopened = Mock(), Mock()
        with self.assertRaises(ValueError):
            execute_plan(plan, ordinary)
        modified = json.loads(json.dumps(plan))
        modified["history"]["series"]["seconds"] = 1.
        with self.assertRaises(ValueError):
            self.history.execute(modified, ordinary, open_series=unopened)
        self.record(104.)
        with self.assertRaises(ValueError):
            self.history.execute(plan, ordinary, open_series=unopened)
        current = self.plan()
        self.now += 61.
        self.assertIsNone(self.plan()["selected"])
        with self.assertRaises(ValueError):
            self.history.execute(current, ordinary, open_series=unopened)
        ordinary.assert_not_called()
        unopened.assert_not_called()

    def test_no_implicit_worker_retry_or_fallback_when_a_series_is_selected(self):
        self.ready()
        plan = self.plan(fallbacks={"fresh": dict(a=("mps",), b=("mps",))})
        self.assertEqual(plan["selected"], "series")
        self.assertIsNone(plan["history"]["fallback"]["suggested"])
        ordinary, unopened = Mock(), Mock()
        with self.assertRaises(ValueError):
            self.history.execute_fallback(plan, ordinary)
        with self.assertRaises(ValueError):
            self.history.execute(plan, ordinary)
        for flags in (dict(max_retries=1), dict(max_workers=0)):
            with self.assertRaises(ValueError):
                self.history.execute(plan, ordinary, open_series=unopened, **flags)
        ordinary.assert_not_called()
        unopened.assert_not_called()

    def test_separate_cpu_load_profiles_are_checked_again_before_launch(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        unopened = Mock()
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}) as observe:
            plan = self.ready()
            observe.return_value = {"status": "busy"}
            with self.assertRaises(ValueError):
                self.history.execute(plan, self.fail, open_series=unopened)
            unopened.assert_not_called()
            self.assertIsNone(self.plan()["selected"])
            self.record(150.)
            self.record(150.)
            self.assertEqual(self.plan()["history"]["series"]["seconds"], 150.)
            observe.return_value = {"status": "clear"}
            self.assertEqual(self.plan()["history"]["series"]["seconds"], 100.)

    def test_load_change_during_series_discards_timing_without_repeating_tasks(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", side_effect=[{"status": "clear"}, {"status": "busy"}]):
            report = self.history.run_series(self.spec, self.worker())
        self.assertEqual(report["history"]["status"], "cpu_load_changed")
        self.assertTrue(report["quality_ok"])
        self.assertEqual(self.steps, [("b", ("mps",), 1), ("a", ("mps",), 1)])
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            self.assertIsNone(self.plan()["selected"])
