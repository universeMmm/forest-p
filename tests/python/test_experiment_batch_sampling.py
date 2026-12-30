"""Exercise batch boundaries and profile writes with a fake clock and real SQLite."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_execution
from forest_p.experiments import ExperimentHistory, RunEstimate


CPU, GPU = ("cpu",), ("gpu",)
SERIAL = dict(a=GPU, b=GPU, c=GPU)
PAIR = dict(a=GPU, b=CPU)


def jobs(assignments):
    return {name: [RunEstimate(resources)] for name, resources in assignments.items()}


def reading(status):
    values = {"clear": [.2] * 3, "busy": [.8] * 3, "uncertain": [.4] * 3, "unavailable": []}
    return dict(status=status, logical_cpus=8 if values[status] else 0,
                busy_fractions=values[status], seconds=.125)


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class BatchSamplingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = ExperimentHistory(Path(folder.name) / "history", "model", "host",
                                         cpu_resources=CPU, separate_cpu_load=True, sample_between_batches=True)
        self.elapsed = 0.
        self.observe = Mock(side_effect=self.sample)
        self.states = []
        for hook in (patch.object(_cpu_load, "observe", self.observe),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed)):
            hook.start()
            self.addCleanup(hook.stop)

    def sample(self):
        # The observation's own duration excludes some work inside the dispatch timer.
        self.elapsed += .25
        return reading(self.states.pop(0) if self.states else "clear")

    def tick(self, seconds, ok=True):
        self.elapsed += seconds
        return dict(quality_ok=ok)

    def serial(self, task, resources, attempt):
        return self.tick(dict(a=2., b=3., c=5.)[task])

    def observations(self, status, assignments=SERIAL):
        self.states = [status]
        plan = self.history.plan(jobs(assignments))
        return {tuple(row["assignments"]): row for row in plan["history"]["observations"]}

    def check_profiles(self, report, status, profiles):
        history = report["history"]
        self.assertEqual(history["status"], status)
        self.assertEqual(history["batches"], sum(p is not None for p in profiles))
        self.assertEqual([row["profile"] for row in history["outcomes"]], profiles)
        return history["outcomes"]

    def test_strict_opt_in_isolated_from_endpoint_only_history(self):
        for bad in (None, 1, "yes"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.history, sample_between_batches=bad)
        for options in (dict(separate_cpu_load=False), dict(cpu_resources=())):
            with self.assertRaises(ValueError):
                replace(self.history, **options)
        old = ExperimentHistory(self.history.directory, "model", "host", cpu_resources=CPU, separate_cpu_load=True)
        report = old.run(SERIAL, self.serial)
        self.assertEqual(self.observe.call_count, 2)
        self.assertEqual(report["makespan_seconds"], 10.)
        self.assertNotIn("between", report["history"]["cpu_load"])
        self.assertNotIn("sampling_seconds", report["history"])
        self.assertNotIn("outcomes", report["history"])
        previous = old.plan(jobs(SERIAL))
        self.assertIsNone(self.history.plan(jobs(SERIAL))["selected"])
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "environment"):
            self.history.execute(previous, callback)
        callback.assert_not_called()

    def test_manual_transition_saves_both_stable_sides_and_excludes_sampling(self):
        self.states = ["clear", "clear", "busy", "busy"]
        report = self.history.run(SERIAL, self.serial)
        self.assertEqual(self.observe.call_count, 4)
        self.assertEqual(report["makespan_seconds"], 10.5)
        self.assertEqual(report["history"]["sampling_seconds"], .5)
        self.assertEqual(report["history"]["cpu_load"], dict(
            before=reading("clear"), after=reading("busy"), between=[
                dict(start_seconds=2., end_seconds=2.25, reading=reading("clear")),
                dict(start_seconds=5.25, end_seconds=5.5, reading=reading("busy"))]))
        a, b, c = self.check_profiles(report, "partial", ["clear", None, "busy"])
        self.assertTrue(a["accepted"] and c["accepted"])
        self.assertFalse(b["accepted"])
        self.assertEqual(b["reason"], "cpu_load_changed")
        self.assertIsNone(b["timing_changed"])
        for status, expected in (("clear", {("a",): 2.}), ("busy", {("c",): 5.})):
            observed = self.observations(status)
            self.assertEqual({k: v["seconds"] for k, v in observed.items()}, expected)

    def test_execute_keeps_only_the_stable_tail_and_checks_drift_in_its_own_profile(self):
        self.states = ["busy", "busy"]
        self.history.run(dict(b=GPU), lambda *_: self.tick(8.))
        tasks = dict(a=GPU, b=GPU)
        self.history.run(tasks, self.serial)
        plan = self.history.plan(jobs(tasks))
        self.states = ["clear", "busy", "busy"]
        report = self.history.execute(plan, self.serial)
        self.assertEqual(report["makespan_seconds"], 5.25)
        first, second = self.check_profiles(report, "partial", [None, "busy"])
        self.assertIsNone(first["timing_changed"])
        self.assertTrue(second["accepted"] and second["timing_changed"])
        self.assertEqual(second["assignments"], {"b": ["gpu"]})
        busy = self.observations("busy")
        self.assertEqual(set(busy), {("b",)})
        self.assertEqual(busy[("b",)]["seconds"], 3.)
        self.assertEqual(busy[("b",)]["samples"], 1)
        self.assertEqual(self.history.plan(jobs(tasks))["history"]["snapshot"], plan["history"]["snapshot"])

    def test_execute_samples_only_between_batches_and_records_failed_quality(self):
        self.history.run(SERIAL, self.serial)
        plan = self.history.plan(jobs(SERIAL))
        self.observe.reset_mock()

        def retry(task, resources, attempt):
            if task == "a" and attempt == 1:
                self.tick(1.)
                raise TimeoutError()
            return self.tick(2., ok=task != "b")

        report = self.history.execute(plan, retry, max_retries=1)
        self.assertEqual(self.observe.call_count, 4)
        self.assertEqual(report["retries"], 2)
        self.assertEqual(report["failed_tasks"], ["b"])
        self.assertEqual(report["makespan_seconds"], 9.5)
        self.assertEqual([s["start_seconds"] for s in report["history"]["cpu_load"]["between"]], [3., 7.25])
        a, b, c = self.check_profiles(report, "recorded", ["clear"] * 3)
        self.assertTrue(a["accepted"] and a["timing_changed"] and c["accepted"])
        self.assertFalse(b["accepted"])
        self.assertEqual(b["failures"], {"b": "quality_failed"})
        observed = self.observations("clear")
        self.assertEqual(observed[("a",)]["seconds"], 3.)
        self.assertEqual(observed[("a",)]["retries"], 1)
        self.assertEqual(observed[("b",)]["rejection"], "failed_or_no_overlap")
        self.assertEqual(observed[("c",)]["seconds"], 2.)

    def test_changed_load_before_execution_stops_all_callbacks(self):
        self.history.run(SERIAL, self.serial)
        plan = self.history.plan(jobs(SERIAL))
        self.states = ["busy"]
        self.observe.reset_mock()
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "Plan again"):
            self.history.execute(plan, callback)
        self.observe.assert_called_once_with()
        callback.assert_not_called()
        self.assertEqual(self.observations("busy"), {})

    def test_transient_or_unknown_load_cannot_create_history(self):
        for states, reason in ((["clear", "busy", "clear"], "cpu_load_changed"),
                               (["uncertain"] * 3, "cpu_load_uncertain"),
                               (["unavailable"] * 3, "cpu_load_unavailable")):
            with self.subTest(states=tuple(states)):
                self.states = states
                report = self.history.run(dict(a=CPU, b=CPU), self.serial)
                self.assertTrue(report["quality_ok"])
                outcomes = self.check_profiles(report, reason, [None, None])
                self.assertTrue(all(not r["accepted"] and r["reason"] == reason for r in outcomes))
        self.assertEqual(self.observations("clear"), {})
        self.assertEqual(self.observations("busy"), {})

    def test_unwritable_store_does_not_claim_either_profile_was_committed(self):
        self.history.directory.write_text("reserved")
        self.states = ["clear", "clear", "busy", "busy"]
        report = self.history.run(SERIAL, self.serial)
        self.assertTrue(report["quality_ok"])
        outcomes = self.check_profiles(report, "unavailable", [None] * 3)
        self.assertTrue(all(not r["accepted"] and r["timing_changed"] is None for r in outcomes))
        self.assertEqual(self.history.directory.read_text(), "reserved")

    def test_a_concurrent_wave_is_sampled_once_before_the_following_solo(self):
        barrier = Barrier(2, action=lambda: self.tick(4.), timeout=3)

        def wave(task, resources, attempt):
            if task == "c":
                return self.tick(5.)
            barrier.wait()
            return dict(quality_ok=True)

        assignments = dict(PAIR, c=GPU)
        for name, group in assignments.items():
            self.history.run({name: group}, lambda *_: self.tick(5.))
        for _ in range(2):
            self.observe.reset_mock()
            report = self.history.run(PAIR, wave)
            self.assertTrue(report["quality_ok"])
            self.assertEqual(self.observe.call_count, 2)
            self.assertEqual(report["history"]["sampling_seconds"], 0.)
            self.assertEqual(report["history"]["cpu_load"]["between"], [])
        plan = self.history.plan(jobs(assignments), inspect_batches=[PAIR])
        self.assertEqual(plan["history"]["forecast"]["seconds"], 9.)
        self.observe.reset_mock()
        report = self.history.execute(plan, wave)
        self.assertTrue(report["quality_ok"])
        self.assertEqual(self.observe.call_count, 3)
        self.assertEqual(report["makespan_seconds"], 9.25)
        self.assertEqual(report["history"]["cpu_load"]["between"],
                         [dict(start_seconds=4., end_seconds=4.25, reading=reading("clear"))])
        self.check_profiles(report, "recorded", ["clear", "clear"])
        observed = self.observations("clear", assignments)
        self.assertEqual(observed["a", "b"]["samples"], 3)
        self.assertEqual(observed[("c",)]["seconds"], 5.)
