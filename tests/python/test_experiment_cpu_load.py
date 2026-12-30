"""Check optional CPU load gates with simulated observations and callback clocks."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _experiment_execution as execution
from forest_p import _experiment_history as history
from forest_p.experiments import ExperimentHistory, RunEstimate


def sample(status):
    fractions = {"clear": [.1] * 3, "busy": [.8] * 3, "uncertain": [.45] * 3, "unavailable": []}[status]
    return dict(status=status, logical_cpus=8 if fractions else 0, busy_fractions=fractions, seconds=.12)


def choices():
    return dict(a=[RunEstimate(("gpu",))],
                b=[RunEstimate(("gpu",)), RunEstimate(("cpu",)), RunEstimate(("cpu", "gpu"))])


def duration(plan):
    return plan["plans"][plan["selected"]]["makespan_seconds"]


class ExperimentCpuLoadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "history"
        self.history = ExperimentHistory(self.directory, "model", "host", cpu_resources=("cpu",))
        self.elapsed = 0.
        self.rows = {}

        def append(directory, key, entries, *, obsolete=None, max_age_seconds=None):
            previous = self.rows.setdefault(key, [])
            if obsolete is not None:
                self.assertEqual(max_age_seconds, self.history.max_age_seconds)
                for index in sorted(obsolete(previous), reverse=True):
                    del previous[index]
            previous[:0] = reversed(entries)
            return True

        def recent(directory, key, max_age, *, capture=None):
            return ("hit", self.rows[key]) if key in self.rows else ("miss", [])

        self.observe = Mock(return_value=sample("clear"))
        for target, name, value in ((history._cpu_load, "observe", self.observe),
                                    (execution, "perf_counter", lambda: self.elapsed),
                                    (history.store, "append", append), (history.store, "recent", recent)):
            changed = patch.object(target, name, value)
            changed.start()
            self.addCleanup(changed.stop)

    def tick(self, seconds=1.):
        self.elapsed += seconds
        return dict(quality_ok=True)

    def populate(self):
        for task, group, seconds in (("a", ("gpu",), 8.), ("b", ("gpu",), 10.), ("b", ("cpu",), 6.),
                                     ("b", ("cpu", "gpu"), 2.)):
            self.history.run({task: group}, lambda *_: self.tick(seconds))
        barrier = Barrier(2, action=lambda: self.tick(4.), timeout=3)

        def run(*_):
            barrier.wait()
            return dict(quality_ok=True)

        self.history.run({"a": ("gpu",), "b": ("cpu",)}, run)

    def test_context_isolated_by_opt_in_and_sorted_resource_names(self):
        for bad in ("cpu", ["cpu"], (None,), ("  ",), ("cpu", "cpu")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.history, cpu_resources=bad)
        plain = replace(self.history, cpu_resources=())
        baseline = plain.run({"a": ("gpu",)}, lambda *_: self.tick())
        self.assertEqual(baseline["history"], {"status": "recorded", "batches": 1})
        plan = plain.plan({"a": choices()["a"]})
        self.assertNotIn("cpu_load", plan["history"])
        plain.execute(plan, lambda *_: self.tick())
        self.observe.assert_not_called()
        self.assertEqual(self.history.plan(choices())["history"]["status"], "miss")
        with self.assertRaisesRegex(ValueError, "environment"):
            self.history.execute(plan, Mock())
        alias = replace(self.history, cpu_resources=("host", "cpu"))
        self.assertEqual(alias._key(), replace(alias, cpu_resources=("cpu", "host"))._key())
        self.assertNotEqual(alias._key(), self.history._key())

    def test_busy_uncertain_and_unavailable_block_only_cpu_history(self):
        self.populate()
        self.assertEqual(duration(self.history.plan(choices())), 4.)
        for status in ("busy", "uncertain", "unavailable"):
            self.observe.return_value = sample(status)
            plan = self.history.plan(choices())
            self.assertEqual(plan["history"]["cpu_load"], sample(status))
            self.assertEqual(plan["selected"], "single")
            self.assertEqual(duration(plan), 18.)
            self.assertEqual(plan["concurrent_evidence"], [])
            records = plan["history"]["observations"]
            self.assertEqual(len(records), 5)
            for item in records:
                affected = any("cpu" in group for group in item["assignments"].values())
                self.assertEqual(item["rejection"], f"cpu_load_{status}" if affected else None)
        self.observe.return_value = sample("clear")
        self.assertEqual(duration(self.history.plan(choices())), 4.)

    def test_explicit_cpu_estimates_remain_available_but_no_implicit_concurrency(self):
        self.populate()
        self.observe.return_value = sample("busy")
        jobs = choices()
        jobs["b"] = [RunEstimate(("cpu",), 6., True)]
        plan = self.history.plan(jobs, overrides={"b": ("cpu",)})
        self.assertEqual(duration(plan), 14.)
        report = self.history.execute(plan, lambda *_: self.tick())
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["history"]["status"], "cpu_load_busy")
        for option in (RunEstimate(("cpu",), 2., False), RunEstimate(("cpu",), 2., True, available=False)):
            self.assertIsNone(self.history.plan({"b": [option]})["selected"])

    def test_changed_load_or_environment_invalidates_cpu_plan_before_launch(self):
        self.populate()
        plan = self.history.plan(choices())
        launch = Mock()
        for status in ("busy", "uncertain", "unavailable"):
            self.observe.return_value = sample(status)
            with self.assertRaisesRegex(ValueError, "Plan again"):
                self.history.execute(plan, launch)
        tampered = deepcopy(plan)
        tampered["history"]["cpu_load"]["status"] = "busy"
        with self.assertRaisesRegex(ValueError, "modified"):
            self.history.execute(tampered, launch)
        with patch.dict(os.environ, OMP_NUM_THREADS="new-value"):
            with self.assertRaisesRegex(ValueError, "environment"):
                self.history.execute(plan, launch)
        launch.assert_not_called()
        fallback = self.history.plan(choices())
        self.assertEqual(duration(fallback), 18.)
        self.assertTrue(self.history.execute(fallback, lambda *_: self.tick())["quality_ok"])

    def test_manual_runs_always_execute_but_only_record_two_clear_samples(self):
        run = Mock(side_effect=lambda *_: self.tick())
        for before, after in (("busy", "clear"), ("clear", "uncertain"), ("unavailable", "unavailable")):
            self.observe.side_effect = [sample(before), sample(after)]
            report = self.history.run({"b": ("cpu",)}, run)
            self.assertTrue(report["quality_ok"])
            self.assertEqual(report["history"]["batches"], 0)
            self.assertEqual(report["history"]["cpu_load"], dict(before=sample(before), after=sample(after)))
            self.assertFalse(self.rows)
        self.assertEqual(run.call_count, 3)
        self.observe.side_effect = None
        self.assertEqual(self.history.run({"b": ("cpu",)}, run)["history"]["status"], "recorded")
        self.assertEqual(duration(self.history.plan({"b": [RunEstimate(("cpu",))]})), 1.)

    def test_gpu_only_execution_continues_but_contaminated_times_are_not_saved(self):
        plan = self.history.plan({"a": [RunEstimate(("gpu",), 1., True)]})
        for before, after in (("busy", "clear"), ("clear", "unavailable")):
            self.observe.side_effect = [sample(before), sample(after)]
            report = self.history.execute(plan, lambda *_: self.tick())
            self.assertTrue(report["quality_ok"])
            self.assertEqual(report["history"]["batches"], 0)
            self.assertFalse(self.rows)
        self.observe.side_effect = None
        self.assertEqual(self.history.execute(plan, lambda *_: self.tick())["history"]["status"], "recorded")

    def test_cpu_only_example_empty_history_then_manual_and_auto(self):
        from examples import experiment_history as example

        args = ["--device", "cpu", "--history-dir", str(self.directory), "--check-cpu-load"]
        with patch.object(example, "train", side_effect=lambda *_: self.tick()) as launch:
            for status in ("clear", "unavailable"):
                self.observe.return_value = sample(status)
                with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    example.main([*args, "--mode", "auto"])
                self.assertIn("--mode primary", err.getvalue())
            launch.assert_not_called()
            self.observe.return_value = sample("clear")
            with redirect_stdout(StringIO()) as output:
                example.main([*args, "--mode", "primary"])
                example.main([*args, "--mode", "auto"])
            manual, plan, executed = map(json.loads, output.getvalue().splitlines())
            self.assertEqual(manual["history"]["status"], "recorded")
            self.assertEqual(plan["cpu_load"]["status"], "clear")
            self.assertTrue(executed["quality_ok"])
