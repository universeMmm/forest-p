"""Enforce the maximum number of simultaneous tasks at planning time."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from forest_p.experiments import ExperimentHistory, RunEstimate
from forest_p._experiment_history import _member


class ConcurrencyLimitTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = ExperimentHistory(Path(folder.name), "grid", "local")
        self.jobs = {"a": [RunEstimate(("cpu",)), RunEstimate(("mps",))],
                     "b": [RunEstimate(("mps",))]}
        self.pair = dict(a=("cpu",), b=("mps",))

    def test_caps_measured_waves_without_deleting_evidence(self):
        key = self.store._key()
        def signature(names):
            return sorted(_member(key, name, group) for name, group in names.items())

        rows = [dict(signature=signature(group), seconds=seconds, quality_ok=True, retries=0)
                for group, seconds in [(self.pair, 3), ({"a": ("cpu",)}, 3), ({"b": ("mps",)}, 3),
                                       ({"a": ("mps",)}, 4)]]
        with patch.object(ExperimentHistory, "_recent", return_value=("hit", rows)):
            full = self.store.plan(self.jobs, max_concurrent=2)
            self.assertEqual(full["selected"], "independent")
            self.assertEqual(full["plans"]["independent"]["makespan_seconds"], 3)
            limited = self.store.plan(self.jobs, max_concurrent=1, inspect_batches=[self.pair])
            self.assertEqual(limited["plans"][limited["selected"]]["makespan_seconds"], 6)
            self.assertEqual(limited["history"]["coverage"][-1]["reason"], "concurrency_limit")
            self.assertIsNone(limited["history"]["coverage"][-1]["needed"])
            self.assertEqual(full["history"]["snapshot"], limited["history"]["snapshot"])
            limited["history"]["max_concurrent"] = 2
            run = Mock()
            with self.assertRaisesRegex(ValueError, "modified"):
                self.store.execute(limited, run)
            run.assert_not_called()

    def test_fallback_cannot_bypass_the_cap_even_without_a_measurement(self):
        plan = self.store.plan(self.jobs, max_concurrent=1, fallbacks={"pair": self.pair})
        advice = plan["history"]["fallback"]
        self.assertIsNone(advice["suggested"])
        self.assertEqual(advice["candidates"]["pair"]["rejection"], "concurrency_limit")
        run = Mock()
        with self.assertRaises(ValueError):
            self.store.execute_fallback(plan, run)
        run.assert_not_called()

    def test_limit_counts_tasks_and_keeps_a_joint_assignment(self):
        plan = self.store.plan({"a": [RunEstimate(("cpu", "mps"), 3, True)]}, max_concurrent=1)
        self.assertEqual(plan["selected"], "joint")
        for invalid in (0, -1, False, 1., "1"):
            with self.assertRaisesRegex(ValueError, "max_concurrent"):
                self.store.plan(self.jobs, max_concurrent=invalid)
