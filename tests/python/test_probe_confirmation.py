"""Exercise the probe on a deterministic clock, keeping accelerator tests opt-in."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from benchmarks.probe_confirmation import measure
from benchmarks import check_confirmation_recovery as audit
from benchmarks.summarize_qwen_trials import _load
from forest_p import _experiment_execution


class DelayTests(unittest.TestCase):
    def test_archived_recovery_requires_interruption_and_disclosed_injection(self):
        raw = _load(Path(audit.__file__).with_name("confirmation-recovery-m5.json"))
        report = audit.replay(raw)
        self.assertEqual(report["training_runs"], 20)
        self.assertEqual(report["natural"]["confirmations"], 4)
        self.assertEqual(report["controlled"]["confirmations"], 3)
        self.assertGreaterEqual(report["controlled"]["injected_seconds"], 3.)
        for path, value in (
            (("interrupted", "passed"), True),
            (("continuation", "states", 0, "selected"), "independent"),
            (("continuation", "reports", 1, "confirmation", "sample_seconds"), 1.),
            (("injected", "reports", 2, "tasks", 0, "attempts", 0, "result", "injected_seconds"), 0.),
            (("injected", "reports", 2, "tasks", 1, "attempts", 0, "result", "injected_seconds"), 3.),
            (("continuation", "reports", 0, "tasks", 0, "attempts", 0, "result", "metrics", "loss"), 1.),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                data = deepcopy(raw)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                audit.replay(data)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trial"
        self.elapsed = 0.
        self.waits = []
        self.gate = Barrier(2, action=lambda: self.advance(4.), timeout=2)
        timer = patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed)
        timer.start()
        self.addCleanup(timer.stop)
        self.outcome = 1.5

    def advance(self, seconds):
        self.elapsed += seconds

    def task(self, task, resources, attempt):
        self.gate.wait()
        return dict(quality_ok=True, metrics=dict(devices=list(resources), steps=3 if task == "short" else 5,
                    resumed_from_step=None, selection=None, loss=1., validation=self.outcome))

    def delay(self, seconds):
        self.waits.append(seconds)
        self.advance(seconds)

    def probe(self):
        with patch("examples.experiment_history.train", self.task):
            return measure(self.path, "mps", clock=lambda: self.elapsed, sleep=self.delay)

    def test_recovers_after_two_normal_measurements(self):
        data = self.probe()
        self.assertTrue(data["passed"])
        self.assertEqual(self.waits, [3.])
        self.assertEqual([s["coverage"]["reason"] for s in data["states"]],
                         ["missing_overlap", "insufficient_samples", None, "timing_changed", "timing_changed", None])
        self.assertEqual([r["makespan_seconds"] for r in data["reports"]], [4., 4., 7., 4., 4.])
        self.assertEqual(data, _load(self.path / "probe.json"))
        with self.assertRaises(FileExistsError):
            self.probe()

    def test_unobserved_stall_cannot_pass(self):
        self.delay = lambda seconds: None
        with self.assertRaisesRegex(ValueError, "Delay not observed"):
            self.probe()
        data = _load(self.path / "probe.json")
        self.assertFalse(data["passed"])
        self.assertEqual(len(data["reports"]), 3)

    def test_inconsistent_metric_stops_before_more_work(self):
        self.outcome = 2.5
        with self.assertRaisesRegex(ValueError, "Validation target"):
            self.probe()
        data = _load(self.path / "probe.json")
        self.assertFalse(data["passed"])
        self.assertEqual(len(data["reports"]), 1)
        self.assertEqual(self.waits, [])
