"""Write diagnostics reflect the committed transaction or a specific rejection."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _experiment_execution, _experiment_store
from forest_p.experiments import ExperimentHistory, RunEstimate


A = dict(alpha=("gpu",))
B = dict(beta=("cpu",))
PAIR = dict(**A, **B)


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class ObservationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = ExperimentHistory(Path(folder.name), "private-version", "local", cpu_resources=("cpu",),
                                         separate_cpu_load=True)
        self.time = 0.
        self.load = Mock(return_value={"status": "clear"})
        for p in (patch("forest_p._cpu_load.observe", self.load),
                  patch.object(_experiment_execution, "perf_counter", lambda: self.time)):
            p.start()
            self.addCleanup(p.stop)

    def tick(self, n):
        self.time += n
        return dict(quality_ok=True, private="sensitive-result")

    def record(self, n):
        return self.history.run(A, lambda *_: self.tick(n), explain=True)["history"]

    def simultaneous(self, n):
        wait = Barrier(2, action=lambda: self.tick(n), timeout=3)

        def valid(*_):
            wait.wait()
            return dict(quality_ok=True)

        return self.history.run(PAIR, valid, explain=True)["history"]["outcomes"][0]

    def test_default_contract_unchanged_and_strict_opt_in(self):
        r = self.history.run(A, lambda *_: self.tick(1.))
        self.assertNotIn("outcomes", r["history"])
        calls = Mock()
        with self.assertRaises(ValueError):
            self.history.run(A, calls, explain=1)
        calls.assert_not_called()
        self.history = replace(self.history, separate_cpu_load=False)
        self.assertIsNone(self.record(2.)["outcomes"][0]["timing_changed"])

    def test_retries_exhaustion_and_owning_task_failures_are_separate(self):
        def failing(task, *_):
            self.tick(1.)
            if task == "beta":
                raise RuntimeError("sensitive-exception")
            return {"quality_ok": False}

        r = self.history.run(PAIR, failing, explain=True, max_retries=1)
        self.assertEqual(r["retries"], 2)
        outcome, = r["history"]["outcomes"]
        self.assertFalse(outcome["accepted"])
        self.assertEqual(outcome["failures"], {"alpha": "quality_failed", "beta": "exception"})
        self.assertEqual(r["history"]["status"], "recorded")
        r = self.history.run(A, lambda *a: self.tick(2.) if a[-1] == 2 else None, explain=True, max_retries=1)
        self.assertTrue(r["history"]["outcomes"][0]["accepted"])
        self.assertEqual(r["history"]["outcomes"][0]["failures"], {})
        self.assertNotIn("sensitive", json.dumps(r["history"]))
        path = self.history.directory / _experiment_store._FILE
        for text in (b"sensitive", b"private-version", b"alpha", b"beta"):
            self.assertNotIn(text, path.read_bytes())

    def test_no_overlap_does_not_count_as_successful_measurement(self):
        # Force a serial worker even though two independent tasks were requested.
        executor = _experiment_execution.ThreadPoolExecutor
        with patch.object(_experiment_execution, "ThreadPoolExecutor", lambda **_: executor(max_workers=1)):
            report = self.history.run(PAIR, lambda *_: self.tick(3.), explain=True)
        self.assertTrue(report["quality_ok"])
        outcome, = report["history"]["outcomes"]
        self.assertFalse(outcome["accepted"])
        self.assertEqual(outcome["reason"], "no_overlap")
        self.assertEqual(outcome["failures"], {})

    def test_large_option_sets_inspect_only_requested_concurrency(self):
        jobs = {str(i): [RunEstimate((f"gpu-{j}",)) for j in range(8)] for i in range(32)}
        jobs["0"].append(RunEstimate(("gpu-0", "gpu-1")))
        group = {"2": ("gpu-4",), "0": ("gpu-1", "gpu-0"), "1": ("gpu-2",)}
        plan = self.history.plan(jobs, inspect_batches=[group])
        result = plan["history"]["coverage"]
        self.assertEqual(len(result), 32 * 8 + 2)
        self.assertEqual(result[-1]["assignments"]["0"], ["gpu-0", "gpu-1"])
        self.assertEqual(result[-1]["needed"], 2)
        self.assertEqual(result[-1]["blocked_by"], ["0", "1", "2"])
        self.assertIsNone(plan["selected"])

    def test_drift_resets_solo_and_pair_samples_without_reporting_discarded_changes(self):
        for duration, expected in [(10., False), (11.5, False), (15., True)]:
            r = self.record(duration)["outcomes"][0]
            self.assertTrue(r["accepted"])
            self.assertIs(r["timing_changed"], expected)
        self.assertFalse(self.simultaneous(20.)["timing_changed"])
        self.assertTrue(self.simultaneous(24.)["timing_changed"])
        self.load.side_effect = [{"status": "clear"}, {"status": "busy"}]
        rejected = self.record(50.)
        self.assertEqual(rejected["batches"], 0)
        self.assertEqual(rejected["outcomes"][0]["reason"], "cpu_load_changed")
        self.assertIsNone(rejected["outcomes"][0]["timing_changed"])
        self.load.side_effect = None
        self.assertFalse(self.record(15.)["outcomes"][0]["timing_changed"])

    def test_rollback_must_not_claim_a_change_was_saved(self):
        import sqlite3
        from contextlib import closing
        self.record(1.)
        with closing(sqlite3.connect(self.history.directory / _experiment_store._FILE)) as db, db:
            db.execute("CREATE TRIGGER deny BEFORE INSERT ON observations BEGIN SELECT RAISE(ABORT,'stop'); END")
        outcome, = self.record(4.)["outcomes"]
        self.assertEqual(outcome["reason"], "unavailable")
        self.assertFalse(outcome["accepted"])
        self.assertIsNone(outcome["timing_changed"])
        plan = self.history.plan({"alpha": [RunEstimate(("gpu",))]}, inspect_batches=[])
        self.assertEqual(plan["history"]["forecast"]["seconds"], 1.)
