"""Public coverage reports share the planner's read-only history snapshot."""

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


MPS, CPU, CUDA = ("mps",), ("cpu",), ("cuda",)
A, B = {"a": MPS}, {"b": CPU}
PAIR = {**A, **B}


def jobs():
    return {name: [RunEstimate(group)] for name, group in PAIR.items()}


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ExperimentCoverageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.history = ExperimentHistory(Path(folder.name) / "history", "model", "host", max_age_seconds=60,
                                         cpu_resources=CPU, separate_cpu_load=True)
        self.now = 1000.
        self.elapsed = 0.
        self.state = "clear"
        self.observe = Mock(side_effect=self.sample)
        for hook in (patch.object(_cpu_load, "observe", self.observe),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
                     patch("time.time", lambda: self.now)):
            hook.start()
            self.addCleanup(hook.stop)

    def sample(self):
        values = {"clear": [.2] * 3, "busy": [.8] * 3, "uncertain": [.4] * 3, "unavailable": []}
        return dict(status=self.state, logical_cpus=8 if values[self.state] else 0,
                    busy_fractions=values[self.state], seconds=.125)

    def tick(self, seconds):
        self.elapsed += seconds
        return dict(quality_ok=True)

    def solo(self, assignment, seconds):
        report = self.history.run(assignment, lambda *_: self.tick(seconds))
        self.assertTrue(report["quality_ok"])

    def concurrent(self, seconds, *, ok=True):
        ready = Barrier(2, action=lambda: self.tick(seconds), timeout=3)

        def run(task, resources, attempt):
            ready.wait()
            return dict(quality_ok=ok or task == "a")

        report = self.history.run(PAIR, run)
        self.assertIs(report["quality_ok"], ok)
        self.assertEqual(report["makespan_seconds"], seconds)

    def inspect(self, options=None, **kwargs):
        return self.history.plan(jobs() if options is None else options, inspect_batches=[PAIR], **kwargs)

    def check(self, plan, assignment, eligible, samples, needed, blocked=()):
        requested = {name: sorted(group) for name, group in assignment.items()}
        row, = [r for r in plan["history"]["coverage"] if r["assignments"] == requested]
        self.assertIs(row["eligible"], eligible)
        self.assertIs(type(row["samples"]), int)
        self.assertEqual(row["samples"], samples)
        self.assertIs(type(row["needed"]), type(needed))
        self.assertEqual(row["needed"], needed)
        self.assertEqual(row["blocked_by"], list(blocked))
        if eligible:
            self.assertIsNone(row["reason"])
        else:
            self.assertIsInstance(row["reason"], str)
            self.assertTrue(row["reason"].strip())
        return row

    def test_opt_in_visits_declared_options_and_requested_batches_only(self):
        options = {str(i): [RunEstimate((str(i),)), RunEstimate(CPU)] for i in range(32)}
        options["0"].append(RunEstimate(MPS + CUDA))
        first = {"0": MPS + CUDA, "1": ("1",), "2": CPU}
        second = {"2": ("2",), "1": CPU}
        plain = self.history.plan(options)
        self.assertNotIn("coverage", plain["history"])
        self.assertEqual(plain, self.history.plan(options, inspect_batches=None))
        singles = self.history.plan(options, inspect_batches=[])["history"]["coverage"]
        self.assertEqual(len(singles), 65)
        self.assertTrue(all(len(row["assignments"]) == 1 for row in singles))
        plan = self.history.plan(options, inspect_batches=[second, first])
        rows = plan["history"]["coverage"]
        self.assertEqual(rows[:-2], singles)
        self.check(plan, {"0": MPS + CUDA}, False, 0, 1)
        self.check(plan, first, False, 0, 2, ("0", "1", "2"))
        self.check(plan, second, False, 0, 2, ("1", "2"))
        reversed_jobs = {name: runs[::-1] for name, runs in reversed(options.items())}
        reordered = {"2": ["cpu"], "1": ["1"], "0": ["cuda", "mps"]}
        other = self.history.plan(reversed_jobs, inspect_batches=[reordered, second])
        self.assertEqual(other["history"]["coverage"], rows)
        self.assertFalse(self.history.directory.exists())

    def test_inspection_uses_one_read_one_load_sample_and_does_not_limit_planning(self):
        import sqlite3

        self.solo(A, 10.)
        self.solo(B, 20.)
        self.concurrent(12.)
        self.concurrent(13.)
        plain = self.history.plan(jobs())
        plain["history"].pop("seal")
        self.assertEqual(plain["history"]["forecast"]["seconds"], 12.5)
        for batches in ([], [PAIR]):
            self.observe.reset_mock()
            with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                plan = self.history.plan(jobs(), inspect_batches=batches)
            self.observe.assert_called_once_with()
            connect.assert_called_once()
            self.assertIn("mode=ro", connect.call_args.args[0])
            self.assertEqual(len(plan["history"].pop("coverage")), 2 + len(batches))
            plan["history"].pop("seal")
            self.assertEqual(plain, plan)

    def test_overlaps_never_supply_singles_and_blockers_do_not_inflate_needed(self):
        self.concurrent(12.)
        self.check(self.inspect(), PAIR, False, 1, 1, ("a", "b"))
        self.concurrent(13.)
        plan = self.inspect()
        self.assertIsNone(plan["selected"])
        self.check(plan, A, False, 0, 1)
        self.check(plan, B, False, 0, 1)
        self.check(plan, PAIR, False, 2, 0, ("a", "b"))
        self.solo(A, 10.)
        self.check(self.inspect(), PAIR, False, 2, 0, ("b",))
        self.solo(B, 20.)
        plan = self.inspect()
        self.check(plan, A, True, 1, 0)
        self.check(plan, B, True, 1, 0)
        self.check(plan, PAIR, True, 2, 0)

    def test_default_mode_one_overlap_then_drift_and_failure_barriers(self):
        self.history = replace(self.history, separate_cpu_load=False, cpu_resources=())
        self.solo(A, 10.)
        self.solo(B, 20.)
        self.check(self.inspect(), PAIR, False, 0, 1)
        self.concurrent(12.)
        self.check(self.inspect(), PAIR, True, 1, 0)
        self.concurrent(16.)
        self.check(self.inspect(), PAIR, False, 1, 1)
        self.concurrent(16.)
        self.check(self.inspect(), PAIR, True, 2, 0)
        self.concurrent(16., ok=False)
        self.check(self.inspect(), PAIR, False, 0, 1)
        self.now += 61.
        expired = self.inspect()
        self.check(expired, A, False, 0, 1)
        self.check(expired, PAIR, False, 0, 1, ("a", "b"))
        self.observe.assert_not_called()

    def test_override_and_explicit_exclusions_precede_successful_history(self):
        self.solo(A, 10.)
        self.concurrent(12.)
        self.concurrent(12.)
        options = {"a": [RunEstimate(MPS), RunEstimate(CPU, 7., True)], "b": [RunEstimate(CPU, 20., True)]}
        plan = self.inspect(options, overrides={"a": CPU})
        self.check(plan, A, False, 1, None)
        self.check(plan, {"a": CPU}, True, 0, 0)
        self.check(plan, PAIR, False, 2, None, ("a",))
        for exclusion in (RunEstimate(MPS, available=False), RunEstimate(MPS, failure="failed"),
                          RunEstimate(MPS, 10.), RunEstimate(MPS, 10., False), RunEstimate(MPS, quality_ok=False)):
            with self.subTest(exclusion=exclusion):
                options["a"] = [exclusion]
                plan = self.inspect(options)
                self.check(plan, A, False, 1, None)
                self.check(plan, B, True, 0, 0)
                self.check(plan, PAIR, False, 2, None, ("a",))
                self.assertIsNone(plan["selected"])

    def test_explicit_cost_conflict_blocks_overlap_even_without_pair_history(self):
        self.solo(A, 10.)
        self.solo(B, 20.)
        for samples in (0, 2):
            if samples:
                self.concurrent(12.)
                self.concurrent(13.)
            with self.subTest(samples=samples):
                options = {"a": [RunEstimate(MPS, 11.51, True)], "b": [RunEstimate(CPU)]}
                plan = self.inspect(options)
                self.check(plan, A, True, 1, 0)
                row = self.check(plan, PAIR, False, samples, None, ("a",))
                self.assertEqual(row["reason"], "member_changed")
                options["a"] = [RunEstimate(MPS, 11.5, True)]
                self.check(self.inspect(options), PAIR, samples == 2, samples, 2 - samples)

    def test_recovering_failed_member_requires_fresh_overlaps(self):
        self.solo(B, 20.)
        self.history.run(A, lambda *_: dict(self.tick(10.), quality_ok=False))
        self.concurrent(12.)
        self.concurrent(12.)
        plan = self.inspect()
        self.check(plan, A, False, 0, 1)
        self.check(plan, PAIR, False, 2, None, ("a",))
        self.solo(A, 10.)
        recovered = self.inspect()
        self.check(recovered, A, True, 1, 0)
        self.check(recovered, PAIR, False, 0, 2)

    def test_legacy_busy_gate_keeps_gpu_evidence_but_cannot_record_new_samples(self):
        self.history = replace(self.history, separate_cpu_load=False)
        self.solo(A, 10.)
        self.solo(B, 20.)
        self.concurrent(12.)
        self.state = "busy"
        options = jobs()
        options["b"].append(RunEstimate(CUDA))
        plan = self.inspect(options)
        self.check(plan, A, True, 1, 0)
        self.check(plan, B, False, 1, None)
        self.check(plan, {"b": CUDA}, False, 0, None)
        self.check(plan, PAIR, False, 1, None, ("b",))

    def test_load_profiles_and_unavailable_history_do_not_invent_observations(self):
        self.solo(A, 10.)
        self.concurrent(12.)
        self.state = "busy"
        busy = self.inspect()
        self.check(busy, A, False, 0, 1)
        self.check(busy, PAIR, False, 0, 2, ("a", "b"))
        self.solo(B, 21.)
        for self.state in ("uncertain", "unavailable"):
            with patch("sqlite3.connect") as connect:
                plan = self.inspect()
                connect.assert_not_called()
            self.check(plan, A, False, 0, None)
            self.check(plan, PAIR, False, 0, None, ("a", "b"))
        self.state = "clear"
        self.check(self.inspect(), PAIR, False, 1, 1, ("b",))
        with patch.dict("sys.modules", {"sqlite3": None}):
            plan = self.inspect({"a": [RunEstimate(MPS)], "b": [RunEstimate(CPU, 20., True)]})
        self.check(plan, A, False, 0, None)
        self.check(plan, B, True, 0, 0)
        self.check(plan, PAIR, False, 0, None, ("a",))

    def test_round_trip_seals_coverage_and_executes_only_selected_assignments(self):
        options = {"a": [RunEstimate(MPS, 10., True)], "b": [RunEstimate(CPU), RunEstimate(MPS, 20., True)]}
        plan = self.inspect(options)
        callback = Mock(side_effect=lambda *_: self.tick(10.))
        altered = json.loads(json.dumps(plan))
        altered["history"]["coverage"][-1]["needed"] = 0
        with self.assertRaisesRegex(ValueError, "modified"):
            self.history.execute(altered, callback)
        callback.assert_not_called()
        report = self.history.execute(json.loads(json.dumps(plan)), callback)
        self.assertCountEqual([c.args for c in callback.call_args_list], [("a", MPS, 1), ("b", MPS, 1)])
        outcomes = report["history"]["outcomes"]
        self.assertCountEqual([r["assignments"] for r in outcomes], [{"a": ["mps"]}, {"b": ["mps"]}])
        self.assertTrue(all(r["accepted"] and r["reason"] is None for r in outcomes))
        self.check(self.inspect(), PAIR, False, 0, 2, ("b",))

    def test_reject_invalid_unknown_overlap_and_duplicate_batches(self):
        options = jobs()
        options["a"].append(RunEstimate(CPU + MPS))
        bad = ["pair", 0, {}, [None], [[]], [{}], [A], [{"a": MPS, "c": CPU}],
               [{"a": CUDA, "b": CPU}], [{"a": [], "b": CPU}], [{"a": "mps", "b": CPU}],
               [{"a": MPS + MPS, "b": CPU}], [{"a": MPS + CPU, "b": CPU}],
               [PAIR, {"b": ["cpu"], "a": ["mps"]}]]
        for batches in bad:
            with self.subTest(batches=batches), self.assertRaises((TypeError, ValueError)):
                self.history.plan(options, inspect_batches=batches)
        self.assertFalse(self.history.directory.exists())
