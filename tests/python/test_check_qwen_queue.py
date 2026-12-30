"""Audit the raw queue without optional packages, clocks, training or SQLite."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from benchmarks.check_qwen_queue import replay
from benchmarks.run_qwen_queue import assignments, dispatch
from benchmarks.qwen_cluster import _digest


class QueueDispatchTests(unittest.TestCase):
    def dispatch(self, kind="auto", selected="independent", error=None):
        store = Mock()
        store.plan.return_value = dict(selected=selected)
        store.execute.side_effect = error
        store.execute.return_value = "executed"
        store.run.return_value = "fixed"
        record = dict(kind=kind, fallback=None)
        callback = Mock()
        output = dispatch(store, record, "jobs", assignments("mps", [1, 2]), callback, iter([1., 3.]).__next__)
        return store, record, callback, output

    def test_planned_job_may_read_history_but_is_never_reassigned_or_duplicated(self):
        for kind, expected in (("primary", {"first": ("mps",), "second": ("mps",)}),
                               ("helper", {"first": ("cpu",)}),
                               ("pair", {"first": ("cpu",), "second": ("mps",)})):
            store, record, callback, result = self.dispatch(kind)
            self.assertEqual(result, "fixed")
            store.plan.assert_called_once_with("jobs", inspect_batches=[{"first": ("cpu",), "second": ("mps",)}])
            store.run.assert_called_once_with(expected, callback, explain=True)
            store.execute.assert_not_called()

    def test_controls_never_read_the_planner_and_qualified_plans_do_not_probe(self):
        for kind in ("parallel", "control"):
            store, *_ = self.dispatch(kind)
            store.plan.assert_not_called()
            store.execute.assert_not_called()
            store.run.assert_called_once()
        store, record, callback, result = self.dispatch()
        self.assertEqual(result, "executed")
        store.run.assert_not_called()
        store.execute.assert_called_once_with(record["plan"], callback)

    def test_fallback_only_on_missing_plan_or_prelaunch_change(self):
        store, record, callback, result = self.dispatch(selected=None)
        self.assertEqual(record["fallback"], "no_estimate")
        store.execute.assert_not_called()
        store.run.assert_called_once_with({"first": ("mps",), "second": ("mps",)}, callback, explain=True)
        error = "CPU load changed to busy. Plan again."
        store, record, callback, result = self.dispatch(error=ValueError(error))
        store.plan.assert_called_once()
        self.assertEqual(record["fallback"], error)
        self.assertEqual(record["rejected_s"], 2.)
        store.run.assert_called_once()
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.dispatch(error=ValueError("unknown failure"))


class QueueArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/qwen-queue-m5.json").read_bytes())

    def test_control_isolation_full_queue_totals_and_fixed_costs(self):
        with patch("forest_p._cpu_load.observe", side_effect=AssertionError), \
                patch("forest_p._experiment_store.recent", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            result = replay(self.data)
        self.assertEqual((result["scheduled_jobs"], result["controls"], result["comparisons"]), (11, 15, 19))
        self.assertEqual(result["training_runs"], 26)
        self.assertLessEqual(result["max_difference"], .0002)
        for name, kinds in (("planned", ("primary", "helper", "pair", "auto")), ("control", ("control",))):
            records = [r for r in self.data["records"] if r["kind"] in kinds]
            self.assertAlmostEqual(result["total_seconds"][name], sum(r["wall_s"] for r in records))
            seeds = [s for r in records for s in r["seeds"]]
            self.assertEqual(sorted(seeds), list(range(52701, 52712)))
        for g in result["groups"]:
            runs = g["runs"]
            best = min(runs[k]["seconds"] for k in ("parallel", "control"))
            self.assertAlmostEqual(g["gap_percent"], 100 * (runs["auto"]["seconds"] / best - 1))

    def test_profile_and_coverage_must_be_reconstructed_even_with_fresh_seal(self):
        for key, value in (("needed", 100), ("blocked_by", ["unrelated"]), ("reason", "ignored")):
            state = deepcopy(self.data)
            plan = state["records"][0]["plan"]
            info = plan["history"]
            info["coverage"][-1][key] = value
            del info["seal"]
            info["seal"] = _digest(plan)
            with self.assertRaisesRegex(ValueError, "coverage"):
                replay(state)

    def test_invalid_queue_attempts_order_and_clock_are_rejected(self):
        for index, key, value in ((0, "plan_s", 0), (2, "directory", "history"), (3, "wall_s", .001),
                                  (4, "kind", "auto"), (5, "plan", {}), (7, "launch_label", "trial"),
                                  (8, "seeds", [52701, 52702]), (9, "rejected_s", 5), (13, "fallback", "bad")):
            state = deepcopy(self.data)
            state["records"][index][key] = value
            with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                replay(state)

    def test_qualification_and_changed_timing_are_not_accepted_on_trust(self):
        for key in ("committed", "outcome", "quality", "step", "budget", "training", "phase", "target"):
            state = deepcopy(self.data)
            result = state["records"][0]["execution"]
            report = result["tasks"][0]["attempts"][0]["result"]["run"]["report"]
            if key == "committed":
                result["history"]["batches"] = 99
            elif key == "outcome":
                result["history"]["outcomes"][0]["timing_changed"] = 1
            elif key == "quality":
                state["quality"]["52701"] = []
            elif key == "step":
                report["history"][0]["valid_tokens"] += 1
            elif key == "budget":
                state["settings"]["steps"]["first"] = 32
            elif key == "training":
                report["validation_loss"] = 4.8
            elif key == "phase":
                report["phase_seconds"]["loading"] += 1.
            else:
                state["settings"]["targets"]["first"] = 9.
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(state)
