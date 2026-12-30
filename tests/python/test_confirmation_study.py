"""Ordering, cost attribution and independent confirmation evidence."""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import run_confirmation as study
from benchmarks.check_confirmation import _compare, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


class ProtocolTests(unittest.TestCase):
    def test_all_control_orders_reverse_after_automatic(self):
        self.assertEqual(len(study.ORDER), 52)
        orders = []
        for i in range(1, 7):
            rows = [(role, mode) for index, role, mode in study.ORDER if index == i]
            self.assertEqual([role for role, _ in rows], ["scheduled"] + 3*["before"] + ["auto"] + 3*["after"])
            self.assertEqual(rows[0], ("scheduled", "parallel"))
            before = tuple(mode for _, mode in rows[1:4])
            orders.append(before)
            self.assertEqual(tuple(mode for _, mode in rows[5:]), before[::-1])
        self.assertCountEqual(orders, permutations(study.FIXED))

    def test_same_placement_can_be_faster_than_a_control(self):
        fixed = [dict(fresh=11., parallel=3., series=6.), dict(fresh=9., parallel=5., series=6.)]
        item = _compare(fixed, 8., "fresh", dict(fresh=6., series=10.))
        self.assertEqual(item["missing_seconds"], 2.)
        self.assertEqual(item["selection_seconds"], 4.)
        self.assertEqual(item["same_placement_seconds"], -2.)
        self.assertEqual(item["gap_percent"], 100.)
        self.assertEqual(item["repeat_range"]["parallel"], 2.)
        with self.assertRaises(ValueError):
            _compare(fixed, 8., "fresh", dict(series=10.))

    def test_fallback_is_not_a_ranking_error(self):
        fixed = [dict(fresh=8., parallel=7., series=9.)]*2
        item = _compare(fixed, 10., "series", {})
        self.assertIsNone(item["selection_seconds"])
        self.assertIsNone(item["missing_seconds"])
        self.assertEqual(item["fallback_seconds"], 2.)
        self.assertEqual(item["same_placement_seconds"], 1.)

    def test_runner_preserves_failed_work_and_does_not_resume_in_place(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "study"
            with patch.object(study.subprocess, "run", side_effect=RuntimeError("private")) as run:
                with self.assertRaises(RuntimeError):
                    study.measure(path, "mps")
                data = _load(path / "measurements.json")
                self.assertEqual(data["errors"], ["RuntimeError"])
                self.assertFalse(data["complete"])
                with self.assertRaises(ValueError):
                    replay(data)
                with self.assertRaises(FileExistsError):
                    study.measure(path, "mps")
                run.assert_called_once()


class ConfirmationArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load(Path(study.__file__).with_name("confirmation-m5.json"))

    def test_time_components_and_control_costs(self):
        data = deepcopy(self.data)
        result = replay(data)
        self.assertEqual(data, self.data)
        self.assertEqual((result["training_runs"], result["control_runs"], result["scheduled_runs"],
                          result["automatic_runs"], result["extra_probes"]), (104, 72, 20, 12, 0))
        self.assertEqual(len(result["groups"]), 6)
        self.assertGreater(result["confirmations"], 0)
        self.assertLessEqual(result["max_difference"], .0002)
        rows = data["records"]
        self.assertAlmostEqual(result["measured_seconds"], sum(r["seconds"] for r in rows))
        self.assertAlmostEqual(result["automatic_seconds"], sum(r["seconds"] for r in rows if r["role"] == "auto"))
        for g in result["groups"]:
            for field in ("seconds", "wall_s"):
                item = g[field]
                control = min(item["medians"].values())
                difference = sum(item[k] or 0 for k in ("selection_seconds", "missing_seconds",
                                                        "same_placement_seconds", "fallback_seconds"))
                self.assertAlmostEqual(item["seconds"]-control, difference)
                for k in study.FIXED:
                    self.assertEqual(item["medians"][k], median(r[field] for r in rows if
                                     r["index"] == g["index"] and r["mode"] == k and r["role"] in ("before","after")))

    def test_untrusted_decisions_and_mixed_histories(self):
        raw = self.data["records"]
        self.assertEqual(raw[5]["input_digest"], _digest([]))
        self.assertEqual(raw[8]["input_digest"], raw[4]["output_digest"])
        for path, value in (
            ((5, "input_digest"), raw[4]["output_digest"]),
            ((8, "input_digest"), raw[7]["output_digest"]),
            ((4, "report", "confirmation", "reason"), "stale"),
            ((4, "advice", "median_seconds", 0), 0.),
            ((4, "plan", "history", "seal"), "0"*64),
            ((8, "role"), "scheduled"), ((9, "output_digest"), "f"*64),
            ((6, "seconds"), .01), ((7, "planning_s"), .01),
            ((1, "report", "series", "startup_seconds"), 0.),
            ((1, "report", "tasks", 1, "attempts", 0, "result", "metrics", "validation"), 1.),
            ((3, "report", "quality_ok"), 1), ((6, "report", "tasks", 0, "resources"), ["mps"]),
            ((7, "report", "tasks", 0, "attempts", 0, "result", "metrics", "steps"), 5),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                data = deepcopy(self.data)
                item = data["records"]
                for k in path[:-1]:
                    item = item[k]
                item[path[-1]] = value
                replay(data)

    def test_recomputed_seal_does_not_authorize_a_different_strategy(self):
        data = deepcopy(self.data)
        plan = data["records"][8]["plan"]
        plan["reason"] = "override"
        del plan["history"]["seal"]
        plan["history"]["seal"] = _digest(plan)
        with self.assertRaisesRegex(ValueError, "schedule"):
            replay(data)
