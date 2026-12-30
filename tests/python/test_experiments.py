"""Planning uses supplied costs, never a live launcher or GPU discovery."""

import json
from pathlib import Path
import unittest

from examples.plan_experiments import replay, synthetic
from forest_p.experiments import RunEstimate, plan_experiments


def estimate(resources, seconds):
    return RunEstimate(tuple(resources), seconds, quality_ok=True)


class ExperimentTests(unittest.TestCase):
    def assert_feasible(self, jobs, plans):
        for plan in plans.values():
            if plan is None:
                continue
            ready = {}
            self.assertCountEqual([run["task"] for run in plan["schedule"]], jobs)
            for entry in plan["schedule"]:
                for name in entry["resources"]:
                    self.assertLessEqual(ready.get(name, 0.), entry["start_seconds"])
                    ready[name] = entry["end_seconds"]
            self.assertEqual(max(ready.values()), plan["makespan_seconds"])
            self.assertLessEqual(plan["lower_bound_seconds"], plan["makespan_seconds"])

    def test_measured_replay_does_not_invent_cpu_cost(self):
        jobs = replay(Path(__file__).resolve().parents[2] / "benchmarks" / "selection-320-m5.json")
        result = plan_experiments(jobs)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["selected"], "joint")
        self.assertEqual([x["reason"] for x in result["excluded"]], ["missing_duration"] * 2)
        plans = result["plans"]
        self.assertAlmostEqual(plans["single"]["makespan_seconds"], 51.356378417)
        self.assertAlmostEqual(plans["joint"]["makespan_seconds"], 48.715068292)
        self.assertEqual(plans["independent"]["makespan_seconds"], plans["single"]["makespan_seconds"])
        self.assert_feasible(jobs, plans)

    def test_mixed_schedule_and_deterministic_ties(self):
        jobs = synthetic()
        result = plan_experiments(jobs)
        self.assertEqual(result["fastest"], "mixed")
        self.assertEqual({mode: p["makespan_seconds"] for mode, p in result["plans"].items()},
                         dict(single=35, joint=37, independent=21, mixed=17))
        self.assertTrue(all(p["method"] == "exact" for p in result["plans"].values()))
        self.assert_feasible(jobs, result["plans"])
        reversed_jobs = {k: list(reversed(jobs[k])) for k in reversed(jobs)}
        self.assertEqual(plan_experiments(reversed_jobs), result)

    def test_quality_availability_failure_and_retry_accounting(self):
        jobs = dict(a=[
            RunEstimate(("a",), 1, quality_ok=False),
            RunEstimate(("b",), 1),
            RunEstimate(("c",), None, available=False),
            RunEstimate(("d",), 2, quality_ok=True, failure="timeout", retries=1),
            RunEstimate(("e",), 11, quality_ok=True, retries=2),
        ])
        result = plan_experiments(jobs)
        self.assertEqual([r["reason"] for r in result["excluded"]],
                         ["quality_failed", "unknown_quality", "unavailable", "failed"])
        self.assertEqual(result["excluded"][-1]["failure"], "timeout")
        self.assertEqual(result["plans"]["single"]["makespan_seconds"], 11)
        self.assertEqual(result["plans"]["single"]["schedule"][0]["retries"], 2)
        with self.assertRaisesRegex(ValueError, "No eligible option"):
            plan_experiments(jobs, overrides={"a": ("d",)})

    def test_overrides_never_silently_switch_strategies(self):
        result = plan_experiments(synthetic(), strategy="joint")
        self.assertEqual((result["selected"], result["fastest"]), ("joint", "mixed"))
        forced = plan_experiments(synthetic(), strategy="single", overrides={"first": ["mac", "cuda-host"]})
        self.assertIsNone(forced["selected"])
        self.assertIsNone(forced["plans"]["single"])
        self.assertIsNone(forced["plans"]["independent"])
        self.assertEqual(forced["fastest"], "mixed")

    def test_missing_task_prevents_partial_schedule(self):
        result = plan_experiments(dict(fine=[estimate("a", 10)], missing=[]))
        self.assertIsNone(result["selected"])
        self.assertEqual(result["missing_tasks"], ["missing"])
        self.assertTrue(all(p is None for p in result["plans"].values()))

    def test_exact_search_corrects_greedy_imbalance(self):
        jobs = {str(t): [estimate("a", t), estimate("b", t)] for t in (8, 7, 6, 5, 4)}
        result = plan_experiments(jobs)
        self.assertEqual(result["selected"], "independent")
        self.assertEqual(result["plans"]["independent"]["makespan_seconds"], 15)
        self.assert_feasible(jobs, result["plans"])

    def test_larger_search_reports_heuristic_and_lower_bound(self):
        jobs = {str(i): [estimate("a", 1), estimate("b", 1)] for i in range(13)}
        plans = plan_experiments(jobs)["plans"]
        self.assertEqual(plans["mixed"]["method"], "greedy")
        self.assertEqual(plans["mixed"]["makespan_seconds"], 7.)
        self.assertEqual(plans["mixed"]["lower_bound_seconds"], 6.5)
        self.assert_feasible(jobs, plans)

    def test_auto_discounts_small_parallel_predictions_only_when_single_is_feasible(self):
        jobs = {name: [estimate("a", 5), estimate("b", 9.5)] for name in ("x", "y")}
        result = plan_experiments(jobs)
        self.assertEqual((result["fastest"], result["selected"], result["reason"]),
                         ("independent", "single", "insufficient_gain"))
        self.assertEqual(plan_experiments(jobs, min_gain=0)["selected"], "independent")
        self.assertEqual(plan_experiments(jobs, strategy="independent")["selected"], "independent")
        self.assertEqual(plan_experiments(jobs, overrides={"x": ("a",), "y": ("b",)})["selected"],
                         "independent")
        for gain in (-.01, 1., True, float("nan")):
            with self.assertRaisesRegex(ValueError, "min_gain"):
                plan_experiments(jobs, min_gain=gain)

    def test_invalid_options(self):
        for resources in ((), ("a", "a"), ("",), "cpu", (1,)):
            with self.assertRaises(ValueError):
                RunEstimate(resources, 2, quality_ok=True)
        for duration in (-1., 0., float("inf"), True, float("nan")):
            with self.assertRaises(ValueError):
                RunEstimate(("a",), duration, quality_ok=True)
        for kwargs in (dict(quality_ok=1), dict(failure=""), dict(available=1), dict(retries=-1)):
            with self.assertRaises(ValueError):
                RunEstimate(("a",), 1., **kwargs)
        for kwargs in (dict(strategy="invalid"), dict(overrides={"other": ("a",)})):
            with self.assertRaises(ValueError):
                plan_experiments(synthetic(), **kwargs)
        with self.assertRaises(ValueError):
            plan_experiments({})
