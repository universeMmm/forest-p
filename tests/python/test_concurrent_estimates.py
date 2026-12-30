"""Offline scheduling with measured contention. No training or device discovery."""

import json
import unittest

from forest_p.experiments import ConcurrentEstimate, RunEstimate, plan_experiments


FORWARD = (("a", ("gpu",)), ("b", ("cpu",)))
REVERSE = (("a", ("cpu",)), ("b", ("gpu",)))


def two_jobs():
    return {task: [RunEstimate(("gpu",), 5, True), RunEstimate(("cpu",), 7, True)]
            for task in ("a", "b")}


def batch(tasks, seconds):
    return ConcurrentEstimate(tuple((t, (t,)) for t in tasks), seconds, True)


class ConcurrentTests(unittest.TestCase):
    def assert_waves(self, jobs, plan):
        self.assertCountEqual([r["task"] for r in plan["schedule"]], jobs)
        start, previous = 0., []
        for i, wave in enumerate(plan["waves"]):
            entries = [r for r in plan["schedule"] if r["wave"] == i]
            self.assertCountEqual([r["task"] for r in entries], wave["tasks"])
            self.assertEqual(wave["source"], "concurrent" if len(entries) > 1 else "standalone")
            occupied = set()
            for row in entries:
                self.assertCountEqual(row["after"], previous)
                self.assertEqual(row["start_seconds"], start)
                self.assertEqual(row["end_seconds"], start + wave["seconds"])
                self.assertTrue(occupied.isdisjoint(row["resources"]))
                occupied.update(row["resources"])
                self.assertIn(tuple(row["resources"]), [r.resources for r in jobs[row["task"]]])
            previous = wave["tasks"]
            start += wave["seconds"]
        self.assertEqual(start, plan["makespan_seconds"])
        self.assertLessEqual(plan["lower_bound_seconds"], start)

    def test_missing_or_slow_overlap_cannot_reappear_in_mixed(self):
        jobs = two_jobs()
        legacy = plan_experiments(jobs)
        self.assertIsNone(legacy["concurrent_evidence"])
        self.assertEqual(legacy["plans"]["independent"]["makespan_seconds"], 7)
        slow = ConcurrentEstimate(FORWARD, 11, True)
        for estimates in ([], [slow], [slow, ConcurrentEstimate(REVERSE, 12, True)]):
            with self.subTest(estimates=estimates):
                result = plan_experiments(jobs, concurrent=estimates)
                self.assertEqual(result["selected"], "single")
                self.assertEqual(len(result["concurrent_evidence"]), len(estimates))
                for mode in ("independent", "mixed"):
                    plan = result["plans"][mode]
                    self.assertEqual(plan["makespan_seconds"], 10)
                    self.assertEqual(len(plan["waves"]), 2)
                    self.assert_waves(jobs, plan)

    def test_reverse_assignment_is_distinct_and_retries_count_once(self):
        jobs = two_jobs()
        estimates = [ConcurrentEstimate(FORWARD, 12, True),
                     ConcurrentEstimate(REVERSE[::-1], 8, True, retries=2)]
        result = plan_experiments(jobs, concurrent=estimates)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, plan_experiments(dict(reversed(jobs.items())), concurrent=estimates[::-1]))
        self.assertEqual(result["selected"], "independent")
        for mode in ("independent", "mixed"):
            plan = result["plans"][mode]
            self.assertEqual(plan["makespan_seconds"], 8)
            self.assertEqual(plan["waves"][0]["retries"], 2)
            self.assertEqual(sum(r["retries"] for r in plan["schedule"]), 0)
            self.assertEqual({r["task"]: tuple(r["resources"]) for r in plan["schedule"]}, dict(REVERSE))
            self.assert_waves(jobs, plan)

    def test_auto_requires_strictly_more_than_five_percent(self):
        jobs = two_jobs()
        estimates = [ConcurrentEstimate(FORWARD, 9.5, True)]
        result = plan_experiments(jobs, concurrent=estimates)
        self.assertEqual((result["fastest"], result["selected"], result["reason"]),
                         ("independent", "single", "insufficient_gain"))
        for kwargs in (dict(min_gain=0), dict(strategy="independent")):
            self.assertEqual(plan_experiments(jobs, concurrent=estimates, **kwargs)["selected"], "independent")
        faster = [ConcurrentEstimate(FORWARD, 9.49, True)]
        self.assertEqual(plan_experiments(jobs, concurrent=faster)["selected"], "independent")

    def test_forced_disjoint_devices_can_still_run_in_sequence(self):
        jobs = two_jobs()
        estimates = [ConcurrentEstimate(REVERSE, 8, True), ConcurrentEstimate(FORWARD, 14, True)]
        result = plan_experiments(jobs, overrides=dict(FORWARD), concurrent=estimates)
        self.assertIsNone(result["plans"]["single"])
        self.assertEqual(result["selected"], "independent")
        self.assertCountEqual([e["rejection"] for e in result["concurrent_evidence"]],
                              [None, "ineligible_assignment"])
        for mode in ("independent", "mixed"):
            plan = result["plans"][mode]
            self.assertEqual(plan["makespan_seconds"], 12)
            self.assertEqual({r["task"]: tuple(r["resources"]) for r in plan["schedule"]}, dict(FORWARD))
            self.assert_waves(jobs, plan)

    def test_rejected_measurements_leave_individual_routes_available(self):
        for estimate, reason in (
            (ConcurrentEstimate(FORWARD, 1), "unknown_quality"),
            (ConcurrentEstimate(FORWARD, 1, False), "quality_failed"),
            (ConcurrentEstimate(FORWARD, None, True), "missing_duration"),
            (ConcurrentEstimate(FORWARD, 1, True, failure="timeout", retries=2), "failed"),
        ):
            with self.subTest(reason=reason):
                result = plan_experiments(two_jobs(), concurrent=[estimate])
                row, = result["concurrent_evidence"]
                self.assertEqual((row["rejection"], row["failure"], row["retries"]),
                                 (reason, estimate.failure, estimate.retries))
                self.assertEqual(result["fastest"], "single")
                self.assertEqual(result["plans"]["mixed"]["makespan_seconds"], 10)

    def test_accepted_measurement_cannot_reinstate_an_ineligible_job(self):
        for option in (RunEstimate(("cpu",), 5), RunEstimate(("cpu",), 5, True, available=False),
                       RunEstimate(("cpu",), 5, True, failure="timeout")):
            with self.subTest(option=option):
                jobs = dict(a=two_jobs()["a"], b=[option])
                estimates = [ConcurrentEstimate(FORWARD, 2, True)]
                result = plan_experiments(jobs, concurrent=estimates)
                self.assertEqual(result["concurrent_evidence"][0]["rejection"], "ineligible_assignment")
                self.assertEqual(result["missing_tasks"], ["b"])
                self.assertTrue(all(plan is None for plan in result["plans"].values()))
                with self.assertRaisesRegex(ValueError, "No eligible option"):
                    plan_experiments(jobs, concurrent=estimates, overrides=dict(FORWARD))

    def test_joint_and_singletons_may_share_only_a_measured_mixed_wave(self):
        jobs = {name: [RunEstimate(("cpu",), 10, True), RunEstimate(("gpu", "mac"), 9, True)]
                for name in "abc"}
        jobs["c"].append(RunEstimate(("other",), 12, True))
        estimates = [ConcurrentEstimate([("b", ["cpu"]), ("a", ["mac", "gpu"]), ("c", ["other"])], 14, True)]
        result = plan_experiments(jobs, concurrent=estimates)
        self.assertEqual(result["selected"], "mixed")
        self.assertEqual({k: v["makespan_seconds"] for k, v in result["plans"].items()},
                         dict(single=30, joint=27, independent=30, mixed=14))
        self.assert_waves(jobs, result["plans"]["mixed"])
        self.assertEqual(len(result["plans"]["mixed"]["waves"]), 1)

    def test_exact_cover_beats_largest_single_saving(self):
        jobs = {t: [RunEstimate((t,), 10, True)] for t in "abcd"}
        # Taking ab first saves 7 s. The disjoint ac and bd batches save 12 s.
        estimates = [batch("ab", 13), batch("ac", 14), batch("bd", 14)]
        plan = plan_experiments(jobs, concurrent=estimates)["plans"]["independent"]
        self.assertEqual((plan["method"], plan["makespan_seconds"], plan["lower_bound_seconds"]),
                         ("exact", 28, 28))
        self.assertCountEqual([wave["tasks"] for wave in plan["waves"]], [["a", "c"], ["b", "d"]])
        self.assert_waves(jobs, plan)

    def test_greedy_avoids_conflicts_and_preserves_independent_baseline(self):
        jobs = {t: [RunEstimate((t,), 10, True)] for t in "abcdefghijklmnopq"}
        for t in "cd":
            jobs[t].append(RunEstimate(("gpu", "cpu"), 8, True))
        estimates = [batch("ab", 13), batch("ac", 12), batch("bd", 12), batch("ef", 25)]
        plans = plan_experiments(jobs, concurrent=estimates)["plans"]
        self.assertEqual(plans["independent"]["makespan_seconds"], 154)
        for mode in ("independent", "mixed"):
            plan = plans[mode]
            self.assertEqual(plan["method"], "greedy")
            self.assertLessEqual(plan["makespan_seconds"], 154)
            self.assert_waves(jobs, plan)

    def test_malformed_and_ambiguous_observations(self):
        for assignments in (None, (), FORWARD[:1], ("a", "b"), (("a", ()), FORWARD[1]),
                            (("a", ("cpu",)), FORWARD[0]), (("a", ("gpu", "cpu")), FORWARD[1])):
            with self.subTest(assignments=assignments), self.assertRaises(ValueError):
                ConcurrentEstimate(assignments, 1)
        for seconds in (True, 0, -1, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                ConcurrentEstimate(FORWARD, seconds)
        for kwargs in (dict(quality_ok=1), dict(failure=" "), dict(retries=-1), dict(retries=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ConcurrentEstimate(FORWARD, 1, **kwargs)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_experiments(two_jobs(), concurrent=[ConcurrentEstimate(FORWARD, 1, True),
                                                     ConcurrentEstimate(FORWARD[::-1], 2, False)])
        with self.assertRaisesRegex(ValueError, "unknown task"):
            plan_experiments(two_jobs(), concurrent=[batch("az", 3)])
        with self.assertRaisesRegex(TypeError, "ConcurrentEstimate"):
            plan_experiments(two_jobs(), concurrent=[RunEstimate(("cpu",), 1, True)])
