"""Exercise callback scheduling with test doubles only."""

from copy import deepcopy
import json
from threading import Barrier, Event
import unittest

from forest_p.experiments import ConcurrentEstimate, RunEstimate, execute_plan, plan_experiments


def fixed(**assignments):
    jobs = {name: [RunEstimate(tuple(resources), 600., quality_ok=True)]
            for name, resources in assignments.items()}
    return plan_experiments(jobs, strategy="mixed")


def choice(plan):
    return plan["plans"][plan["selected"]]


def measured():
    jobs = {task: [RunEstimate((resource,), 20, True)] for task, resource in zip("abc", "xyz")}
    batch = ConcurrentEstimate((("a", ("x",)), ("b", ("y",))), 21, True)
    return plan_experiments(jobs, concurrent=[batch])


class ExecutionTests(unittest.TestCase):
    def test_disjoint_jobs_overlap_and_joint_job_waits_for_both(self):
        plan = fixed(a="x", b="y", both="xy", last="y")
        choice(plan)["schedule"].reverse()
        rendezvous = Barrier(2, timeout=3)

        def run(task, resources, attempt):
            if task in ("a", "b"):
                rendezvous.wait()
            return dict(quality_ok=True, assigned=resources)

        report = execute_plan(plan, run)
        self.assertTrue(report["quality_ok"], report)
        self.assertEqual([t["task"] for t in report["tasks"]], ["a", "b", "both", "last"])
        a, b, both, last = report["tasks"]
        self.assertLessEqual(max(a["start_seconds"], b["start_seconds"]),
                             min(a["end_seconds"], b["end_seconds"]))
        self.assertLessEqual(max(a["end_seconds"], b["end_seconds"]), both["start_seconds"])
        self.assertLessEqual(both["end_seconds"], last["start_seconds"])
        self.assertLessEqual(last["end_seconds"], report["makespan_seconds"])
        self.assertEqual(both["attempts"][0]["result"]["assigned"], ("x", "y"))
        self.assertEqual(report["failed_tasks"], [])
        self.assertEqual(report["failed_attempts"], 0)

    def test_free_resource_runs_next_job_while_another_is_still_busy(self):
        finished = Event()

        def run(task, resources, attempt):
            if task == "a":
                return dict(quality_ok=finished.wait(timeout=3))
            if task == "c":
                finished.set()
            return dict(quality_ok=True)

        report = execute_plan(fixed(a="x", b="y", c="y"), run, max_workers=2)
        self.assertTrue(report["quality_ok"], report)
        a, b, c = report["tasks"]
        self.assertLessEqual(b["end_seconds"], c["start_seconds"])
        self.assertLessEqual(c["start_seconds"], a["end_seconds"])

    def test_retries_stay_on_the_selected_resources_and_preserve_attempt_results(self):
        jobs = {task: [RunEstimate(("x",), 10, True), RunEstimate(("x", "y"), 2, True)]
                for task in ("a", "b", "c")}
        plan = plan_experiments(jobs, strategy="single")
        self.assertEqual(plan["fastest"], "joint")
        calls = []

        def run(task, resources, attempt):
            calls.append((task, resources, attempt))
            if task == "a" and attempt == 1:
                raise RuntimeError("private diagnostic")
            return dict(quality_ok=task == "c" or (task == "a" and attempt == 3), loss=10 / attempt)

        report = execute_plan(plan, run, max_retries=2)
        self.assertEqual(calls, [(t, ("x",), i) for t in "ab" for i in (1, 2, 3)] + [("c", ("x",), 1)])
        self.assertNotIn("private diagnostic", json.dumps(report, allow_nan=False))
        self.assertEqual(report["selected"], "single")
        self.assertFalse(report["quality_ok"])
        self.assertEqual(report["failed_tasks"], ["b"])
        self.assertEqual((report["retries"], report["failed_attempts"]), (4, 5))
        first, second, third = report["tasks"][0]["attempts"]
        self.assertEqual((first["failure"], first["error_type"]), ("exception", "RuntimeError"))
        self.assertIsNone(first["result"])
        self.assertEqual(second["failure"], "quality_failed")
        self.assertEqual(second["result"]["loss"], 5.)
        self.assertIsNone(third["failure"])
        self.assertEqual(third["attempt"], 3)
        self.assertLessEqual(second["end_seconds"], third["start_seconds"])
        self.assertEqual(third["elapsed_seconds"], third["end_seconds"] - third["start_seconds"])

    def test_missing_or_invalid_quality_and_historical_retries(self):
        plan = plan_experiments({"task": [RunEstimate(("cpu",), 1, True, retries=9)]})
        for output in (None, False, {}, {"quality_ok": 1}, {"quality_ok": "yes"}):
            with self.subTest(output=output):
                report = execute_plan(plan, lambda *_: output)
                self.assertFalse(report["quality_ok"])
                self.assertEqual(report["retries"], 0)
                self.assertEqual(report["failed_tasks"], ["task"])
                self.assertEqual(report["tasks"][0]["attempts"][0]["failure"], "invalid_result")

    def test_worker_limit_and_input_snapshot(self):
        plan = fixed(a="x", b="y")
        calls = []

        def run(task, resources, attempt):
            calls.append((task, resources))
            choice(plan)["schedule"][-1]["resources"][0] = "different"
            return {"quality_ok": True}

        report = execute_plan(plan, run, max_workers=1)
        self.assertTrue(report["quality_ok"])
        self.assertEqual(calls, [("a", ("x",)), ("b", ("y",))])
        self.assertLessEqual(report["tasks"][0]["end_seconds"], report["tasks"][1]["start_seconds"])

    def test_predecessors_cross_resources_and_failure_is_not_cancellation(self):
        plan = fixed(a="x", b="y", c="z")
        selected = choice(plan)
        selected["schedule"][2].update(start_seconds=600., end_seconds=1200., after=["a", "b"])
        selected["makespan_seconds"] = 1200.
        report = execute_plan(plan, lambda task, *_: {"quality_ok": task != "a"})
        self.assertEqual(report["failed_tasks"], ["a"])
        a, b, c = report["tasks"]
        self.assertLessEqual(max(a["end_seconds"], b["end_seconds"]), c["start_seconds"])
        self.assertTrue(c["quality_ok"])

    def test_measured_wave_reserves_workers_until_retries_finish(self):
        plan = json.loads(json.dumps(measured()))
        self.assert_rejected(plan, max_workers=1)
        rendezvous = Barrier(2, timeout=3)

        def run(task, resources, attempt):
            if task in ("a", "b") and attempt == 1:
                rendezvous.wait()
            return dict(quality_ok=task != "a" or attempt == 2)

        report = execute_plan(plan, run, max_retries=1)
        self.assertTrue(report["quality_ok"], report)
        self.assertEqual(report["retries"], 1)
        a, b, c = report["tasks"]
        self.assertLessEqual(max(a["end_seconds"], b["end_seconds"]), c["start_seconds"])

    def test_invalid_measured_waves_never_launch(self):
        for index, change in ((0, dict(wave=True)), (0, dict(wave=-1)), (0, dict(end_seconds=20)),
                              (1, dict(resources=["x"])), (2, dict(wave=2)), (2, dict(after=["b"]))):
            with self.subTest(index=index, change=change):
                plan = measured()
                choice(plan)["schedule"][index].update(change)
                self.assert_rejected(plan)
        plan = measured()
        del choice(plan)["schedule"][0]["wave"]
        self.assert_rejected(plan)

    def test_edited_assignments_or_missing_evidence_never_launch(self):
        plan = measured()
        choice(plan)["schedule"][0]["resources"] = ["unmeasured"]
        self.assert_rejected(plan)
        plan = measured()
        for row in choice(plan)["schedule"]:
            del row["wave"]
        self.assert_rejected(plan)
        for changes in (dict(quality_ok=None), dict(seconds=20), dict(failure="timeout"),
                        dict(rejection="ineligible_assignment")):
            plan = measured()
            plan["concurrent_evidence"][0].update(changes)
            self.assert_rejected(plan)
        self.assert_rejected(dict(measured(), concurrent_evidence=[]))

    def assert_rejected(self, plan, **kwargs):
        calls = []
        with self.assertRaises(ValueError):
            execute_plan(plan, lambda *args: calls.append(args), **kwargs)
        self.assertFalse(calls)

    def test_invalid_schedules_never_launch_partial_work(self):
        self.assert_rejected(plan_experiments({"missing": []}))
        self.assert_rejected(plan_experiments({"a": [RunEstimate(("x",), 2, True)]}, strategy="joint"))
        valid = fixed(a="x", b="x")
        self.assert_rejected(dict(valid, task_names=["a", "b", "c"]))
        self.assert_rejected(dict(valid, missing_tasks=["c"]))
        for changes in (dict(task="a"), dict(task=""), dict(resources=[]), dict(resources=["x", "x"]),
                        dict(resources="x"), dict(start_seconds=599.), dict(start_seconds=False),
                        dict(start_seconds=float("nan")), dict(end_seconds=float("inf")),
                        dict(end_seconds=600.), dict(end_seconds=1201.), dict(after=["a", "a"]),
                        dict(after=["unknown"]), dict(after=["b"]), dict(after="a"), dict(after=[1])):
            with self.subTest(changes=changes):
                plan = deepcopy(valid)
                choice(plan)["schedule"][1].update(changes)
                self.assert_rejected(plan)
        overlapping = fixed(a="x", b="y")
        choice(overlapping)["schedule"][1]["after"] = ["a"]
        self.assert_rejected(overlapping)

    def test_invalid_arguments_and_control_flow_exceptions(self):
        plan = fixed(a="x")
        for options in (dict(max_retries=True), dict(max_retries=-1), dict(max_retries=2.5),
                        dict(max_workers=0), dict(max_workers=False), dict(max_workers=1.)):
            self.assert_rejected(plan, **options)
        with self.assertRaises(TypeError):
            execute_plan(plan, None)

        def interrupt(*args):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            execute_plan(plan, interrupt)
