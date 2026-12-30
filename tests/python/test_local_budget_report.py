"""Command-line wiring and independent replay of the local budget experiment."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
import unittest

from benchmarks import compare_local_budget as report
if __package__:
    from . import test_transformer_history_cli as cli
else:
    import test_transformer_history_cli as cli


class BudgetCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_uses_script_clock_and_keeps_reserves_distinct(self):
        self.selection.update(plan={"local_budget": {"scope": "next"}}, source="target")
        data = json.loads(self.invoke("--cluster", "--local-single-trials", "--selection-target-seconds", "3",
            "--target-include-startup", "--local-budget-history", "--history-dir", "prior",
            "--probe-budget-seconds", ".2", "--guard-probe-budget",
            "--local-probe-reserve", "mps=.15", "--local-probe-reserve", "cpu=.02"))
        settings = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(settings["local_budget_history"] and settings["explain_selection"])
        self.assertEqual(settings["target_start_time"], self.cli._SCRIPT_START)
        self.assertEqual(settings["local_probe_reserves"], (("mps", .15), ("cpu", .02)))
        self.assertEqual(data["local_budget"]["scope"], "next")

    def test_invalid_flags(self):
        guard = ("--probe-budget-seconds", ".2", "--guard-probe-budget")
        reserve = "--local-probe-reserve"
        for args in (("--target-include-startup",), ("--local-budget-history", "--history-dir", "prior"),
                     (*guard, "--local-budget-history"), (reserve, "mps=1"),
                     (*guard, reserve, "mps=.2", reserve, "mps=1"), (*guard, reserve, "gpu=.2"),
                     (*guard, reserve, "cuda:01=.1"), (*guard, reserve, "cpu=0"),
                     (*guard, reserve, "cpu=nan"), (*guard, reserve, "cpu")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke("--cluster", "--local-single-trials", *args)
        self.cli.launch.assert_not_called()


class BudgetReport(unittest.TestCase):
    def test_drift_removes_old_trials_and_does_not_reopen_on_a_target(self):
        def run(elapsed, source="measured"):
            return dict(metrics=dict(selection=source),
                        stored=dict(elapsed_s=elapsed, ranks=[0], predicted_s=5. if source=="measured" else None))
        earlier = [run(8.), run(6., "target"), run(8.1), run(7., "target")]
        self.assertEqual(report._usable(earlier), [])
        self.assertTrue(report._would_pay(earlier))
        self.assertEqual(report._prior(earlier, (0, 1))[0]["worker_samples"], 0)
        earlier.append(run(9.))
        self.assertEqual(report._usable(earlier), [])
        earlier.extend([run(5.), run(5.5, "target")])
        self.assertEqual(report._usable(earlier), earlier[-2:])

    def test_verify_callback_and_first_batch_records(self):
        actual = dict(elapsed_seconds=1., training_seconds=.5, other_seconds=.5)
        times = dict(dispatch_seconds=.125, callback_seconds=.75, return_seconds=.125)
        d = dict(reason="seconds_budget_exceeded", actual=actual, execution=times, selection_seconds=.125)
        plan = dict(local_single_trials=True, candidate_count=2, pruned_candidates=1, completed_candidates=0,
                    probe_steps=8)
        m = dict(**plan, trial_plan=plan, selection="budget", selection_explanation=d,
                 history_write=dict(status="recorded", reason="committed", full_calibration=False),
                 skip_reason=d["reason"], startup=dict(worker_start=.5, worker_end=1., launch_start=.125,
                                                     launcher_end=1.25))
        stored = dict(first_batch=dict(allocations=[7], times_s=[.1]))
        report._check_records(m, stored, 7)
        for obj, key, bad in ((actual, "other_seconds", -.5), (times, "callback_seconds", -.75),
                              (stored, "first_batch", {"invalid":1}), (m, "completed_candidates", -1),
                              (m, "skip_reason", "unrelated"), (m["history_write"], "reason", "failed")):
            with self.subTest(key=key):
                original = obj[key]
                obj[key] = bad
                with self.assertRaises(ValueError):
                    report._check_records(m, stored, 7)
                obj[key] = original

    def test_two_distinct_measurements_set_a_floor(self):
        row = dict(metrics=dict(devices=["cpu"], selection="target"), stored=dict(elapsed_s=7.))
        rows = [row, dict(row, stored=dict(elapsed_s=5.))]
        self.assertEqual(report._prior([row], (1, 0))[0]["worker_floor_seconds"], 0)
        cpu, mps = report._prior(rows, (1, 0))
        self.assertEqual(cpu["worker_floor_seconds"], 7.)
        self.assertEqual(cpu["probe_samples"], 0)
        self.assertEqual(mps["worker_samples"], 0)

    def test_startup_floor_and_actual_are_checked_independently(self):
        check = dict(ranks=[0], elapsed_seconds=.25, projected_seconds=1., uncertainty_seconds=.25,
                     worker_floor_seconds=2., estimated_seconds=3.25, decision="accept")
        goal = dict(limit_seconds=4., checks=[check], startup_seconds=1.)
        detail = dict(reason="selection_target_met", selection_seconds=.5, actual=dict(elapsed_seconds=3.),
                      target=dict(deepcopy(goal), accepted=True, root_cost_seconds=0., actual_seconds=4.5,
                                  within_target=False))
        metrics = dict(startup=dict(launch_start=1., script_start=.5, worker_start=2.25),
                       selection_target=goal, selection_explanation=detail, selection="target")
        def verify():
            report._check_target(metrics, "recent", 4., 1., [dict(elapsed_before_seconds=0., wall_seconds=.25)],
                                 [dict(ranks=[0], projected_seconds=1., uncertainty_seconds=.25)], 2.)
        verify()
        for key, false_value in (("actual_seconds", 3.5), ("within_target", True), ("startup_seconds", .25)):
            with self.subTest(key=key):
                original = detail["target"][key]
                detail["target"][key] = false_value
                with self.assertRaises(ValueError):
                    verify()
                detail["target"][key] = original
        check["estimated_seconds"] = 2.5
        with self.assertRaises(ValueError):
            verify()

    def test_guard_must_charge_the_reserved_device(self):
        checks = [dict(elapsed_seconds=.01, estimated_seconds=None, remaining_candidates=2, decision="run"),
                  dict(elapsed_seconds=.04, estimated_seconds=.20, remaining_candidates=1,
                       decision="estimated_over_budget")]
        candidates = report._prior([], (1, 0))
        candidates[1]["reserve_seconds"] = .20
        m = dict(selection="budget", selection_explanation=dict(selection_seconds=.05),
                 local_budget=dict(history=False, scope="next", candidates=candidates),
                 budget_guard=dict(method="local_candidates", checks=checks))
        trials = [dict(elapsed_before_seconds=.01, wall_seconds=.02)]
        report._guard(m, "reserved", [], (1, 0), .1, trials)
        checks[1]["estimated_seconds"] = .02
        with self.assertRaises(ValueError):
            report._guard(m, "reserved", [], (1, 0), .1, trials)

