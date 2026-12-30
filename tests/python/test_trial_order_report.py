"""Verify the CLI, projection accounting and tamper detection without accelerator imports."""
from contextlib import redirect_stderr
from io import StringIO
import json
import unittest

from benchmarks import compare_trial_order as report
if __package__:
    from . import test_transformer_history_cli as cli
else:
    import test_transformer_history_cli as cli


class OrderCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_explicit_order_and_result(self):
        target = dict(limit_seconds=2., checks=[dict(decision="accept")])
        self.selection.update(source="target", reason="selection_target_met",
                              plan=dict(target=target, candidate_count=2, local_trial_order="cpu_first"),
                              explanation=dict(target=dict(target, accepted=True)))
        output = json.loads(self.invoke("--cluster", "--local-single-trials", "--local-trial-order", "cpu_first",
                                        "--selection-target-seconds", "2"))
        options = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(options["inline_single"] and options["local_single_trials"])
        self.assertTrue(options["explain_selection"])
        self.assertEqual(options["selection_target_seconds"], 2.)
        self.assertEqual(options["local_trial_order"], output["trial_plan"]["local_trial_order"])
        self.assertEqual(output["selection_target"], target)
        self.assertEqual(output["selection_reason"], "selection_target_met")

    def test_requires_local_and_realistic_limit(self):
        for args in (("--local-trial-order", "cpu_first"), ("--selection-target-seconds", "1"),
                     ("--local-single-trials", "--selection-target-seconds", "nan"),
                     ("--local-single-trials", "--selection-target-seconds", "0"),
                     ("--local-single-trials", "--selection-target-seconds", "inf")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke("--cluster", *args)
        self.cli.launch.assert_not_called()

    def test_gpt_preview_uses_its_own_identity(self):
        from unittest.mock import patch
        with patch("forest_p.cluster.preview_devices", return_value={"preview": True}), \
                patch.dict("sys.modules", {"transformers": None}):
            self.invoke("--model", "gpt2", "--cluster", "--preview-devices", "--local-single-trials")
        self.assertIn("gpt2-cyclic", self.cli.AutoDevices.call_args.kwargs["workload"])
        job = self.cli.TrainingJob.call_args.kwargs
        self.assertEqual((job["batch_size"], job["normalization"]), (16, "tokens"))


class OrderAccounting(unittest.TestCase):
    def test_cold_and_steady_projection(self):
        row = dict(ranks=[1], execution="inline", wall_seconds=1.5, modeled_seconds=1.25,
                   step_seconds=[.5, .125, .25, .0625])
        score = report._score(row, 9)
        self.assertEqual(score["setup_seconds"], .3125)
        self.assertEqual(score["training_seconds"], 1.5)
        self.assertEqual(score["uncertainty_seconds"], .5)
        row["wall_seconds"] = .1
        with self.assertRaises(ValueError):
            report._score(row, 9)

    def test_guard_cannot_hide_skipped_trial(self):
        checks = [dict(elapsed_seconds=.01, estimated_seconds=None, remaining_candidates=2, decision="run"),
                  dict(elapsed_seconds=.22, estimated_seconds=.2, remaining_candidates=1,
                       decision="estimated_over_budget")]
        data = dict(budget_guard=dict(method="fastest_completed", checks=checks))
        trials = [dict(wall_seconds=.2, elapsed_before_seconds=.01)]
        report._verify_guard(data, trials, .3)
        checks[1]["decision"] = "exhausted"
        with self.assertRaises(ValueError):
            report._verify_guard(data, trials, .3)

    def test_target_clock_includes_uncertainty_and_elapsed(self):
        sample = dict(projected_seconds=1., uncertainty_seconds=.25)
        check = dict(sample, elapsed_seconds=.25, ranks=[1], decision="accept", estimated_seconds=1.5)
        target = dict(limit_seconds=2., checks=[check])
        detail = dict(selection_seconds=.5, reason="selection_target_met", actual=dict(elapsed_seconds=1.75),
                      target=dict(target, accepted=True, root_cost_seconds=0., within_target=False, actual_seconds=2.25))
        m = dict(selection_explanation=detail, selection_target=target, selection="target")
        trials = [dict(wall_seconds=.2, elapsed_before_seconds=.01)]
        report._verify_target(m, [sample], trials)
        detail["target"]["within_target"] = True
        with self.assertRaises(ValueError):
            report._verify_target(m, [sample], trials)
        detail["target"]["within_target"] = False
        check["estimated_seconds"] = 1.25
        with self.assertRaises(ValueError):
            report._verify_target(m, [sample], trials)

