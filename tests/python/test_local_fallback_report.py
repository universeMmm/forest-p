"""Keep the budget fallback CLI and offline control replay independent of PyTorch."""
from contextlib import redirect_stderr
from io import StringIO
import json
import unittest

from benchmarks import compare_local_fallback as report
if __package__:
    from . import test_transformer_history_cli as cli
else:
    import test_transformer_history_cli as cli


class FallbackCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_reports_fallback_and_challenger(self):
        prior = dict(default_ranks=[0], selected_ranks=[1], reason="device_hint")
        self.selection.update(source="budget", reason="challenge_target_missed",
                              plan=dict(local_fallback=prior, challenge_ranks=[0], local_single_trials=True))
        row = json.loads(self.invoke("--cluster", "--local-single-trials", "--local-fallback", "cpu",
                                     "--local-trial-order", "challenge", "--selection-target-seconds", "1"))
        options = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual((options["local_fallback"], options["local_trial_order"]), ("cpu", "challenge"))
        self.assertEqual(row["selection_reason"], "challenge_target_missed")
        self.assertEqual((row["local_fallback"], row["challenge_ranks"]), (prior, [0]))

    def test_rejects_incomplete_challenge_or_unscoped_hint(self):
        local = ("--cluster", "--local-single-trials")
        challenge = (*local, "--local-trial-order", "challenge")
        for args in (("--local-fallback", "cpu"), ("--cluster", "--local-fallback", "auto"),
                     (*local, "--local-fallback", "cuda:-1"), challenge,
                     (*challenge, "--selection-target-seconds", "1", "--calibrate")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*args)
        self.cli.launch.assert_not_called()


class ControlReplay(unittest.TestCase):
    @staticmethod
    def records(a, b, c, d):
        return [dict(stored=dict(ranks=[rank], elapsed_s=t)) for rank, t in ((0, a), (1, b), (1, c), (0, d))]

    def test_endpoint_overlap_blocks_reuse(self):
        sample = self.records(5, 1, 2, 2)
        result = report._expected("reuse", sample)
        self.assertEqual((result["reason"], result["selected_ranks"]), ("uncertain_controls", [0]))
        self.assertEqual(result["saving_seconds"], 0.)

    def test_prior_and_history_are_separate_treatments(self):
        sample = self.records(2, 1, 1, 2)
        self.assertEqual(report._expected("reuse", sample)["selected_ranks"], [1])
        self.assertEqual(report._expected("challenge", sample)["selected_ranks"], [0])
        sample = self.records(1, 2, 2, 1)
        self.assertEqual(report._expected("reuse", sample)["selected_ranks"], [0])
        self.assertEqual(report._expected("hint", sample)["selected_ranks"], [1])
        with self.assertRaises(ValueError):
            report._expected("reuse", sample[:-1])

    def test_two_disjoint_pairs_per_horizon(self):
        blocks = list(report._blocks())
        self.assertEqual(len({row[2] for row in blocks}), len(blocks))
        for task in report.TASKS:
            orders = [arms for model, steps, _, arms in blocks if (model, steps) == task]
            self.assertEqual(set(orders[:2]), {report.MANUAL, report.MANUAL[::-1]})
            self.assertGreaterEqual(len(orders[2:]), 2)
            for order in orders[2:]:
                self.assertCountEqual(order, report.ARMS)
