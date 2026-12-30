"""Check local budget decisions against complete ranges of recent manual controls."""

from contextlib import closing, redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
import unittest
from unittest.mock import patch

from forest_p import _device_selection as selection, _selection_history as history
from forest_p._cluster_membership import ClusterRank, _check_selection

if __package__:
    from . import test_local_fallback as local, test_transformer_history_cli as cli, test_trial_order as trials
else:
    import test_local_fallback as local
    import test_transformer_history_cli as cli
    import test_trial_order as trials


class IntervalPolicyTests(unittest.TestCase):
    setUp = local.LocalFallbackTests.setUp
    choose = trials.TrialOrderTests.choose
    check_budget = local.LocalFallbackTests.check_budget

    def test_interval_is_distinct_from_auto_and_requires_local_trials(self):
        interval = replace(self.policy, local_fallback="interval")
        auto = replace(self.policy, local_fallback="auto")
        self.assertEqual(interval.contract()["local_fallback"], "interval")
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=p.contract()) for p in (interval, auto)])
        with self.assertRaisesRegex(ValueError, "local_fallback"):
            replace(interval, local_single_trials=False)
        for preview in (True, False):
            row = self.choose(preview=preview, local_fallback="interval", history_dir=None)
            self.check_budget(row, 0, "insufficient_controls")
        self.assertFalse(list(self.root.iterdir()))


@unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
class IntervalHistoryTests(unittest.TestCase):
    setUp = local.LocalFallbackTests.setUp
    choose = trials.TrialOrderTests.choose
    manual = local.LocalFallbackTests.manual
    controls = local.LocalFallbackTests.controls
    check_budget = local.LocalFallbackTests.check_budget

    def interval(self, rank, reason, **options):
        row = self.choose(local_fallback="interval", **options)
        self.check_budget(row, rank, reason)
        return row

    @staticmethod
    def ranges(row):
        controls = row["plan"]["local_fallback"]["controls"]
        return {item["ranks"][0]: (item["runs"], item["min_seconds"], item["max_seconds"])
                for item in controls}

    def test_preview_and_launch_share_history_and_report_raw_seconds(self):
        self.controls(mps=(12., 10.), cpu=(3., 6.))
        legacy = self.choose()
        self.assertEqual(legacy["selected_ranks"], [0])
        preview = self.interval(1, "separated_controls", preview=True)
        self.assertFalse(preview["estimate"]["would_probe"])
        self.assertEqual(preview["fallback_ranks"], [1])
        self.assertEqual(self.ranges(preview), {0: (2, 10., 12.), 1: (2, 3., 6.)})
        launched = self.interval(1, "separated_controls")
        self.assertEqual(launched["explanation"]["fallback_ranks"], [1])
        self.assertEqual(launched["plan"]["local_fallback"], preview["plan"]["local_fallback"])
        for row in (preview, launched, self.choose(local_fallback="auto"), self.choose(fixed_devices=("cpu",))):
            self.assertEqual(row["history_key"], legacy["history_key"])

    def test_slowest_candidate_and_fastest_opponent_each_expire_after_five_controls(self):
        # A third observation on both sides would enable ordinary history voting.
        # Keep the opposite side at two while each device's window advances.
        for name, values, other, other_time, rank in (
                ("cpu", (7., 1., 2., 2., 2., 1.5), "mps", 6., 1),
                ("mps", (1., 5., 6., 5., 5., 5.), "cpu", 2., 0)):
            with self.subTest(device=name):
                self.policy = replace(self.policy, workload=name)
                for _ in range(2):
                    self.manual(other, other_time)
                for elapsed in values[:5]:
                    self.manual(name, elapsed)
                self.check_budget(self.choose(local_fallback="auto"), 1, "manual_controls")
                before = self.interval(0, "uncertain_controls")
                self.assertEqual(self.ranges(before)[rank], (5, min(values[:5]), max(values[:5])))
                self.manual(name, values[-1])
                after = self.interval(1, "separated_controls")
                self.assertEqual(self.ranges(after)[rank], (5, min(values[1:]), max(values[1:])))

    def test_margin_uses_fastest_opponent_plus_root_and_is_strict(self):
        self.policy = replace(self.policy, root_costs_seconds=(4.,))
        self.controls(mps=(8., 14.), cpu=(1., 6.5))
        # 8 - 6.5 = 1.5 is exactly 12.5% of 8 + 4.
        tied = self.interval(0, "uncertain_controls", min_gain=.125)["plan"]["local_fallback"]
        self.assertEqual((tied["saving_seconds"], tied["required_seconds"]), (1.5, 1.5))
        self.interval(0, "uncertain_controls", min_gain=.15)
        winner = self.interval(1, "separated_controls", min_gain=.10)
        self.assertEqual(self.ranges(winner), {0: (2, 8., 14.), 1: (2, 1., 6.5)})
        # The original policy keeps its independent dispersion test.
        self.check_budget(self.choose(local_fallback="auto", min_gain=.1), 0, "uncertain_controls")

    def test_touching_ranges_are_insufficient_even_at_zero_minimum_gain(self):
        self.controls(mps=(4., 6.), cpu=(2., 4.))
        self.interval(0, "uncertain_controls", min_gain=0.)

    def test_all_eligible_opponents_must_have_two_controls_and_clear_the_margin(self):
        pool = replace(trials.POOL, ranks=trials.POOL.ranks + (ClusterRank(2, 2, 0, "a", "cuda:0"),))
        with patch.object(trials, "POOL", pool):
            self.controls()
            self.manual("cuda:0", 2.125)
            self.interval(0, "insufficient_controls")
            self.manual("cuda:0", 4.)
            close = self.interval(0, "uncertain_controls", min_gain=.05)
            self.assertEqual(close["plan"]["local_fallback"]["competing_ranks"], [2])
            self.interval(1, "separated_controls", min_gain=0.)

    def test_only_manual_runs_at_the_projected_length_supply_ranges(self):
        self.controls(mps=(6.,), cpu=(2.,))
        key = self.choose()["history_key"]
        for rank, seconds in ((0, 6.), (1, 2.)):
            for source in ("cache", "target", "fallback"):
                self.assertTrue(history.record(self.policy.history_dir, key, 512, [rank],
                                               source=source, elapsed_seconds=seconds))
            for _ in range(2):
                self.assertTrue(history.record(self.policy.history_dir, key, 256, [rank],
                                               source="manual", elapsed_seconds=seconds / 2))
        long = self.interval(0, "insufficient_controls")
        self.assertEqual(self.ranges(long), {0: (1, 6., 6.), 1: (1, 2., 2.)})
        short = self.interval(1, "separated_controls", expected_steps=256)
        self.assertEqual(self.ranges(short), {0: (2, 3., 3.), 1: (2, 1., 1.)})
        unseen = self.interval(0, "insufficient_controls", expected_steps=128)
        self.assertEqual(self.ranges(unseen), {})
        self.interval(0, "insufficient_controls", local_trial_order="cpu_first")

    def test_controls_must_have_started_inside_the_age_window(self):
        with patch.object(history.time, "time", return_value=1000.):
            self.controls(mps=(6.,), cpu=(2.,))
        with patch.object(history.time, "time", return_value=1005.):
            self.controls(mps=(6.,), cpu=(2.,))
        # At 1006 both commits are current, but the first MPS run began at 994.
        with patch.object(history.time, "time", return_value=1006.):
            row = self.interval(0, "insufficient_controls", max_age_seconds=10.)
            self.assertEqual(self.ranges(row), {0: (1, 6., 6.), 1: (2, 2., 2.)})
        with patch.object(history.time, "time", return_value=1016.):
            expired = self.interval(0, "insufficient_controls", max_age_seconds=10.)
            self.assertEqual(self.ranges(expired), {})

    def test_fixed_device_cache_strict_policy_and_independent_votes_keep_priority(self):
        self.policy = replace(self.policy, cache_dir=self.root / "cache")
        seed = self.choose(["mps", "cpu"], probe_budget_seconds=1., mps=trials.CPU, cpu=trials.MPS)
        self.assertTrue(seed["cache_written"])
        self.controls()
        opts = dict(local_fallback="interval")
        fixed = self.choose(fixed_devices=("mps",), **opts)
        self.assertEqual((fixed["source"], fixed["selected_ranks"]), ("manual", [0]))
        cached = self.choose(**opts)
        self.assertEqual((cached["source"], cached["selected_ranks"]), ("cache", [0]))
        for extra in (dict(require_calibration_agreement=True), dict(max_probe_fraction=None)):
            row = self.choose(cache_dir=None, **opts, **extra)
            self.assertEqual((row["source"], row["selected_ranks"]), ("budget", [0]))
        self.controls(mps=(6.,), cpu=(2.,))
        voted = self.choose(**opts)
        self.assertEqual((voted["source"], voted["selected_ranks"]), ("history", [1]))

    def test_affordable_challenge_can_win_but_expired_comparison_keeps_the_interval_choice(self):
        self.controls()
        opts = dict(local_fallback="interval")
        win = self.choose(["mps"], local_trial_order="challenge", probe_budget_seconds=1.,
                          selection_target_seconds=10., **opts)
        self.assertEqual((win["source"], win["selected_ranks"]), ("target", [0]))
        self.assertEqual(win["explanation"]["fallback_ranks"], [1])
        expired = self.choose(["mps"], probe_budget_seconds=.1, **opts)
        self.check_budget(expired, 1, "separated_controls")
        self.assertEqual(expired["reason"], "seconds_budget_exhausted")

    def test_repeated_fallback_results_neither_vote_nor_change_the_ranges(self):
        import sqlite3

        self.controls()
        policy = replace(self.policy, local_fallback="interval")
        for _ in range(3):
            row = self.interval(1, "separated_controls")
            receipt = selection.record_result(policy, row, 0., finished=1.)
            self.assertEqual(receipt["status"], "recorded")
            self.assertFalse(receipt["full_calibration"])
        with closing(history._connect(sqlite3, policy.history_dir, write=False)) as db:
            saved = db.execute("SELECT source, COUNT(*) FROM launches WHERE digest=? GROUP BY source",
                               (row["history_key"],)).fetchall()
        self.assertEqual(dict(saved), {"manual": 4, "fallback": 3})
        again = self.interval(1, "separated_controls")
        self.assertEqual(self.ranges(again), {0: (2, 6., 6.1), 1: (2, 2., 2.1)})
        self.assertEqual([r["runs"] for r in again["history"]["observations"]], [2, 2])
        self.assertIsNone(again["history"]["recommended_ranks"])


class IntervalCLITests(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_interval_is_forwarded_and_the_decision_is_reported(self):
        proof = dict(requested="interval", reason="separated_controls", selected_ranks=[1], default_ranks=[0],
                     controls=[dict(ranks=[1], runs=2, min_seconds=2., max_seconds=2.1)])
        self.selection = dict(source="budget", reason="seconds_budget_exceeded", plan=dict(local_fallback=proof))
        out = json.loads(self.invoke("--cluster", "--local-single-trials", "--local-fallback", "interval",
                                     "--probe-budget-seconds", "0", "--history-dir", "history"))
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs["local_fallback"], "interval")
        self.assertEqual(out["selection"], "budget")
        self.assertEqual(out["local_fallback"], proof)

    def test_cli_keeps_interval_scoped_to_local_trials(self):
        for arguments in ((), ("--cluster",)):
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*arguments, "--local-fallback", "interval")
        self.cli.launch.assert_not_called()
