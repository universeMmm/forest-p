"""A selection target is separate from both a probe budget and an actual deadline."""
from contextlib import closing, redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p import _selection_history as history
from forest_p._cluster_membership import _check_selection

if __package__:
    from . import test_trial_order as fixture
    from . import test_transformer_history_cli as cli
else:
    import test_trial_order as fixture
    import test_transformer_history_cli as cli


SQLITE = unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")


class ChallengeTargetTests(unittest.TestCase):
    choose = fixture.TrialOrderTests.choose

    def setUp(self):
        fixture.TrialOrderTests.setUp(self)
        self.policy = replace(self.policy, local_trial_order="challenge", selection_target_seconds=2.,
                              guard_challenge_target=True)

    def check_skip(self, row, reason, rank=0):
        self.assertEqual((row["source"], row["reason"], row["selected_ranks"]), ("budget", reason, [rank]))
        self.assertFalse(row["cache_written"])
        self.assertEqual(row["candidates"], [])
        plan = row["plan"]
        self.assertEqual((plan["probe_timing"], plan["completed_candidates"], plan["overrun_seconds"]), ([], 0, 0.))
        self.assertEqual(plan["target"]["checks"], [])
        check = plan["target"]["precheck"]
        self.assertEqual((check["decision"], check["ranks"]), (reason, [1-rank]))
        if not row.get("preview"):
            self.assertEqual(row["explanation"]["target"], dict(plan["target"], accepted=False))
        return check

    def test_contract_requires_opt_in_and_challenge(self):
        for bad in ("yes", 1, None, []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.policy, guard_challenge_target=bad)
        with self.assertRaises(ValueError):
            replace(self.policy, local_trial_order="cpu_first")
        plain = replace(self.policy, guard_challenge_target=False)
        self.assertNotIn("guard_challenge_target", plain.contract())
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=p.contract()) for p in (self.policy, plain)])

    def test_preview_and_launch_skip_even_without_probe_cap(self):
        for cap in (None, 1.):
            for startup in (2., 2.25):
                opts = dict(target_start_time=-startup, probe_budget_seconds=cap)
                before = self.choose(preview=True, **opts)
                self.assertFalse(before["estimate"]["would_probe"])
                row = self.choose(**opts)
                for sample in (before, row):
                    guard = self.check_skip(sample, "challenge_target_exhausted")
                    self.assertEqual(guard["remaining_seconds"], 2.-startup)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_explicit_root_cost_charged_once_to_both_branches(self):
        opts = dict(root_costs_seconds=(.5,), probe_budget_seconds=None)
        skipped = self.choose(target_start_time=-1.5, **opts)
        guard = self.check_skip(skipped, "challenge_target_exhausted")
        self.assertEqual((guard["root_cost_seconds"], guard["remaining_seconds"]), (.5, 0.))
        accepted = self.choose(["cpu"], expected_steps=100, target_start_time=-1., **opts)
        self.assertEqual(accepted["source"], "target")
        target = accepted["plan"]["target"]
        self.assertEqual(target["precheck"]["remaining_seconds"], .5)
        self.assertAlmostEqual(target["checks"][0]["estimated_seconds"], 1.+.02+.5+.002+.005+99*.003)

    def test_only_charge_larger_reserve_for_actual_challenger(self):
        opts = dict(guard_probe_budget=True, local_probe_reserves=(("cpu", .125), ("mps", .5)),
                    probe_cost_seconds=.25, target_start_time=-1.75)
        row = self.choose(["cpu"], **opts)
        check = row["plan"]["target"]["precheck"]
        self.assertEqual((check["decision"], check["reserve_seconds"]), ("run", .25))
        self.assertEqual(row["reason"], "challenge_target_missed")
        skipped = self.choose(local_fallback="cpu", **opts)
        guard = self.check_skip(skipped, "challenge_probe_over_target", rank=1)
        self.assertEqual(guard["reserve_seconds"], .5)
        self.assertEqual(skipped["plan"]["budget_guard"]["checks"], [])

    def test_probe_tolerance_does_not_extend_target(self):
        opts = dict(probe_budget_seconds=.125, guard_probe_budget=True,
                    probe_forecast_tolerance_seconds=.125, local_probe_reserves=(("cpu", .25),))
        row = self.choose(target_start_time=-1.8, **opts)
        self.check_skip(row, "challenge_probe_over_target")
        self.assertEqual(self.choose(["cpu"], **opts)["source"], "target")

    def test_target_alone_can_use_local_reserves(self):
        opts = dict(probe_budget_seconds=None, local_probe_reserves=(("cpu", .25),))
        skipped = self.choose(target_start_time=-1.8, **opts)
        self.assertNotIn("budget_guard", skipped["plan"])
        self.check_skip(skipped, "challenge_probe_over_target")
        self.assertEqual(self.choose(["cpu"], **opts)["source"], "target")
        with self.assertRaises(ValueError):
            replace(self.policy, guard_challenge_target=False, **opts)

    def test_precedence_of_existing_budget_manual_load_and_cache(self):
        opts = dict(target_start_time=-3.)
        zero = self.choose(probe_budget_seconds=0., **opts)
        self.assertEqual(zero["reason"], "seconds_budget_exceeded")
        short = self.choose(expected_steps=8, **opts)
        self.assertEqual(short["reason"], "probe_budget_exceeded")
        manual = self.choose(fixed_devices=("cpu",), **opts)
        self.assertEqual(manual["source"], "manual")
        with patch.object(devices, "observe_load", return_value=dict(status="busy", hosts=[dict(status="busy")])):
            busy = self.choose(check_cpu_load=True, **opts)
        self.assertEqual(busy["source"], "load")
        measured = self.choose(["mps", "cpu"], local_trial_order="registered", guard_challenge_target=False,
                               selection_target_seconds=None)
        self.assertTrue(measured["cache_written"])
        hit = self.choose(**opts)
        self.assertEqual(hit["source"], "cache")
        for sample in (zero, short, busy, hit, manual):
            self.assertNotIn("precheck", sample["plan"]["target"])

    def test_challenge_preview_never_amortizes_unwritten_cache(self):
        opts = dict(expected_runs=42, saving_per_run_seconds=.1, probe_cost_seconds=.2)
        preview = self.choose(preview=True, **opts)
        self.assertEqual(preview["reason"], "estimated_cost_exceeds_savings")
        self.assertEqual(preview["estimate"]["effective_runs"], 1)
        self.assertFalse(preview["estimate"]["cache_reuse_assumed"])
        self.assertFalse(preview["estimate"]["pays_off"])
        self.assertAlmostEqual(preview["estimate"]["net_saving_seconds"], -.1)
        self.assertEqual(self.choose(**opts)["reason"], preview["reason"])

    def test_old_rule_and_variable_schedule(self):
        old = self.choose(["cpu"], guard_challenge_target=False, target_start_time=-2.)
        self.assertNotIn("precheck", old["plan"]["target"])
        self.assertEqual(old["reason"], "challenge_target_missed")
        opts = dict(step_cycle=(4, 4, 4, 12), target_start_time=-2.)
        row = self.choose(**opts)
        self.check_skip(row, "challenge_target_exhausted")
        self.assertEqual(row["plan"]["step_cycle"]["indices"], [0, 1, 3, 7])
        missing = self.choose(step_cycle=(1, 2, 3, 4, 5), target_start_time=-3.)
        self.assertEqual(missing["reason"], "incomplete_step_coverage")

    @SQLITE
    def test_worker_floor_needs_two_warm_controls_and_is_scoped_to_rank(self):
        for elapsed in (2.25, 2.5):
            sample = self.choose(["cpu"], local_budget_history=True)
            self.assertEqual(sample["source"], "target")
            self.assertEqual(devices.record_result(self.policy, sample, 0., finished=elapsed)["status"], "recorded")
        skip = self.choose(local_budget_history=True)
        check = self.check_skip(skip, "challenge_worker_over_target")
        self.assertEqual(check["worker_floor_seconds"], 2.5)
        other = self.choose(["mps"], local_budget_history=True, local_fallback="cpu")
        self.assertEqual(other["plan"]["target"]["precheck"]["worker_floor_seconds"], 0.)
        self.assertNotIn("precheck", self.choose(["cpu"], local_budget_history=True,
                                                  guard_challenge_target=False)["plan"]["target"])
        self.assertEqual(self.choose(["cpu"], local_budget_history=True, expected_steps=256)["source"], "target")

    @SQLITE
    def test_skipped_result_never_votes_or_writes_profiles_and_failure_still_vetoes(self):
        policy = replace(self.policy, target_start_time=-3.)
        for error in (None, None, None, OSError("private message")):
            row = self.choose(target_start_time=-3.)
            self.check_skip(row, "challenge_target_exhausted")
            self.assertFalse(row["history"]["observations"])
            receipt = devices.record_result(policy, row, 0., error, finished=.2)
            self.assertEqual((receipt["status"], receipt["full_calibration"]), ("recorded", False))
        self.assertTrue(self.choose(target_start_time=-3.)["history"]["invalidate"])
        import sqlite3
        with closing(history._connect(sqlite3, policy.history_dir, write=False)) as db:
            rows = db.execute("SELECT source,calibration,predicted,first_batch FROM launches").fetchall()
        self.assertEqual(rows, [("fallback", None, None, None)] * 4)


class ChallengeCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_precheck_is_explicit_in_output(self):
        target = dict(checks=[], limit_seconds=2., precheck=dict(decision="challenge_target_exhausted"))
        self.selection.update(source="budget", reason="challenge_target_exhausted", plan=dict(target=target))
        row = json.loads(self.invoke("--cluster", "--local-single-trials", "--local-trial-order", "challenge",
                                     "--selection-target-seconds", "2", "--guard-challenge-target"))
        self.assertTrue(self.cli.AutoDevices.call_args.kwargs["guard_challenge_target"])
        self.assertEqual(row["selection_target"], target)

    def test_requires_challenge(self):
        for prefix in ((), ("--cluster",), ("--cluster", "--local-single-trials", "--selection-target-seconds", "2")):
            with self.subTest(prefix=prefix), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*prefix, "--guard-challenge-target")
        self.cli.launch.assert_not_called()
