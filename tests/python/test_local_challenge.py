"""A single local challenge can meet a target but never rank both devices."""

from contextlib import closing
from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p import _selection_history as history
from forest_p._cluster_membership import ClusterRank, _check_selection

if __package__:
    from . import test_trial_order as fixture
else:
    import test_trial_order as fixture


SQLITE = unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")


class LocalChallengeTests(unittest.TestCase):
    def setUp(self):
        fixture.TrialOrderTests.setUp(self)
        self.policy = replace(self.policy, local_trial_order="challenge", selection_target_seconds=2.)

    choose = fixture.TrialOrderTests.choose

    def test_contract_rejects_missing_target_nonlocal_or_forced_trials(self):
        for invalid in (dict(selection_target_seconds=None), dict(local_single_trials=False),
                        dict(max_probe_fraction=None)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(self.policy, **invalid)
        other = replace(self.policy, local_trial_order="registered")
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=p.contract()) for p in (self.policy, other)])

    def test_requires_exactly_two_eligible_choices_to_probe(self):
        single = self.choose(accelerator_primary=True)
        self.assertEqual((single["source"], single["selected_ranks"]), ("only_device", [0]))
        pool = replace(fixture.POOL, ranks=fixture.POOL.ranks + (ClusterRank(2, 2, 0, "a", "cuda:0"),))
        with patch.object(fixture, "POOL", pool), self.assertRaises(ValueError):
            self.choose(preview=True)

    def check_single(self, row, rank):
        plan = row["plan"]
        self.assertEqual(plan["probe_steps"], 4)
        self.assertEqual(plan["challenge_ranks"], [rank])
        self.assertEqual(plan["completed_candidates"], 1)
        self.assertEqual(row["candidates"], [])
        self.assertFalse(row["cache_written"])
        self.assertFalse(self.policy.cache_dir.exists())
        check, = plan["target"]["checks"]
        self.assertEqual(check["ranks"], [rank])
        return check

    def test_preview_and_short_horizon_only_budget_one_candidate(self):
        # Eight probe steps would exceed the default 5% gain at 100 updates.
        pending = self.choose(preview=True, expected_steps=100)
        self.assertEqual((pending["source"], pending["selected_ranks"]), ("pending", None))
        self.assertEqual(pending["plan"]["probe_steps"], 4)
        self.assertEqual(pending["plan"]["challenge_ranks"], [1])
        self.assertEqual(list(self.root.iterdir()), [])
        row = self.choose(["cpu"], expected_steps=100)
        self.assertEqual((row["source"], row["selected_ranks"]), ("target", [1]))
        self.assertEqual(self.check_single(row, 1)["decision"], "accept")
        # No complete cache is produced, so a future launch cannot amortize this trial.
        short = self.choose(expected_steps=50, expected_runs=20)
        self.assertEqual((short["source"], short["plan"]["effective_runs"]), ("budget", 1))

    def test_miss_falls_back_without_measuring_the_second_device(self):
        row = self.choose(["cpu"], selection_target_seconds=1.)
        self.assertEqual((row["source"], row["selected_ranks"]), ("budget", [0]))
        self.assertEqual(row["reason"], "challenge_target_missed")
        self.assertEqual(self.check_single(row, 1)["decision"], "continue")
        self.assertFalse(row["explanation"]["target"]["accepted"])
        self.assertIsNone(row["explanation"]["vs_fallback"])

    def test_cpu_hint_switches_the_challenger_and_the_retained_device(self):
        miss = self.choose(["mps"], local_fallback="cpu")
        self.assertEqual((miss["source"], miss["selected_ranks"]), ("budget", [1]))
        self.assertEqual(miss["reason"], "challenge_target_missed")
        self.check_single(miss, 0)
        win = self.choose(["mps"], local_fallback="cpu", selection_target_seconds=10., probe_budget_seconds=None)
        self.assertEqual((win["source"], win["selected_ranks"]), ("target", [0]))
        self.assertEqual(win["explanation"]["fallback_ranks"], [1])
        self.assertEqual(self.check_single(win, 0)["decision"], "accept")

    def test_expired_budget_overrides_even_an_affordable_challenger(self):
        zero = self.choose(probe_budget_seconds=0., local_fallback="cpu")
        self.assertEqual((zero["source"], zero["selected_ranks"]), ("budget", [1]))
        for limit in (.015, .020):
            with self.subTest(limit=limit):
                row = self.choose(["cpu"], probe_budget_seconds=limit)
                self.assertEqual((row["source"], row["selected_ranks"]), ("budget", [0]))
                self.assertEqual(row["reason"], "seconds_budget_exhausted")
                self.assertEqual(self.check_single(row, 1)["decision"], "over_budget")
                self.assertAlmostEqual(row["plan"]["overrun_seconds"], .02 - limit)

    def test_guard_reserves_only_the_other_device(self):
        opts = dict(guard_probe_budget=True, local_probe_reserves=(("mps", .20), ("cpu", .02)),
                    probe_budget_seconds=.05)
        cheap = self.choose(["cpu"], **opts)
        self.assertEqual(cheap["source"], "target")
        check, = cheap["plan"]["budget_guard"]["checks"]
        self.assertEqual(check["remaining_candidates"], 1)
        self.assertAlmostEqual(check["estimated_seconds"], .02)
        costly = self.choose(local_fallback="cpu", **opts)
        self.assertEqual((costly["source"], costly["selected_ranks"]), ("budget", [1]))
        self.assertEqual(costly["reason"], "estimated_probe_over_budget")
        denied, = costly["plan"]["budget_guard"]["checks"]
        self.assertAlmostEqual(denied["estimated_seconds"], .20)
        self.assertFalse(costly["plan"]["target"]["checks"])

    def test_load_change_after_a_promising_probe_vetoes_acceptance(self):
        samples = [dict(status=s, hosts=[dict(status=s)]) for s in ("clear", "busy")]
        with patch.object(devices, "observe_load", side_effect=samples) as observe:
            row = self.choose(["cpu"], check_cpu_load=True)
        self.assertEqual([call.args[-1] for call in observe.call_args_list], ["start", "after_probe"])
        self.assertEqual((row["source"], row["selected_ranks"]), ("load", [0]))
        self.assertNotIn("history_key", row)
        self.assertFalse(row["explanation"]["target"]["accepted"])
        self.assertEqual(self.check_single(row, 1)["decision"], "load")

    def test_complete_registered_cache_has_priority_over_a_new_challenge(self):
        original = self.choose(["mps", "cpu"], local_trial_order="registered", selection_target_seconds=None)
        self.assertTrue(original["cache_written"])
        hit = self.choose(local_fallback="mps", selection_target_seconds=.1)
        self.assertEqual((hit["source"], hit["selected_ranks"]), ("cache", [1]))
        self.assertEqual(hit["history_key"], original["history_key"])
        self.assertEqual(hit["candidates"], original["candidates"])
        self.assertFalse(hit["cache_written"])

    @SQLITE
    def test_registered_history_only_prices_the_actual_challenger(self):
        baseline = dict(local_trial_order="registered", selection_target_seconds=None, cache_dir=None)
        seed = self.choose(["mps", "cpu"], **baseline)
        receipt = devices.record_result(replace(self.policy, **baseline), seed, 0., finished=1.54)
        self.assertTrue(receipt["full_calibration"])
        opts = dict(local_budget_history=True, guard_probe_budget=True, probe_budget_seconds=.05)
        allowed = self.choose(["cpu"], **opts)
        self.assertEqual(allowed["source"], "target")
        cpu, = allowed["plan"]["local_budget"]["candidates"]
        self.assertEqual((cpu["ranks"], cpu["probe_samples"]), ([1], 1))
        self.assertAlmostEqual(cpu["reserve_seconds"], .016)
        denied = self.choose(local_fallback="cpu", **opts)
        self.assertEqual(denied["reason"], "estimated_probe_over_budget")
        mps, = denied["plan"]["local_budget"]["candidates"]
        self.assertEqual((mps["ranks"], mps["probe_samples"]), ([0], 1))
        self.assertAlmostEqual(mps["reserve_seconds"], .195)

    @SQLITE
    def test_prior_target_misses_can_raise_the_floor_but_not_win_a_vote(self):
        for _ in range(2):
            win = self.choose(["cpu"])
            self.assertEqual(win["source"], "target")
            self.assertEqual(devices.record_result(self.policy, win, 0., finished=2.5)["status"], "recorded")
        miss = self.choose(["cpu"], local_budget_history=True)
        self.assertEqual((miss["source"], miss["selected_ranks"]), ("budget", [0]))
        self.assertEqual(miss["reason"], "challenge_target_missed")
        self.assertFalse(miss["history"]["observations"])
        check = self.check_single(miss, 1)
        self.assertAlmostEqual(check["estimated_seconds"], 2.52)

    @SQLITE
    def test_registered_controls_choose_fallback_before_challenger(self):
        for _ in range(2):
            for device, elapsed in (("mps", 6.), ("cpu", 2.)):
                policy = replace(self.policy, fixed_devices=(device,), local_trial_order="registered",
                                 selection_target_seconds=None)
                row = self.choose(fixed_devices=(device,), local_trial_order="registered",
                                  selection_target_seconds=None)
                self.assertEqual(devices.record_result(policy, row, 0., finished=elapsed)["status"], "recorded")
        attempt = self.choose(["mps"], local_fallback="auto")
        self.assertEqual(attempt["history_key"], row["history_key"])
        self.assertEqual((attempt["source"], attempt["selected_ranks"]), ("budget", [1]))
        self.assertEqual(attempt["plan"]["local_fallback"]["reason"], "manual_controls")
        self.check_single(attempt, 0)

    @SQLITE
    def test_failed_challenges_do_not_elect_or_calibrate_the_fallback(self):
        import sqlite3

        self.policy = replace(self.policy, selection_target_seconds=1.)
        for _ in range(3):
            miss = self.choose(["cpu"])
            receipt = devices.record_result(self.policy, miss, 0., finished=6.)
            self.assertEqual(receipt["status"], "recorded")
            self.assertFalse(receipt["full_calibration"])
        with closing(history._connect(sqlite3, self.policy.history_dir, write=False)) as db:
            rows = db.execute("SELECT source, predicted, calibration FROM launches").fetchall()
        self.assertEqual(rows, [("fallback", None, None)] * 3)
        peek = self.choose(preview=True, local_trial_order="registered", selection_target_seconds=None)
        self.assertEqual(peek["history_key"], miss["history_key"])
        self.assertFalse(peek["history"]["observations"])
        self.assertIsNone(peek["history"]["recommended_ranks"])
