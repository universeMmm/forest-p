"""Budget fallback is separate from manual selection, trial ranking and history votes."""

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


class LocalFallbackTests(unittest.TestCase):
    def setUp(self):
        fixture.TrialOrderTests.setUp(self)
        self.policy = replace(self.policy, probe_budget_seconds=0., cache_dir=None)

    choose = fixture.TrialOrderTests.choose

    def manual(self, device, seconds, *, error=None):
        policy = replace(self.policy, fixed_devices=(device,))
        decision = self.choose(fixed_devices=(device,))
        self.assertEqual(decision["source"], "manual")
        receipt = devices.record_result(policy, decision, 0., error, finished=seconds)
        self.assertEqual(receipt["status"], "recorded")
        return decision["history_key"]

    def controls(self, *, mps=(6., 6.1), cpu=(2., 2.1)):
        for a, b in zip(mps, cpu, strict=True):
            self.assertEqual(self.manual("mps", a), self.manual("cpu", b))

    def check_budget(self, row, selected, reason=None):
        self.assertEqual((row["source"], row["action"], row["selected_ranks"]), ("budget", "direct", [selected]))
        self.assertEqual(row["candidates"], [])
        self.assertFalse(row["cache_written"])
        info = row["plan"]["local_fallback"]
        self.assertEqual((info["default_ranks"], info["selected_ranks"]), ([0], [selected]))
        self.assertTrue(info["reason"])
        if reason:
            self.assertEqual(info["reason"], reason)

    def test_contract_rejects_invalid_names_and_nonlocal_scopes(self):
        self.assertIsNone(self.policy.local_fallback)
        self.assertNotIn("local_fallback", self.policy.contract())
        for option in ("auto", "cpu", "mps", "cuda:0", "cuda:12"):
            changed = replace(self.policy, local_fallback=option)
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "disagree"):
                _check_selection([dict(selection_v1=p.contract()) for p in (self.policy, changed)])
        for invalid in (True, 0, "", "CPU", "cuda", "cuda:-1", "cuda:01", "gpu", ["cpu"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(self.policy, local_fallback=invalid)
        with self.assertRaises(ValueError):
            replace(self.policy, local_single_trials=False, local_fallback="auto")

    def test_cold_preference_is_optional_and_limited_to_eligible_devices(self):
        original = self.choose()
        self.assertEqual((original["source"], original["selected_ranks"]), ("budget", [0]))
        self.assertNotIn("local_fallback", original["plan"])
        for name, rank in (("auto", 0), ("cpu", 1), ("mps", 0), ("cuda:0", 0)):
            with self.subTest(name=name):
                row = self.choose(local_fallback=name, history_dir=None)
                self.check_budget(row, rank, "device_hint" if rank else None)
        restricted = self.choose(local_fallback="cpu", accelerator_primary=True)
        self.assertEqual((restricted["source"], restricted["selected_ranks"]), ("only_device", [0]))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_preview_does_not_probe_and_mid_trial_expiry_discards_partial_ranking(self):
        preview = self.choose(preview=True, local_fallback="cpu")
        self.check_budget(preview, 1, "device_hint")
        self.assertFalse(preview["estimate"]["would_probe"])
        opts = dict(probe_budget_seconds=.1, local_fallback="cpu")
        pending = self.choose(preview=True, **opts)
        self.assertEqual((pending["source"], pending["selected_ranks"]), ("pending", None))
        expired = self.choose(["mps"], **opts)
        self.check_budget(expired, 1, "device_hint")
        self.assertEqual(expired["reason"], "seconds_budget_exhausted")
        self.assertAlmostEqual(expired["plan"]["overrun_seconds"], .1)
        forced = self.choose(["mps"], max_probe_fraction=None, **opts)
        self.assertEqual((forced["source"], forced["selected_ranks"]), ("budget", [0]))

    def test_manual_target_forced_comparison_and_load_have_priority(self):
        manual = self.choose(fixed_devices=("mps",), local_fallback="cpu")
        self.assertEqual((manual["source"], manual["selected_ranks"]), ("manual", [0]))
        target = self.choose(["mps"], probe_budget_seconds=1., selection_target_seconds=10., local_fallback="cpu")
        self.assertEqual((target["source"], target["selected_ranks"]), ("target", [0]))
        measured = self.choose(["mps", "cpu"], probe_budget_seconds=1., max_probe_fraction=None, local_fallback="mps")
        self.assertEqual((measured["source"], measured["selected_ranks"]), ("measured", [1]))
        busy = dict(status="busy", hosts=[dict(status="busy")])
        with patch.object(devices, "observe_load", return_value=busy):
            load = self.choose(check_cpu_load=True, local_fallback="cpu")
        self.assertEqual((load["source"], load["selected_ranks"]), ("load", [0]))
        self.assertNotIn("history_key", load)
        clear = dict(status="clear", hosts=[dict(status="clear")])
        with patch.object(devices, "observe_load", side_effect=[clear, busy]):
            changed = self.choose(["mps"], check_cpu_load=True, local_fallback="cpu", probe_budget_seconds=.1)
        self.assertEqual((changed["source"], changed["selected_ranks"]), ("load", [0]))
        self.assertEqual(changed["explanation"]["fallback_ranks"], [0])
        self.assertNotIn("local_fallback", changed["plan"])

    @SQLITE
    def test_two_manual_pairs_override_hints_but_do_not_replace_the_normal_history_vote(self):
        self.controls()
        default = self.choose()
        self.assertEqual((default["source"], default["selected_ranks"]), ("budget", [0]))
        for mode in ("auto", "mps", "cpu"):
            with self.subTest(mode=mode):
                row = self.choose(local_fallback=mode)
                self.check_budget(row, 1, "manual_controls")
                self.assertEqual(row["history_key"], default["history_key"])
                self.assertIsNone(row["history"]["recommended_ranks"])
        self.check_budget(self.choose(local_fallback="auto", preview=True), 1, "manual_controls")
        self.controls(mps=(6.,), cpu=(2.,))
        voted = self.choose(local_fallback="mps")
        self.assertEqual((voted["source"], voted["selected_ranks"]), ("history", [1]))

    @SQLITE
    def test_every_eligible_singleton_must_have_two_controls(self):
        pool = replace(fixture.POOL, ranks=fixture.POOL.ranks + (ClusterRank(2, 2, 0, "a", "cuda:0"),))
        with patch.object(fixture, "POOL", pool):
            self.controls()
            self.manual("cuda:0", 4.)
            self.check_budget(self.choose(local_fallback="auto"), 0)
            self.manual("cuda:0", 4.1)
            self.check_budget(self.choose(local_fallback="auto"), 1, "manual_controls")

    @SQLITE
    def test_partial_or_mixed_sources_do_not_supply_a_second_manual_pair(self):
        self.controls(mps=(6.,), cpu=(2.,))
        self.check_budget(self.choose(local_fallback="auto"), 0)
        key = self.choose()["history_key"]
        for rank, elapsed in ((0, 6.), (1, 2.)):
            self.assertTrue(history.record(self.policy.history_dir, key, 512, [rank], source="cache",
                                           elapsed_seconds=elapsed))
        self.check_budget(self.choose(local_fallback="auto"), 0)

    @SQLITE
    def test_small_noisy_and_inconsistent_gains_keep_the_default(self):
        for case, mps, cpu in (("small", (20., 20.), (19.5, 19.5)),
                               ("noisy", (2.5, 10.), (2., 9.)),
                               ("split", (5., 5.), (2., 6.))):
            with self.subTest(case=case):
                self.policy = replace(self.policy, workload=case)
                self.controls(mps=mps, cpu=cpu)
                self.check_budget(self.choose(local_fallback="auto"), 0)
                self.check_budget(self.choose(local_fallback="cpu"), 0)

    @SQLITE
    def test_root_cost_affects_minimum_required_gain_without_changing_the_winner(self):
        self.policy = replace(self.policy, root_costs_seconds=(40.,))
        self.controls(mps=(10., 10.), cpu=(9., 9.))
        self.check_budget(self.choose(local_fallback="auto", min_gain=.05), 0)
        self.check_budget(self.choose(local_fallback="auto", min_gain=.01), 1, "manual_controls")

    @SQLITE
    def test_payback_is_priced_against_the_device_that_would_actually_run(self):
        self.policy = replace(self.policy, probe_budget_seconds=1.)
        for _ in range(2):
            measured = self.choose(["mps", "cpu"])
            receipt = devices.record_result(self.policy, measured, 0., finished=1.54)
            self.assertTrue(receipt["full_calibration"])
        self.assertEqual(self.choose(preview=True)["source"], "pending")
        cpu = self.choose(local_fallback="cpu")
        self.check_budget(cpu, 1, "device_hint")
        self.assertEqual(cpu["reason"], "estimated_cost_exceeds_savings")
        self.assertEqual(cpu["plan"]["cost_prior"]["fallback_ranks"], [1])
        self.assertEqual(cpu["explanation"]["fallback_ranks"], [1])

    @SQLITE
    def test_conflicting_partial_observations_and_stable_manual_winner_block_hint(self):
        self.controls(mps=(2.,), cpu=(8.,))
        self.check_budget(self.choose(local_fallback="cpu"), 0)
        self.controls(mps=(2.,), cpu=(8.,))
        self.check_budget(self.choose(local_fallback="cpu"), 0, "manual_controls")
        self.check_budget(self.choose(local_fallback="cpu", expected_steps=256), 1, "device_hint")

    @SQLITE
    def test_failure_and_strict_agreement_block_both_hint_and_manual_evidence(self):
        self.controls()
        for mode in ("auto", "cpu"):
            strict = self.choose(local_fallback=mode, require_calibration_agreement=True)
            self.assertEqual((strict["source"], strict["selected_ranks"]), ("budget", [0]))
        self.manual("cpu", .1, error=RuntimeError())
        for mode in ("auto", "cpu"):
            failed = self.choose(local_fallback=mode)
            self.check_budget(failed, 0)
            self.assertEqual(failed["history"]["reason"], "recent_failure")
            self.assertTrue(failed["history"]["invalidate"])

    @SQLITE
    def test_fallback_records_are_not_votes_or_calibrations(self):
        import sqlite3

        policy = replace(self.policy, local_fallback="cpu")
        for _ in range(3):
            row = self.choose(local_fallback="cpu")
            self.check_budget(row, 1, "device_hint")
            receipt = devices.record_result(policy, row, 0., finished=1.)
            self.assertEqual(receipt["status"], "recorded")
            self.assertFalse(receipt["full_calibration"])
        with closing(history._connect(sqlite3, policy.history_dir, write=False)) as db:
            launches = db.execute("SELECT source, elapsed, predicted, calibration FROM launches").fetchall()
        self.assertEqual(launches, [("fallback", 1., None, None)] * 3)
        for _ in range(3):
            self.manual("mps", 4.)
        result = self.choose(local_fallback="auto")
        self.check_budget(result, 0)
        self.assertEqual([(r["ranks"], r["runs"]) for r in result["history"]["observations"]
                          if r["runs"]], [([0], 3)])
        self.assertIsNone(result["history"]["recommended_ranks"])

    @SQLITE
    def test_recent_profile_veto_blocks_both_the_ordinary_cache_and_hint(self):
        self.policy = replace(self.policy, cache_dir=self.root / "cache")
        measured = self.choose(["mps", "cpu"], probe_budget_seconds=1.)
        self.assertEqual(measured["selected_ranks"], [1])
        self.assertEqual(self.choose(local_fallback="mps")["source"], "cache")
        for _ in range(2):
            key = self.manual("mps", 1.)
            self.assertEqual(key, measured["history_key"])
            self.assertTrue(history.record(self.policy.history_dir, key, 512, [1],
                                           source="profiles", elapsed_seconds=2., predicted_seconds=1.9))
        for mode in (None, "cpu"):
            veto = self.choose(local_fallback=mode)
            self.assertEqual(veto["history"]["profile_vetoes"][0]["ranks"], [1])
            self.assertEqual((veto["source"], veto["selected_ranks"]), ("budget", [0]))
