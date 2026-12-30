"""Keep preview accounting, admission and the production winner in agreement."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices, _selection_history as history
from forest_p._selection_preview import _minimum_runs, pays_off

if __package__:
    from .test_probe_payback import sample
    from .test_selection_load import LOCAL, REMOTE, Scope
else:
    from test_probe_payback import sample
    from test_selection_load import LOCAL, REMOTE, Scope


class PreviewPaybackTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.policy = devices.AutoDevices(self.fail, 513, "tiny", cache_dir=root / "cache",
                                          history_dir=root / "history", probe_payback="eligible")

    def preview(self, **options):
        policy = replace(self.policy, **options)
        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        scope = Scope()
        with (patch.object(devices, "require_torch", return_value=stub),
              patch.object(devices, "detect_environment", return_value={})):
            report = devices.select(LOCAL, policy, scope, self.fail,
                                    lambda keys: self.assertTrue(scope.check(keys)), (), preview=True)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["estimate"]["would_probe"], report["source"] == "pending")
        self.assertEqual(report["plan"]["completed_candidates"], 0)
        return report

    def save(self, *trials):
        key = self.preview()["history_key"]
        for steps, trial in trials:
            self.assertTrue(history.record(self.policy.history_dir, key, steps, (0,), source="measured",
                                           elapsed_seconds=10., calibration=trial))

    def test_remote_preview_fails_before_membership_exchange(self):
        with self.assertRaisesRegex(ValueError, "single host"):
            devices.select(REMOTE, self.policy, None, self.fail, self.fail, (), preview=True)

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_zero_budget_reuse_includes_the_two_profiles_scored_by_selection(self):
        self.save(sample(joint=.09375), sample(joint=.09375, steps=128))
        for mode in ("optimistic", "eligible", "robust", "observed"):
            with self.subTest(mode=mode):
                row = self.preview(probe_payback=mode, reuse_calibrations=True, probe_budget_seconds=0.)
                self.assertEqual((row["source"], row["selected_ranks"]), ("profiles", [0, 1]))
                self.assertEqual(row["plan"]["profile_reuse"]["source_steps"], [64, 128])
                estimate = row["estimate"]
                self.assertEqual((estimate["profile_source"], estimate["profile_count"]), ("calibrations", 2))
                self.assertEqual(estimate["planned_probe_cost_seconds"], 0.)
                self.assertEqual([item["ranks"] for item in estimate["candidates"]], [[0], [1], [0, 1]])
                self.assertEqual(estimate["eligible_savings"][-1]["wins"], 2)

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_direct_vote_and_controls_use_a_single_read_even_when_store_is_unavailable(self):
        self.save(sample(), sample())
        with (patch.object(history, "_connect", side_effect=OSError) as connect,
              patch.object(history, "calibration_profiles", side_effect=AssertionError)):
            row = self.preview(probe_payback="optimistic", reuse_calibrations=True, probe_budget_seconds=0.)
        self.assertEqual(connect.call_count, 1)
        self.assertEqual(row["history"]["reason"], "history_unavailable")
        self.assertEqual(row["source"], "budget")
        self.assertEqual(row["estimate"]["profile_count"], 0)

    def test_minimum_runs_requires_a_profit_within_the_supported_domain(self):
        limit = 2**31 - 1
        for gain, cost, expected in ((0., 0., None), (1e-300, 1e18, None), (1., 0., 1),
                                     (.1, .3, 4), (1, limit - 1, limit), (1, limit, None),
                                     (10**18 + 1, 10**18, 1)):
            with self.subTest(gain=gain, cost=cost):
                self.assertEqual(_minimum_runs(gain, cost), expected)
                if expected is not None:
                    self.assertTrue(pays_off(gain, expected, cost))
                    self.assertFalse(pays_off(gain, expected - 1, cost))

    def test_explicit_cost_break_even_and_cache_requirements(self):
        options = dict(saving_per_run_seconds=.1, probe_cost_seconds=.3)
        tie = self.preview(expected_runs=3, **options)
        self.assertEqual(tie["reason"], "estimated_cost_exceeds_savings")
        self.assertEqual(tie["estimate"]["net_saving_seconds"], 0.)
        self.assertFalse(tie["estimate"]["pays_off"])
        for settings, reusable in (({}, True), (dict(cache_dir=None), False),
                                   (dict(require_calibration_agreement=True), False)):
            with self.subTest(settings=settings):
                result = self.preview(expected_runs=4, **settings, **options)
                estimate = result["estimate"]
                self.assertEqual((estimate["expected_runs"], estimate["minimum_runs"]), (4, 4))
                self.assertEqual(estimate["effective_runs"], 4 if reusable else 1)
                self.assertEqual(estimate["cache_reuse_assumed"], reusable)
                self.assertEqual(estimate["pays_off"], reusable)
                self.assertEqual(estimate["would_probe"], reusable)
                self.assertEqual(estimate["planned_probe_cost_seconds"], .3 if reusable else 0.)
                self.assertAlmostEqual(estimate["net_saving_seconds"], .1 if reusable else -.2)

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_each_group_must_win_on_its_own_including_zero_credit_for_losses(self):
        self.save(sample(cpu=.109375, joint=.0625), sample(cpu=.0625, joint=.109375),
                  sample(cpu=.25, joint=.25))
        self.assertEqual(self.preview(probe_payback="median")["source"], "pending")
        result = self.preview()
        self.assertEqual((result["source"], result["selected_ranks"]), ("budget", [0]))
        prior = result["plan"]["cost_prior"]
        self.assertEqual(prior["unfiltered_saving_seconds"], 8.)
        self.assertEqual(prior["eligible_savings"], [dict(ranks=r, wins=1, saving_seconds=0.)
                                                    for r in ([1], [0, 1])])
        estimate = result["estimate"]
        self.assertEqual(estimate["eligible_savings"], prior["eligible_savings"])
        self.assertEqual(estimate["saving_per_run_seconds"], 0.)
        self.assertIsNone(estimate["minimum_runs"])

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_marginal_saving_repriced_at_current_minimum_gain(self):
        self.save(sample(1., joint=.12109375))
        result = self.preview()
        self.assertEqual(result["plan"]["cost_prior"]["unfiltered_saving_seconds"], 2.)
        self.assertEqual(result["estimate"]["saving_per_run_seconds"], 0.)
        self.assertEqual(result["reason"], "estimated_cost_exceeds_savings")
        relaxed = self.preview(min_gain=.025)
        self.assertEqual(relaxed["estimate"]["saving_per_run_seconds"], 2.)
        self.assertEqual(relaxed["source"], "pending")
        self.assertIsNone(relaxed["selected_ranks"])

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_noise_equal_to_projected_saving_disqualifies_the_pair(self):
        steps, trial = sample()
        trial["candidates"][2]["step_seconds"][1:] = [.0625, .09375, .125]
        self.save((steps, trial))
        result = self.preview()
        self.assertEqual(result["plan"]["cost_prior"]["unfiltered_saving_seconds"], 16.)
        estimate = result["estimate"]
        self.assertEqual(estimate["candidates"][2]["uncertainty_seconds"], 16.)
        self.assertEqual(estimate["eligible_savings"][1]["wins"], 0)
        self.assertFalse(estimate["would_probe"])

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_cycle_uses_projected_counts_and_separates_training_setup_and_root_cost(self):
        self.policy = replace(self.policy, steps=1024, repeats=5, step_cycle=(64, 128), root_costs_seconds=(1.5,))
        steps, trial = sample(repeats=5)
        base, _, joint = trial["candidates"]
        base["step_seconds"] = [.25, .5, .125, .25, .125, .25]
        joint.update(step_seconds=[.25, .5, .125, .125, .125, .125], setup_seconds=2.)
        self.save((steps, trial))
        result = self.preview(expected_steps=513)
        estimate = result["estimate"]
        self.assertEqual((estimate["steps"], estimate["max_steps"]), (513, 1024))
        self.assertEqual((estimate["profile_count"], estimate["profile_source"]), (1, "calibrations"))
        first, _, pair = estimate["candidates"]
        self.assertEqual((first["training_seconds"], pair["training_seconds"]), (96.5, 64.625))
        self.assertEqual((pair["setup_seconds"], pair["root_cost_seconds"]), (2., 1.5))
        self.assertEqual((first["projected_seconds"], pair["projected_seconds"]), (98.5, 68.125))
        self.assertEqual(estimate["saving_per_run_seconds"], 30.375)
        self.assertEqual(self.preview()["estimate"]["saving_per_run_seconds"], 62.375)
