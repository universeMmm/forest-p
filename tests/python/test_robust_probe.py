"""Admission should discount unstable trials without changing the formal winner."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as selection, _selection_history as history
from forest_p._selection_preview import winning_savings

if __package__:
    from .test_probe_payback import GROUPS, sample
    from .test_selection_load import LOCAL, Scope
else:
    from test_probe_payback import GROUPS, sample
    from test_selection_load import LOCAL, Scope


class RobustAdmission(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.policy = selection.AutoDevices(self.fail, 513, "model", cache_dir=Path(folder.name) / "c",
                                            history_dir=Path(folder.name) / "h", probe_payback="robust")
        self.a = sample(4., joint=.09375)
        self.b = sample(8., joint=.109375)

    def plan(self, trials, *, errors=None, **kwargs):
        policy = replace(self.policy, **kwargs)
        plan = selection._probe_plan(policy, len(GROUPS))
        selection._apply_cost_history(policy, None, None, GROUPS, (0,), plan,
                                      snapshot=history._independent_profiles(trials), payback_samples=trials,
                                      errors=errors)
        json.dumps(plan, allow_nan=False)
        return plan

    def preview(self, **kwargs):
        policy = replace(self.policy, **kwargs)
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="fake"))
        scope = Scope()
        with (patch.object(selection, "require_torch", return_value=torch),
              patch.object(selection, "detect_environment", return_value={})):
            return selection.select(LOCAL, policy, scope, self.fail, lambda keys: self.assertTrue(scope.check(keys)),
                                    (), preview=True)

    def test_two_trials_lower_credit_and_upper_cost_make_exact_tie(self):
        result = self.plan([self.a, self.b])
        prior = result["cost_prior"]
        joint = prior["robust_savings"][-1]
        self.assertEqual((prior["median_probe_cost_seconds"], prior["probe_cost_mad_seconds"]), (6., 2.))
        self.assertEqual((joint["median_saving_seconds"], joint["saving_mad_seconds"]), (12., 4.))
        self.assertEqual((result["probe_cost_seconds"], result["saving_per_run_seconds"]), (8., 8.))
        self.assertEqual(result["skip_reason"], "estimated_cost_exceeds_savings")
        self.assertIsNone(self.plan([self.a, self.b], expected_runs=2)["skip_reason"])
        self.assertIsNone(self.plan([self.a, self.b], probe_payback="eligible")["skip_reason"])
        for settings in (dict(cache_dir=None), dict(require_calibration_agreement=True)):
            self.assertEqual(self.plan([self.a, self.b], expected_runs=2, **settings)["effective_runs"], 1)

    def test_no_history_keeps_the_budget_rule_and_one_trial_is_insufficient(self):
        self.assertEqual(self.preview()["source"], "pending")
        one = self.plan([self.a])
        self.assertEqual(one["cost_prior"]["robust_savings"][-1]["reason"], "insufficient_calibrations")
        self.assertEqual(one["saving_per_run_seconds"], 0)
        self.assertEqual(self.policy.contract()["probe_payback"], "robust")

    def test_majority_is_per_ordered_group_and_losses_are_zero(self):
        alt = sample(4., cpu=.0625)
        no = self.plan([self.a, alt], expected_runs=100)
        self.assertEqual(no["saving_per_run_seconds"], 0.)
        self.assertEqual([p["reason"] for p in no["cost_prior"]["robust_savings"]], ["no_majority"] * 2)
        yes = self.plan([self.a, self.a, alt])
        self.assertEqual(yes["saving_per_run_seconds"], 16.)
        self.assertIsNone(yes["skip_reason"])
        self.assertEqual(yes["cost_prior"]["robust_savings"][-1]["wins"], 2)

    def test_only_unfavorable_signed_errors_reduce_credit(self):
        trials = [self.a, self.a]
        adverse = self.plan(trials, errors={(0,): [-1., -3.], (0, 1): [5., 6., 3.], (1, 0): [100.]})
        joint = adverse["cost_prior"]["robust_savings"][-1]
        self.assertEqual(joint["candidate_error"]["penalty_seconds"], 5.)
        self.assertEqual(joint["fallback_error"]["penalty_seconds"], 2.)
        self.assertEqual(adverse["saving_per_run_seconds"], 9.)
        self.assertEqual(self.plan(trials, errors={(0,): [99.], (0, 1): [-99.]})["saving_per_run_seconds"], 16.)
        veto = self.plan(trials, errors={(0, 1): [16.]})
        self.assertEqual(veto["cost_prior"]["robust_savings"][-1]["reason"], "uncertain_saving")
        self.assertEqual(veto["saving_per_run_seconds"], 0.)

    def test_external_root_charges_do_not_count_as_a_forecast_error(self):
        policy = replace(self.policy, root_costs_seconds=(3.,))
        score = selection._score(policy, self.a[1]["candidates"], LOCAL)
        joint = winning_savings([score, score], (0,), errors={(0,): [-3.], (0, 1): [-3.]})[-1]
        self.assertEqual(joint["saving_seconds"], 16.)
        self.assertEqual(joint["candidate_error"]["median_error_seconds"], 0.)
        self.assertEqual(joint["fallback_error"]["penalty_seconds"], 0.)

    def test_correct_horizon_from_sqlite_and_read_only_preview(self):
        key = self.preview()["history_key"]
        for n, elapsed in [(513, 14.), (513, 12.), (1024, 10.)]:
            self.assertTrue(history.record(self.policy.history_dir, key, n, (0, 1), source="measured",
                                           elapsed_seconds=elapsed, predicted_seconds=10., calibration=self.a[1]))
        path = Path(self.policy.history_dir) / history._FILE
        original = path.read_bytes()
        report = self.preview(steps=1024, expected_steps=513)
        self.assertEqual(report["history_key"], key)
        self.assertEqual(report["estimate"]["robust_savings"], report["plan"]["cost_prior"]["robust_savings"])
        joint = report["estimate"]["robust_savings"][-1]
        self.assertEqual(joint["candidate_error"], dict(runs=2, median_error_seconds=3., penalty_seconds=3.))
        self.assertEqual(joint["saving_seconds"], 13.)
        self.assertEqual(report["estimate"]["minimum_runs"], 1)
        self.assertEqual(self.preview(steps=1024)["estimate"]["robust_savings"][-1]["candidate_error"]["runs"], 1)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(Path(self.policy.cache_dir).exists())

    def test_explicit_pricing_forced_calibration_and_zero_budget(self):
        for settings in (dict(probe_cost_seconds=2., saving_per_run_seconds=3.), dict(max_probe_fraction=None),
                         dict(probe_budget_seconds=0)):
            p = self.plan([self.a], **settings)
            self.assertNotIn("cost_prior", p)
            self.assertEqual(p["skip_reason"] is None, "probe_budget_seconds" not in settings)

    def test_preview_never_turns_a_veto_into_a_cache_write_or_trial(self):
        key = self.preview()["history_key"]
        for value in (self.a, sample(4.)):
            self.assertTrue(history.record(self.policy.history_dir, key, 64, (0,), source="measured",
                                           elapsed_seconds=8., calibration=value[1]))
        result = self.preview(expected_runs=4)
        self.assertEqual((result["source"], result["selected_ranks"]), ("budget", [0]))
        self.assertFalse(result["cache_written"])
        self.assertIsNone(result["estimate"]["minimum_runs"])
        self.assertEqual(result["estimate"]["planned_probe_cost_seconds"], 0)
        self.assertIsNone(self.preview(probe_payback="eligible", expected_runs=4)["selected_ranks"])


if __name__ == "__main__":
    unittest.main()
