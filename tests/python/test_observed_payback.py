"""Keep the training loop signal independent of profile scoring and same-budget error."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import unittest

from forest_p import _selection_history as history, _device_selection as selection

if __package__:
    from . import test_robust_probe as robust
    from .test_probe_payback import GROUPS, sample
else:
    import test_robust_probe as robust
    from test_probe_payback import GROUPS, sample


def trial(group, *, n=65, error=0., cost=4.):
    steps, row = sample(cost, steps=n, joint=.09375)
    cold, *warm = next(x["step_seconds"] for x in row["candidates"] if x["ranks"] == list(group))
    row["loop"] = dict(ranks=list(group), training_seconds=cold + (n - 1) * warm[0] + error)
    return steps, row


class ObservedAdmission(unittest.TestCase):
    preview = robust.RobustAdmission.preview
    plan = robust.RobustAdmission.plan

    def setUp(self):
        robust.RobustAdmission.setUp(self)
        self.policy = replace(self.policy, probe_payback="observed")
        self.path = self.policy.history_dir / history._FILE
        self.key = self.preview()["history_key"]

    def save(self, group=(0,), **kwargs):
        n, item = trial(group)
        values = dict(source="measured", elapsed_seconds=10., predicted_seconds=9.,
                      training_seconds=item["loop"]["training_seconds"], calibration=item)
        self.assertTrue(history.record(self.policy.history_dir, self.key, n, group, **(values | kwargs)))

    def test_default_and_cold_path_unaffected(self):
        self.assertEqual(self.policy.contract()["probe_payback"], "observed")
        self.assertEqual(self.preview()["source"], "pending")
        self.assertFalse(self.path.exists())
        for opts in (dict(max_probe_fraction=None), dict(probe_budget_seconds=0.),
                     dict(probe_cost_seconds=4., saving_per_run_seconds=5.)):
            self.assertNotIn("cost_prior", self.plan([self.a, self.a], **opts))

    def test_old_schema_and_missing_or_invalid_loops_cap_only_extrapolation(self):
        for value in (None, -1., 0., True, float("inf"), 11.):
            self.save(training_seconds=value)
        before = self.path.read_bytes()
        result = self.preview()
        self.assertEqual(result["source"], "budget")
        self.assertEqual(self.preview(probe_payback="robust")["source"], "pending")
        joint = result["estimate"]["observed_savings"][-1]
        self.assertEqual(joint["reason"], "limited_horizon")
        self.assertEqual(joint["fallback_loop"]["runs"], 0)
        self.assertEqual(joint["capped_seconds"], 2.)
        self.assertEqual(result["estimate"]["minimum_runs"], 3)
        self.assertEqual(self.path.read_bytes(), before)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertNotIn("training", [col[1] for col in db.execute("PRAGMA table_info(launches)")])
        self.save()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT training FROM launches ORDER BY rowid").fetchall(),
                             [(None,)] * 6 + [(8.25,)])
        self.assertEqual(self.preview()["estimate"]["observed_savings"][-1]["fallback_loop"]["runs"], 1)

    def test_repetitions_can_pay_without_two_sided_support(self):
        for _ in range(2):
            self.save()
        self.assertEqual(self.preview(expected_runs=2)["source"], "budget")
        self.assertEqual(self.preview(expected_runs=3)["source"], "pending")
        self.assertEqual(self.preview(expected_runs=3, cache_dir=None)["source"], "budget")
        reuse = self.preview(expected_runs=3, require_calibration_agreement=True)
        self.assertEqual(reuse["source"], "profiles")
        self.assertEqual(reuse["estimate"]["effective_runs"], 1)
        self.assertFalse(reuse["estimate"]["would_probe"])
        self.assertEqual(self.preview(probe_budget_seconds=0.)["source"], "budget")

    def test_both_groups_have_independent_evidence_and_adverse_errors(self):
        # Target 513 has 8 times the warm-step count of the calibration.
        trials = [trial((0,), error=-.25), trial((0,), error=-.5),
                  trial((0, 1), error=.25), trial((0, 1), n=129, error=.5)]
        plan = self.plan(trials, errors={(0,): [-1.], (0, 1): [4.]})
        joint = plan["cost_prior"]["observed_savings"][-1]
        self.assertTrue(joint["paired_support"])
        self.assertEqual(joint["candidate_loop"], dict(runs=2, median_error_seconds=2., penalty_seconds=2.))
        self.assertEqual(joint["fallback_loop"], dict(runs=2, median_error_seconds=-3., penalty_seconds=3.))
        self.assertEqual(joint["reason"], "loop_error")
        self.assertEqual(joint["capped_seconds"], 16.)
        self.assertEqual(plan["saving_per_run_seconds"], 16. - max(1., 3.) - max(4., 2.))
        self.assertIsNone(plan["skip_reason"])

    def test_favorable_errors_do_not_increase_credit_or_bypass_gate(self):
        trials = [trial((0,), error=1.), trial((0, 1), error=-1.)] * 2
        plan = self.plan(trials)
        self.assertEqual(plan["saving_per_run_seconds"], 16.)
        self.assertEqual(plan["cost_prior"]["observed_savings"][-1]["candidate_loop"]["penalty_seconds"], 0.)
        self.assertEqual(self.plan(trials[:1])["saving_per_run_seconds"], 0.)
        self.assertEqual(self.plan(trials[:3])["saving_per_run_seconds"], 2.)
        self.assertEqual(self.plan([self.a, sample(4.)])["saving_per_run_seconds"], 0.)

    def test_shorter_job_larger_credit_never_raises_target_estimate(self):
        # Huge setup for the fallback, then a slightly faster fallback slope.
        n, item = sample(4., steps=65, joint=.140625)
        item["candidates"][0]["setup_seconds"] = 32.5
        plan = self.plan([(n, item)] * 2)
        self.assertEqual(plan["saving_per_run_seconds"], 24.)
        self.assertEqual(plan["cost_prior"]["observed_savings"][-1]["capped_seconds"], 24.)

    def test_expected_horizon_and_cycle(self):
        self.save()
        self.save((0, 1))
        result = self.preview(steps=1024, expected_steps=65, expected_runs=5)
        joint = result["estimate"]["observed_savings"][-1]
        self.assertEqual(joint["candidate_loop"]["runs"], 0)
        self.assertEqual(joint["fallback_loop"]["runs"], 0)
        self.assertEqual(joint["saving_seconds"], result["estimate"]["robust_savings"][-1]["saving_seconds"])
        plan = self.plan([self.a, self.a], step_cycle=(1,))
        self.assertEqual(plan["cost_prior"]["observed_fallback"], "step_cycle")
        self.assertNotIn("observed_savings", plan["cost_prior"])

    def test_snapshot_measured_only_and_read_only(self):
        for group in ((0,), (0, 1), (0,), (0, 1)):
            self.save(group)
        self.save(source="cache")
        self.save(source="profiles")
        before = self.path.read_bytes()
        report = self.preview()
        prior = report["plan"]["cost_prior"]
        self.assertEqual(report["estimate"]["observed_savings"], prior["observed_savings"])
        self.assertTrue(prior["observed_savings"][-1]["paired_support"])
        self.assertEqual(report["estimate"]["saving_per_run_seconds"], 16.)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn("observed_savings", self.preview(probe_payback="robust")["estimate"])

    def test_applied_split_and_damaged_timing_never_count(self):
        self.save()
        self.save((0, 1), first_batch=dict(allocations=[2, 5], times_s=[1., 1.], reference=[3, 4]))
        self.save((0, 1))
        self.save()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE launches SET training=100 WHERE rowid=3")
            db.execute("UPDATE launches SET training='oops' WHERE rowid=4")
        joint = self.preview()["estimate"]["observed_savings"][-1]
        self.assertEqual((joint["candidate_loop"]["runs"], joint["fallback_loop"]["runs"]), (0, 1))

    def test_failure_drift_expiry_and_last_five(self):
        groups = {history._ranks(g): list(g) for g in GROUPS}
        row = ("0", "measured", 10., 9., None, 65, json.dumps(trial((0,))[1]), None, 100., 8.25)
        def samples(rows):
            result = history._calibration_samples(rows, groups, 3, 110., 60., observed=True)
            return [trial["loop"]["training_seconds"] for n, trial in result]
        old = row[:8] + (55., 8.25)
        self.assertEqual(samples([old, row]), [8.25])
        self.assertEqual(samples([row] + [row[:-1] + (7.,)] * 5), [7.] * 5)
        failed = row[:4] + ("TimeoutError",) + row[5:]
        miss = row[:3] + (4.,) + row[4:]
        for fence in ([failed], [miss, miss], [row[:6] + ("{}",) + row[7:]]):
            self.assertEqual(samples([row, row, *fence, row]), [8.25])

    def test_record_result_requires_exact_complete_components(self):
        policy = replace(self.policy, explain_selection=True, steps=65)
        _, row = trial((0,))
        explanation = dict(comparison_status="components", actual=dict(steps=65, training_seconds=8.25,
                                                                       elapsed_seconds=10.))
        score = selection._score(policy, row["candidates"])
        score.update(history_key=self.key, source="measured", calibration_seconds=4., selected_ranks=[0],
                     plan=dict(candidate_count=3, completed_candidates=3))
        for ext in (dict(comparison_status="total_only"), dict(actual=dict(explanation["actual"], steps=64)),
                    dict(actual=dict(explanation["actual"], elapsed_seconds=11.)), {}):
            saved = selection.record_result(policy, dict(score, explanation=explanation | ext), 2., finished=12.)
            self.assertTrue(saved["full_calibration"])
        with closing(sqlite3.connect(self.path)) as db:
            values = db.execute("SELECT training, calibration FROM launches ORDER BY rowid").fetchall()
        self.assertEqual([v for v, _ in values], [None, None, None, 8.25])
        self.assertTrue(all(set(json.loads(encoded)) == {"seconds", "candidates"} for _, encoded in values))


if __name__ == "__main__":
    unittest.main()
