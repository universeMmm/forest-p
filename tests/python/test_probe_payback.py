"""The decision to spend time measuring must never vote for a training group."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices, _selection_history as history
from forest_p._cluster_membership import _check_selection

if __package__:
    from . import test_probe_budget as budget
    from .test_selection_load import REMOTE, Scope
else:
    import test_probe_budget as budget
    from test_selection_load import REMOTE, Scope


GROUPS = [(0,), (1,), (0, 1)]


def sample(seconds=6., *, cpu=.25, joint=.125, base=.125, repeats=3, steps=64):
    profiles = [dict(ranks=list(group), setup_seconds=.5, step_seconds=[.25] + [t] * repeats)
                for group, t in zip(GROUPS, (base, cpu, joint), strict=True)]
    return steps, dict(seconds=seconds, candidates=profiles)


class ProbePaybackTests(unittest.TestCase):
    def setUp(self):
        self.policy = devices.AutoDevices(self.fail, 513, "tiny", history_dir="history", probe_payback="median")

    def plan(self, samples, *, groups=GROUPS, pool=None, **settings):
        policy = replace(self.policy, **settings)
        plan = devices._probe_plan(policy, len(groups))
        devices._apply_cost_history(policy, pool, None, groups, (0,), plan,
                                    snapshot=history._independent_profiles(samples), payback_samples=samples)
        json.dumps(plan, allow_nan=False)
        return plan

    def test_mode_agreement_keeps_original_contract_and_requires_coordinator_storage(self):
        default = devices.AutoDevices(self.fail, 513, "tiny")
        self.assertEqual(default.probe_payback, "optimistic")
        self.assertNotIn("probe_payback", default.contract())
        self.assertNotIn("probe_payback", devices._probe_plan(default, 3))
        self.assertEqual(self.policy.contract()["probe_payback"], "median")
        helper = replace(self.policy, history_dir=None)
        _check_selection([dict(selection_v1=p.contract()) for p in (self.policy, helper)])
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=p.contract()) for p in (self.policy, default)])
        with self.assertRaisesRegex(ValueError, "history_dir on node 0"):
            devices.select(REMOTE, helper, None, self.fail, self.fail, ())
        for value in (False, 1, None, "", "mean", "Median", ["median"]):
            with self.subTest(mode=value), self.assertRaisesRegex(ValueError, "probe_payback"):
                replace(self.policy, probe_payback=value)

    def test_pair_before_taking_medians_and_never_cherry_pick_per_run_winners(self):
        # The winner alternates. Pairing against the simultaneous fallback
        # yields a lower projected saving than comparing standalone medians.
        samples = [sample(7., base=.125, cpu=.25, joint=.0625),
                   sample(9., base=.25, cpu=.125, joint=.5),
                   sample(8., base=.5, cpu=.75, joint=.5)]
        plan = self.plan(samples)
        prior = plan["cost_prior"]
        self.assertEqual((plan["probe_payback"], plan["cost_source"]), ("median", "history"))
        self.assertEqual(prior["runs"], 3)
        self.assertEqual([r["median_saving_seconds"] for r in prior["candidates"]], [-64., 0.])
        self.assertEqual(prior["saving_per_run_seconds"], 0.)
        self.assertEqual(prior["optimistic_saving_per_run_seconds"], 32.)
        self.assertEqual((prior["probe_cost_seconds"], prior["optimistic_probe_cost_seconds"]), (8., 7.))
        self.assertEqual(plan["skip_reason"], "estimated_cost_exceeds_savings")
        old = self.plan(samples, probe_payback="optimistic")
        self.assertIsNone(old["skip_reason"])
        self.assertEqual((old["probe_cost_seconds"], old["saving_per_run_seconds"]), (7., 32.))
        self.assertNotIn("optimistic_probe_cost_seconds", old["cost_prior"])
        self.assertNotIn("cost_prior", self.plan(samples[:1], probe_payback="optimistic"))
        self.assertEqual(self.plan([sample(joint=.5)])["saving_per_run_seconds"], 0.)

    def test_single_estimate_only_vetoes_and_repeated_runs_require_reusable_cache(self):
        samples = [sample(8., joint=.109375)]
        plan = self.plan(samples, expected_runs=2)
        self.assertEqual((plan["effective_runs"], plan["saving_per_run_seconds"]), (1, 8.))
        self.assertEqual(plan["skip_reason"], "estimated_cost_exceeds_savings")
        reused = dict(expected_runs=2, cache_dir="unused")
        self.assertIsNone(self.plan(samples, **reused)["skip_reason"])
        self.assertEqual(self.plan(samples, **reused, require_calibration_agreement=True)["effective_runs"], 1)
        self.assertEqual(self.plan(samples, **reused, probe_budget_seconds=7.)["skip_reason"],
                         "seconds_budget_exceeded")
        for opts in (dict(steps=8), dict(probe_budget_seconds=0), dict(max_probe_fraction=None),
                     dict(probe_cost_seconds=1., saving_per_run_seconds=2.),
                     dict(step_cycle=(1, 2, 3, 4, 5))):
            self.assertEqual(self.plan(samples, **opts), devices._probe_plan(replace(self.policy, **opts), 3))

    def test_remote_cost_and_periodic_classes_are_charged_before_the_veto(self):
        steps, record = sample(cpu=.0625)
        groups = [(0,), (2,), (0, 2)]
        for row, ranks in zip(record["candidates"], groups, strict=True):
            row["ranks"] = list(ranks)
        # Only half the steps after the cold step have a cheaper remote cost.
        record["candidates"][1]["step_seconds"] = [.25, .0625, .125, .0625]
        options = dict(groups=groups, pool=REMOTE, step_cycle=(1, 2))
        plan = self.plan([(steps, record)], root_costs_seconds=(0., 11.), **options)
        self.assertEqual(plan["saving_per_run_seconds"], 5.)
        self.assertEqual(plan["skip_reason"], "estimated_cost_exceeds_savings")
        self.assertIsNone(self.plan([(steps, record)], **options)["skip_reason"])

    def test_idle_helper_obeys_coordinator_without_accessing_the_database(self):
        policy = replace(self.policy, history_dir=None)
        pool = replace(REMOTE, node_rank=1)
        scope = Scope()
        scope.set("selection/host/0", "coordinator")
        scope.set("selection/mode", "budget")
        row = dict(source="budget", selected_ranks=[0], reason="estimated_cost_exceeds_savings")
        scope.set("selection/decision", json.dumps(row))
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        with (patch.object(devices, "require_torch", return_value=torch),
              patch.object(devices, "detect_environment", return_value={}),
              patch.object(history, "_connect", side_effect=AssertionError)):
            selected = devices.select(pool, policy, scope, self.fail, lambda keys: self.assertTrue(scope.check(keys)), ())
        self.assertEqual(selected.selection, row)
        self.assertEqual(selected.local_ranks, ())

    def test_dev25_noisy_pair_no_longer_counts_uncertainty_as_predicted_saving(self):
        archive = Path(__file__).resolve().parents[2] / "benchmarks" / "probe-windows-m5.json"
        cases = json.loads(archive.read_bytes())["cases"][:2]
        samples = []
        for case in cases:
            row = case["runs"]["primary"]
            record = dict(seconds=row["selection_s"], candidates=row["device_selection"]["candidates"])
            samples.append((case["steps"], history._calibration(record, "0")))
        options = dict(steps=768, repeats=5, accelerator_primary=True, groups=[(0,), (0, 1)])
        old = self.plan(samples, probe_payback="optimistic", **options)
        self.assertIsNone(old["skip_reason"])
        plan = self.plan(samples, **options)
        prior = plan["cost_prior"]
        self.assertAlmostEqual(prior["optimistic_saving_per_run_seconds"], 12.85874829)
        self.assertAlmostEqual(prior["candidates"][0]["median_saving_seconds"], -8.89296017)
        self.assertAlmostEqual(plan["probe_cost_seconds"], 4.361938, places=3)
        self.assertEqual(plan["saving_per_run_seconds"], 0.)
        self.assertEqual(plan["skip_reason"], "estimated_cost_exceeds_savings")


@unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
class ProbePaybackLaunchTests(unittest.TestCase):
    choose = budget.ProbeBudgetTests.choose

    def setUp(self):
        budget.ProbeBudgetTests.setUp(self)
        self.policy = replace(self.policy, history_dir=self.cache.parent / "history",
                              cache_dir=None, probe_payback="median", probe_budget_seconds=60.)
        self.key = self.choose([], probe_budget_seconds=0.)["history_key"]

    def save(self, trial, *, source="measured", elapsed=4., key=None, ranks=(0,), **fields):
        steps, record = trial
        self.assertTrue(history.record(self.policy.history_dir, key or self.key, steps, ranks,
                                       source=source, elapsed_seconds=elapsed, calibration=record, **fields))

    def test_one_vote_never_suffices_even_on_cache_match_and_all_reads_share_one_snapshot(self):
        row = self.choose([1.] * 3, steps=64, max_probe_fraction=None, cache_dir=self.cache,
                          probe_payback="optimistic")
        self.assertEqual(row["history_key"], self.key)
        receipt = devices.record_result(replace(self.policy, steps=64), row, 0., finished=8.25)
        self.assertTrue(receipt["full_calibration"])
        self.assertEqual(self.choose([], cache_dir=self.cache)["source"], "cache")
        with patch.object(history, "_launch_window", wraps=history._launch_window) as reads:
            decision = self.choose([], cache_dir=self.cache, require_calibration_agreement=True)
        self.assertEqual(reads.call_count, 1)
        self.assertEqual((decision["source"], decision["reason"]), ("budget", "estimated_cost_exceeds_savings"))
        plan = decision["plan"]
        self.assertEqual(plan["profile_reuse"]["reason"], "insufficient_profiles")
        self.assertEqual(plan["profile_reuse"]["runs"], 0)
        self.assertEqual(plan["cost_prior"]["runs"], 1)
        self.assertEqual((decision["selected_ranks"], decision["candidates"], plan["completed_candidates"]),
                         ([0], [], 0))
        self.assertEqual(self.choose([1.] * 3, probe_payback="optimistic")["source"], "measured")

    def test_single_trial_suggesting_pair_cannot_promote_it_and_cache_and_history_retain_priority(self):
        # There is a real gain at 512 steps, but it does not cover calibration.
        trial = sample(40., joint=.0625)
        self.save(trial)
        before = self.choose([], reuse_calibrations=True, guard_probe_budget=False, probe_budget_seconds=None)
        self.assertEqual((before["source"], before["selected_ranks"]), ("budget", [0]))
        self.assertEqual(before["plan"]["cost_prior"]["runs"], 1)
        self.save(trial)
        paired = self.choose([], reuse_calibrations=True)
        self.assertEqual((paired["source"], paired["selected_ranks"]), ("profiles", [0, 1]))
        self.assertNotIn("cost_prior", paired["plan"])
        for _ in range(3):
            for ranks, duration in [((0,), 8.), ((1,), 3.)]:
                self.save((512, None), source="manual", ranks=ranks, elapsed=duration)
        control = self.choose([], reuse_calibrations=True)
        self.assertEqual((control["source"], control["selected_ranks"]), ("history", [1]))
        self.assertNotIn("cost_prior", control["plan"])

    def test_manual_load_and_explicit_budget_precedence(self):
        self.save(sample())
        self.assertEqual(self.choose([], fixed_ranks=(1,), history_dir=None)["source"], "manual")
        self.assertEqual(self.choose([], fixed_devices=("cpu",))["source"], "manual")
        busy = dict(status="busy", hosts=[dict(status="busy")])
        with patch.object(devices, "observe_load", return_value=busy):
            self.assertEqual(self.choose([], check_cpu_load=True)["source"], "load")
        for options in (dict(max_probe_fraction=None), dict(probe_cost_seconds=1., saving_per_run_seconds=2.),
                        dict(local_workload="another")):
            row = self.choose([1.] * 3, **options)
            self.assertEqual(row["source"], "measured")
            self.assertNotIn("cost_prior", row["plan"])
        self.assertEqual(self.choose([], probe_budget_seconds=0.)["reason"], "seconds_budget_exceeded")
        self.assertEqual(self.choose([], max_probe_fraction=None, probe_budget_seconds=3.)["reason"],
                         "historical_probe_over_budget")

    def test_one_eligible_sample_after_expiry_then_clock_error_failure_and_prediction_drift(self):
        with patch.object(history.time, "time", return_value=1000.):
            self.save(sample(9.), elapsed=8.)
            self.save(sample(6.), elapsed=4.)
            plan = self.choose([], max_age_seconds=4.)["plan"]
            self.assertEqual((plan["probe_cost_seconds"], plan["cost_prior"]["runs"]), (6., 1))
            self.assertNotIn("cost_prior", self.choose([1.] * 3, max_age_seconds=3.)["plan"])
        with patch.object(history.time, "time", return_value=999.):
            row = self.choose([1.] * 3)
            self.assertEqual(row["history"]["reason"], "history_clock_rollback")
            self.assertNotIn("cost_prior", row["plan"])
        with patch.object(history.time, "time", return_value=1001.):
            for invalid in (None, sample(steps=3), sample(repeats=4), (72, None)):
                self.save(sample())
                if invalid is None:
                    self.save((128, None), error=ValueError())
                else:
                    self.save(invalid)
                self.assertNotIn("cost_prior", self.choose([1.] * 3)["plan"])
            self.save(sample())
            for n in range(2):
                self.save((65 + n, None), source="cache", predicted_seconds=1.)
            self.assertNotIn("cost_prior", self.choose([1.] * 3)["plan"])

    def test_admitted_median_still_obeys_live_probe_guard_and_latest_five_limit(self):
        for n in range(7):
            self.save(sample(1., joint=.0625, steps=64 + n))
        result = self.choose([3.], probe_budget_seconds=6.)
        plan = result["plan"]
        self.assertEqual(plan["cost_prior"]["source_steps"], [66, 67, 68, 69, 70])
        self.assertEqual(plan["probe_history"]["runs"], 5)
        self.assertEqual((result["source"], result["reason"]), ("budget", "estimated_probe_over_budget"))
        self.assertEqual(plan["completed_candidates"], 1)
        self.assertFalse(result["cache_written"])

    def test_inconsistent_window_resets_the_median_evidence(self):
        options = dict(repeats=6, probe_window_steps=2)
        key = self.choose([], probe_budget_seconds=0., **options)["history_key"]
        self.save(sample(repeats=6), key=key)
        self.assertEqual(self.choose([], **options)["reason"], "estimated_cost_exceeds_savings")
        steps, trial = sample(repeats=6)
        trial["candidates"][2]["step_seconds"][1] += .005
        self.save((steps, trial), key=key)
        self.assertNotIn("cost_prior", self.choose([1.] * 3, **options)["plan"])
