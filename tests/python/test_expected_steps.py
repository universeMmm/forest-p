"""An estimate prices work. Only the training loop decides when to stop."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.check_probe_payback import _reprice
from forest_p import _device_selection as devices, _selection_history as history
from forest_p._cluster_membership import _check_selection
from forest_p._probe_schedule import make_schedule, project

if __package__:
    from . import test_probe_budget as budget
else:
    import test_probe_budget as budget


GROUPS = ((0,), (0, 1))


def trial(cost=3., length=64):
    return length, dict(seconds=cost, candidates=[
        dict(ranks=[0], setup_seconds=.1, step_seconds=[.25, .125, .125, .125]),
        dict(ranks=[0, 1], setup_seconds=1.1, step_seconds=[.25, .11, .11, .11])])


class ExpectedStepsTests(unittest.TestCase):
    def setUp(self):
        self.base = devices.AutoDevices(self.fail, 512, "model", accelerator_primary=True,
                                        cache_dir="files", history_dir="history")
        self.short = replace(self.base, expected_steps=48)

    def test_bounds_and_collective_contract(self):
        for bad in (0, -1, 1.0, True, False, 513, "20", float("nan"), 2**70):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "expected_steps"):
                replace(self.base, expected_steps=bad)
        self.assertNotIn("expected_steps", self.base.contract())
        self.assertEqual(self.short.contract()["expected_steps"], 48)
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([{"selection_v1": p.contract()} for p in (self.base, self.short)])
        _check_selection([{"selection_v1": p.contract()} for p in (self.short, replace(self.short, history_dir=None))])

    def test_forecast_does_not_change_cap_probe_count_or_default(self):
        full = devices._probe_plan(self.base, 2)
        short = devices._probe_plan(self.short, 2)
        self.assertNotIn("expected_steps", full)
        self.assertIsNone(full["skip_reason"])
        self.assertEqual(short["skip_reason"], "insufficient_amortization")
        self.assertEqual(short["probe_steps"], full["probe_steps"])
        self.assertEqual((short["max_steps"], short["expected_steps"]), (512, 48))
        self.assertEqual(devices._probe_plan(replace(self.short, expected_steps=1), 2)["skip_reason"],
                         "probe_budget_exceeded")
        for policy in (replace(self.short, expected_runs=4), replace(self.short, max_probe_fraction=None)):
            self.assertIsNone(devices._probe_plan(policy, 2)["skip_reason"])
        self.assertEqual(devices._probe_plan(replace(self.short, probe_budget_seconds=0), 2)["skip_reason"],
                         "seconds_budget_exceeded")
        self.assertEqual(devices._probe_plan(replace(self.short, expected_runs=10, cache_dir=None), 2)
                         ["skip_reason"], "insufficient_amortization")

    def test_apply_payback_to_projected_steps_and_keep_explicit_seconds(self):
        for strategy in ("optimistic", "median"):
            policy = replace(self.base, expected_steps=200, probe_payback=strategy)
            plan = devices._probe_plan(policy, 2)
            self.assertIsNone(plan["skip_reason"])
            devices._apply_cost_history(policy, None, None, GROUPS, (0,), plan, snapshot=[trial(), trial()])
            self.assertAlmostEqual(plan["saving_per_run_seconds"], 199 * .015 - 1)
            self.assertEqual(plan["skip_reason"], "estimated_cost_exceeds_savings")
            self.assertEqual(plan["expected_steps"], 200)
            self.assertEqual(plan["cost_prior"]["source_steps"], [64, 64])
        explicit = replace(self.short, probe_cost_seconds=1, saving_per_run_seconds=2)
        plan = devices._probe_plan(explicit, 2)
        devices._apply_cost_history(explicit, None, None, GROUPS, (0,), plan, snapshot=[trial(), trial()])
        self.assertEqual(plan["cost_source"], "explicit")
        self.assertIsNone(plan["skip_reason"])

    def test_independent_profiles_and_cached_scores_use_same_horizon(self):
        before = devices._score(self.base, trial()[1]["candidates"])
        self.assertEqual(before["selected_ranks"], [0, 1])
        for policy, expected in ((self.short, [0]), (self.base, [0, 1])):
            replayed, info = devices._rescore_profiles(policy, None, [trial(), trial(3.1)], [])
            self.assertEqual(info["trial_winners"], [expected, expected])
            self.assertEqual((replayed["selected_ranks"], replayed["steps"]), (expected, 512))
            direct = devices._score(policy, trial()[1]["candidates"])
            self.assertEqual(direct["selected_ranks"], expected)
            self.assertAlmostEqual(direct["candidates"][0]["projected_seconds"],
                                   .35 + (policy.projected_steps - 1) * .125)

    def test_full_schedule_with_shorter_projection_and_unseen_late_class(self):
        cycle = (2, 2, 3, 1)
        for cap in (2, 3, 8, 19, 2**63 - 1):
            baseline = make_schedule(cycle, cap, 5)
            for estimate in range(1, min(10, cap)):
                changed = make_schedule(cycle, cap, 5, expected_steps=estimate)
                self.assertEqual(changed["indices"], baseline["indices"])
                self.assertEqual(changed["counts"], baseline["counts"])
                times = [cycle[i % 4] for i in changed["indices"]]
                duration, _, classes = project(changed, times)
                self.assertEqual(duration, sum(cycle[i % 4] for i in range(estimate)))
                self.assertEqual(sum(r["steps"] for r in classes), estimate)
        policy = replace(self.short, expected_steps=1, step_cycle=cycle)
        result = devices._score(policy, trial()[1]["candidates"])
        self.assertAlmostEqual(result["candidates"][0]["projected_seconds"], .35)
        self.assertEqual(devices._probe_plan(replace(policy, step_cycle=(1, 2, 3, 4, 5),
                                                      max_probe_fraction=None), 2)["skip_reason"],
                         "incomplete_step_coverage")

    def test_replay_at_observed_step_clears_the_pre_launch_estimate(self):
        policy = replace(self.base, expected_steps=200)
        for actual in (48, 400):
            self.assertEqual(_reprice(policy, actual, [trial(), trial()]),
                             _reprice(self.base, actual, [trial(), trial()]))

    def test_do_not_charge_forecast_error_as_device_drift(self):
        decision = dict(devices._score(self.short, trial()[1]["candidates"]), source="cache", history_key="0"*64)
        with patch.object(history, "record", return_value=True) as record:
            for policy in (self.short, self.base):
                devices.record_result(policy, decision, 0., finished=100.)
                self.assertEqual(record.call_args.args[2], policy.steps)
                self.assertEqual(record.call_args.kwargs["predicted_seconds"] is None, policy is self.short)


@unittest.skipUnless(find_spec("sqlite3"), "requires sqlite3")
class RealSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.launcher = budget.ProbeBudgetTests()
        self.launcher.setUp()
        self.addCleanup(self.launcher.doCleanups)

    def choose(self, **kwargs):
        return self.launcher.choose([], history_dir=self.folder, accelerator_primary=True,
                                    probe_budget_seconds=0, **kwargs)

    def test_controls_follow_estimate_and_cross_length_failures_still_apply(self):
        control = self.choose()
        key = control["history_key"]
        for n, winners in ((512, (10., 5.)), (48, (1., 2.))):
            for _ in range(3):
                for group, seconds in zip(GROUPS, winners, strict=True):
                    self.assertTrue(history.record(self.folder, key, n, group, source="manual", elapsed_seconds=seconds))
        self.assertEqual(self.choose()["selected_ranks"], [0, 1])
        short = self.choose(expected_steps=48)
        self.assertEqual((short["source"], short["selected_ranks"], short["steps"]), ("history", [0], 512))
        self.assertTrue(history.record(self.folder, key, 300, (0,), source="manual", elapsed_seconds=1.,
                                       error=ValueError()))
        failed = self.choose(expected_steps=48)
        self.assertTrue(failed["history"]["invalidate"])
        self.assertEqual(failed["source"], "budget")

    def test_cache_hit_rescored_without_rewriting_calibration(self):
        with patch.object(devices, "_read", wraps=devices._read) as lookup:
            self.choose()
        cache = lookup.call_args.args[0]
        self.assertTrue(devices._write(cache, trial()[1]["candidates"]))
        before = cache.read_bytes()
        for estimate, ranks in ((None, [0, 1]), (48, [0]), (512, [0, 1])):
            choice = self.choose(expected_steps=estimate)
            self.assertEqual((choice["source"], choice["selected_ranks"]), ("cache", ranks))
            self.assertEqual(choice["steps"], 512)
            self.assertEqual(cache.read_bytes(), before)
            json.dumps(choice, allow_nan=False)
