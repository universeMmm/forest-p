"""Probe scheduling, cost projection and reuse without a torch installation."""
from contextlib import nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices, _selection_history as history
from forest_p._cluster_membership import _check_selection
from forest_p._probe_schedule import make_schedule, project

if __package__:
    from . import test_probe_budget as budget
else:
    import test_probe_budget as budget


CYCLE = (16,) * 7 + (128,) * 7


class StepCycleTests(unittest.TestCase):
    def test_cycle_is_immutable_ordered_and_only_the_digest_is_shared(self):
        base = devices.AutoDevices(self.fail, 14, "sample")
        self.assertNotIn("step_cycle", base.contract())
        for value in (None, [16, 128], "16,128", (True,), (0,), (-1,), (16.,), (2**63,)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "step_cycle"):
                replace(base, step_cycle=value)
        first = replace(base, step_cycle=CYCLE).contract()
        self.assertRegex(first["step_cycle"], r"^[0-9a-f]{64}$")
        for other in ((), CYCLE[::-1], (16, 128) * 7):
            second = replace(base, step_cycle=other).contract()
            with self.assertRaisesRegex(ValueError, "disagree"):
                _check_selection([dict(selection_v1=first), dict(selection_v1=second)])

    def test_ordered_sparse_steps_and_partial_last_cycle(self):
        self.assertIsNone(make_schedule((), 17, 5))
        plan = make_schedule(CYCLE, 17, 5)
        self.assertEqual(plan["indices"], [0, 1, 2, 7, 8, 9])
        self.assertEqual(plan["classes"], [0, 0, 0, 1, 1, 1])
        self.assertEqual(plan["counts"], [10, 7])
        # The rare class exhausts, so subsequent draws go to the common one.
        self.assertEqual(make_schedule(CYCLE, 8, 5)["indices"], [0, 1, 2, 3, 4, 7])
        huge = make_schedule((16, 128), 2**63 - 1, 5)
        self.assertEqual(huge["counts"], [2**62, 2**62 - 1])

    def test_short_job_wraps_but_extra_passes_do_not_change_cost(self):
        plan = make_schedule((32, 96, 32, 128), 3, 5)
        self.assertEqual(plan["indices"], [0, 1, 2, 0, 1, 2])
        self.assertEqual(plan["counts"], [2, 1])
        cost, spread, details = project(plan, [1., 2., 3., 100., 200., 300.])
        self.assertEqual((cost, spread), (6., 0.))
        self.assertEqual([d["samples"] for d in details], [2, 1])
        with self.assertRaises(ValueError):
            project(plan, [1., 2., 3.])

    def test_worker_passes_global_indices_to_disposable_callback(self):
        calls, saved = [], {}
        policy = devices.AutoDevices(lambda ctx: nullcontext(calls.append), 112, "sample",
                                     step_cycle=CYCLE, repeats=5)
        store = SimpleNamespace(set=saved.__setitem__, wait=self.assertTrue)
        ctx = SimpleNamespace(device=SimpleNamespace(type="cpu"), rank=0, world_size=1, store=store)
        with patch.object(devices, "require_torch", return_value=object()):
            devices.measure_worker(ctx, policy)
        self.assertEqual(calls, [0, 1, 2, 7, 8, 9])
        self.assertEqual(len(json.loads(saved["elapsed/0"])), 6)

    def test_first_visit_and_warm_median_are_charged_per_class(self):
        plan = make_schedule(CYCLE, 17, 5)
        cost, spread, details = project(plan, [5., 1., 3., 9., 6., 8.])
        self.assertEqual([d["typical_seconds"] for d in details], [2., 7.])
        self.assertEqual([d["projected_seconds"] for d in details], [5 + 9 * 2, 9 + 6 * 7])
        self.assertEqual(cost, 74.)
        self.assertEqual(spread, 7 + 4)
        # One visit per class cannot establish steady-state speed.
        sparse = make_schedule((1, 2, 3, 4), 12, 3)
        self.assertGreater(project(sparse, [1.] * 4)[1], 0)

    def test_live_scores_paired_profiles_and_savings_use_the_same_horizon(self):
        rows = [
            dict(ranks=[0], setup_seconds=1., step_seconds=[5., 1., 1., 9., 6., 6.]),
            dict(ranks=[1], setup_seconds=2., step_seconds=[10., 4., 4., 20., 10., 10.]),
            dict(ranks=[0, 1], setup_seconds=30., step_seconds=[6., 2., 2., 11., 2., 2.]),
        ]
        policy = devices.AutoDevices(self.fail, 112, "sample", repeats=5, step_cycle=CYCLE)
        self.assertEqual(devices._score(replace(policy, steps=14), rows)["selected_ranks"], [0])
        decision = devices._score(policy, rows)
        self.assertEqual(decision["selected_ranks"], [0, 1])
        self.assertEqual([p["projected_seconds"] for p in decision["candidates"]], [400., 802., 267.])
        trials = [(n, dict(seconds=60., candidates=rows)) for n in (14, 28)]
        choice, evidence = devices._rescore_profiles(policy, None, trials, [])
        self.assertEqual(evidence["reason"], "accepted")
        self.assertEqual(choice["selected_ranks"], decision["selected_ranks"])
        self.assertEqual(evidence["paired_savings_seconds"], [133., 133.])
        groups = {history._ranks(p["ranks"]): p["ranks"] for p in rows}
        prior = history._estimate(trials, groups, "0", 112, {}, make_schedule(CYCLE, 112, 5))
        self.assertEqual(prior["saving_per_run_seconds"], 133.)


class StepCycleLaunchTests(unittest.TestCase):
    # Reuse just the synthetic coordinator and virtual worker clocks.
    setUp = budget.ProbeBudgetTests.setUp
    choose = budget.ProbeBudgetTests.choose

    def test_cache_follows_actual_samples_and_reweights_longer_jobs(self):
        self.policy = replace(self.policy, step_cycle=CYCLE, max_probe_fraction=None,
                              history_dir=self.cache.parent / "history")
        short = self.choose([1.] * 3, steps=7)
        self.assertTrue(short["cache_written"])
        missed = self.choose([], steps=14, probe_budget_seconds=0.)
        self.assertEqual(missed["source"], "budget")
        self.assertNotEqual(short["history_key"], missed["history_key"])
        fresh = self.choose([1.] * 3, steps=14)
        reused = self.choose([], steps=112, probe_budget_seconds=0.)
        self.assertEqual(reused["source"], "cache")
        self.assertEqual(reused["history_key"], fresh["history_key"])
        self.assertEqual(reused["plan"]["step_cycle"]["counts"], [56, 56])
        # The coordinator fixture spends .125 per step, plus .25 in setup.
        self.assertEqual(reused["candidates"][0]["projected_seconds"], .25 + 112 * .125)
        for cycle in ((), CYCLE[::-1], (16, 128) * 7):
            other = self.choose([], steps=112, step_cycle=cycle, probe_budget_seconds=0.)
            self.assertEqual(other["source"], "budget")
            self.assertNotEqual(other["history_key"], fresh["history_key"])

    def test_missing_classes_never_seed_a_partial_ranking_or_block_manual_selection(self):
        self.policy = replace(self.policy, step_cycle=(8, 16, 32, 64, 128), max_probe_fraction=None)
        with patch.object(devices, "_read", side_effect=AssertionError):
            decision = self.choose([])
        self.assertEqual((decision["source"], decision["reason"]), ("budget", "incomplete_step_coverage"))
        self.assertEqual(decision["plan"]["completed_candidates"], 0)
        self.assertFalse(decision["plan"]["step_cycle"]["covered"])
        self.assertEqual(decision["candidates"], [])
        self.assertFalse(self.cache.exists())
        manual = self.choose([], fixed_ranks=(1,))
        self.assertEqual((manual["source"], manual["selected_ranks"]), ("manual", [1]))
