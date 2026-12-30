"""Wall-time admission and model scoring must use different clocks for inline jobs."""

from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p._cluster_membership import ClusterMembership, ClusterRank, _check_selection


class ProbeBudgetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name) / "cache"
        self.policy = devices.AutoDevices(self.fail, 512, "budget", cache_dir=self.cache, inline_single=True,
                                          guard_probe_budget=True, probe_budget_seconds=6.)
        self.pool = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "a", "mps"), ClusterRank(1, 1, 0, "a", "cpu")))

    def choose(self, walls, *, barrier=0., **settings):
        times = iter(walls)
        policy = replace(self.policy, **settings)
        now, keys = [0.], {}

        def write(key, value):
            keys[key] = value.encode() if isinstance(value, str) else value

        def run(candidate, phase):
            now[0] += next(times)
            for rank in range(candidate.world_size):
                write(f"{phase}/workers/elapsed/{rank}", "[0.125,0.125,0.125,0.125]")
                write(f"{phase}/workers/runtime/{rank}", "0.75")

        def wait(request):
            self.assertTrue(all(k in keys for k in request))
            if request[0].startswith("selection/trial/") and "/host/" in request[0]:
                now[0] += barrier

        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        with (patch.object(devices, "require_torch", return_value=stub),
              patch.object(devices, "detect_environment", return_value={}),
              patch.object(devices.time, "perf_counter", side_effect=lambda: now[0])):
            result = devices.select(self.pool, policy, SimpleNamespace(set=write, get=keys.__getitem__),
                                    run, wait, ()).selection
        self.assertEqual(list(times), [])
        return result

    def test_guard_requires_explicit_seconds_and_matching_contract(self):
        for bad in (None, 0, 1, "true"):
            with self.assertRaises(ValueError):
                replace(self.policy, guard_probe_budget=bad)
        with self.assertRaisesRegex(ValueError, "probe_budget_seconds"):
            replace(self.policy, probe_budget_seconds=None)
        old = replace(self.policy, guard_probe_budget=False).contract()
        self.assertNotIn("guard_probe_budget", old)
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=old), dict(selection_v1=self.policy.contract())])

    def test_forecast_tolerance_requires_matching_guards_and_a_positive_budget(self):
        field = "probe_forecast_tolerance_seconds"
        for value in (None, True, False, "1", -1., math.nan, math.inf, 6.01, 10**500):
            with self.assertRaisesRegex(ValueError, field):
                replace(self.policy, probe_forecast_tolerance_seconds=value)
        for kwargs in (dict(guard_probe_budget=False), dict(probe_budget_seconds=0.)):
            with self.assertRaisesRegex(ValueError, field):
                replace(self.policy, probe_forecast_tolerance_seconds=1., **kwargs)
        self.assertNotIn(field, self.policy.contract())
        self.assertNotIn(field, devices._probe_plan(self.policy, 3))
        self.assertEqual(replace(self.policy, probe_forecast_tolerance_seconds=0).contract(), self.policy.contract())
        enabled = replace(self.policy, probe_forecast_tolerance_seconds=1.)
        self.assertEqual(enabled.contract()[field], 1.)
        for other in (self.policy, replace(enabled, probe_forecast_tolerance_seconds=2.)):
            with self.assertRaisesRegex(ValueError, "disagree"):
                _check_selection([dict(selection_v1=enabled.contract()), dict(selection_v1=other.contract())])

    def test_rounded_forecasts_allow_one_ulp_but_elapsed_deadline_is_exact(self):
        budget = .3
        plan = devices._probe_plan(replace(self.policy, probe_budget_seconds=budget), 3)
        plan.update(probe_timing=[dict(wall_seconds=.1)], budget_guard=dict(checks=[]))
        self.assertEqual(.1 + 2 * .1, math.nextafter(budget, math.inf))
        self.assertTrue(devices._admit_trial(plan, .1, 2))
        self.assertFalse(devices._admit_trial(plan, budget, 2))
        self.assertEqual(plan["budget_guard"]["checks"][-1]["decision"], "exhausted")
        slower = .1 + 2 * math.ulp(.1)
        self.assertEqual(slower * 3, budget + 2 * math.ulp(budget))
        plan["probe_timing"][0]["wall_seconds"] = slower
        self.assertFalse(devices._admit_trial(plan, slower, 2))
        self.assertEqual(plan["skip_reason"], "estimated_probe_over_budget")

    def test_rounded_history_ties_and_extreme_costs(self):
        for ulps, expected in ((1, "run"), (2, "skip")):
            plan = devices._probe_plan(replace(self.policy, probe_budget_seconds=.3), 3)
            devices._guard_start(plan, [(128, .45 + ulps * math.ulp(.45))])
            self.assertEqual(plan["probe_history"]["decision"], expected)
        plan = devices._probe_plan(replace(self.policy, probe_budget_seconds=10**19), 3)
        devices._guard_start(plan, [(128, 10**500)])
        self.assertNotIn("probe_history", plan)
        self.assertTrue(devices._forecast_exceeds_budget(plan, 10**19 + 1))

    def test_tolerance_recovers_borderline_forecast_without_changing_cache_identity(self):
        stopped = self.choose([2.25], probe_forecast_tolerance_seconds=.74)
        self.assertEqual(stopped["reason"], "estimated_probe_over_budget")
        self.assertFalse(self.cache.exists())
        result = self.choose([2.25, 1.5, 2.25], probe_forecast_tolerance_seconds=.75)
        self.assertEqual(result["source"], "measured")
        self.assertEqual(result["plan"]["probe_forecast_tolerance_seconds"], .75)
        self.assertEqual(result["plan"]["budget_guard"]["checks"][1],
                         dict(elapsed_seconds=2.25, remaining_candidates=2, estimated_seconds=4.5, decision="run"))
        self.assertEqual(result["plan"]["overrun_seconds"], 0.)
        self.assertEqual(self.choose([])["source"], "cache")

    def test_tolerance_cannot_extend_elapsed_deadline_or_hide_overruns(self):
        for extra in (0., .125):
            result = self.choose([2.25, 3.75 + extra], probe_forecast_tolerance_seconds=6.)
            self.assertEqual(result["reason"], "seconds_budget_exhausted")
            self.assertEqual(result["plan"]["overrun_seconds"], extra)
            self.assertEqual(result["candidates"], [])
            self.assertFalse(self.cache.exists())
        result = self.choose([2.25, 2.25, 3.5], probe_forecast_tolerance_seconds=.75)
        self.assertEqual(result["source"], "measured")
        self.assertEqual(result["plan"]["overrun_seconds"], 2.)

    def test_tolerance_preserves_fixed_choices_and_explicit_limits(self):
        for kwargs, reason in (
            (dict(fixed_ranks=(1,)), "explicit_group"),
            (dict(probe_cost_seconds=math.nextafter(6., math.inf)), "seconds_budget_exceeded"),
            (dict(probe_cost_seconds=5., saving_per_run_seconds=5.), "estimated_cost_exceeds_savings"),
            (dict(steps=4), "probe_budget_exceeded"),
        ):
            result = self.choose([], probe_forecast_tolerance_seconds=1., **kwargs)
            self.assertEqual(result["reason"], reason)
            self.assertNotIn("probe_timing", result["plan"])
            self.assertNotIn("probe_history", result["plan"])
            self.assertFalse(result["cache_written"])

    def test_budget_charges_spawn_and_wait_instead_of_inline_runtime(self):
        row = self.choose([2], barrier=.5)
        plan = row["plan"]
        self.assertEqual(row["source"], "budget")
        self.assertEqual(row["reason"], "estimated_probe_over_budget")
        self.assertEqual(row["selected_ranks"], [0])
        self.assertEqual(row["candidates"], [])
        self.assertFalse(row["cache_written"])
        self.assertFalse(self.cache.exists())
        self.assertEqual(plan["probe_timing"], [dict(ranks=[0], elapsed_before_seconds=0., wall_seconds=2.5,
                                                     modeled_seconds=.75, step_seconds=[.125]*4)])
        self.assertEqual(plan["budget_guard"]["checks"], [
            dict(elapsed_seconds=0., remaining_candidates=3, estimated_seconds=None, decision="run"),
            dict(elapsed_seconds=2.5, remaining_candidates=2, estimated_seconds=5., decision="estimated_over_budget")])

    def test_equal_forecast_is_admitted_and_fastest_wall_updates(self):
        row = self.choose([2., 1., 2.], barrier=0.)
        self.assertEqual(row["source"], "measured")
        self.assertTrue(row["cache_written"])
        self.assertEqual([c["estimated_seconds"] for c in row["plan"]["budget_guard"]["checks"]], [None, 4., 1.])
        self.assertEqual([c["setup_seconds"] for c in row["candidates"]], [.25, .25, 1.5])
        for enabled in (True, False):
            cached = self.choose([], guard_probe_budget=enabled, probe_budget_seconds=0.)
            self.assertEqual(cached["source"], "cache")
            self.assertEqual(cached["selected_ranks"], row["selected_ranks"])
            self.assertNotIn("budget_guard", cached["plan"])
            self.assertNotIn("probe_timing", cached["plan"])

    def test_guard_compares_forecast_again_after_expensive_second_trial(self):
        row = self.choose([1.5, 3.5])
        checks = row["plan"]["budget_guard"]["checks"]
        self.assertEqual(checks[-1], dict(elapsed_seconds=5., remaining_candidates=1,
                                         estimated_seconds=1.5, decision="estimated_over_budget"))
        self.assertEqual(row["plan"]["completed_candidates"], 2)
        self.assertFalse(row["cache_written"])

    def test_elapsed_deadline_precedes_estimate_and_started_jobs_may_overrun(self):
        exhausted = self.choose([7.])
        self.assertEqual(exhausted["reason"], "seconds_budget_exhausted")
        self.assertEqual(exhausted["plan"]["budget_guard"]["checks"][-1]["decision"], "exhausted")
        complete = self.choose([1., 1., 5.])
        self.assertEqual(complete["source"], "measured")
        self.assertEqual(complete["plan"]["overrun_seconds"], 1.)

    def test_off_by_default_and_bypassed_paths(self):
        legacy = self.choose([3., 4.], guard_probe_budget=False)
        self.assertNotIn("budget_guard", legacy["plan"])
        self.assertEqual(legacy["reason"], "seconds_budget_exhausted")
        self.assertEqual([p["wall_seconds"] for p in legacy["plan"]["probe_timing"]], [3., 4.])
        for opts, expected in ((dict(probe_budget_seconds=0.), "budget"), (dict(fixed_ranks=(1,)), "manual"),
                               (dict(probe_cost_seconds=8.), "budget")):
            row = self.choose([], **opts)
            self.assertEqual(row["source"], expected)
            self.assertNotIn("probe_timing", row["plan"])
            self.assertNotIn("budget_guard", row["plan"])

    def collect(self, steps=128, wall=4., **settings):
        from importlib.util import find_spec
        if find_spec("sqlite3") is None:
            self.skipTest("optional sqlite3 unavailable")
        self.policy = replace(self.policy, history_dir=self.cache.parent / "history", cache_dir=None)
        row = self.choose([wall] * 3, steps=steps, max_probe_fraction=None,
                          probe_budget_seconds=60., **settings)
        self.assertEqual(row["source"], "measured")
        receipt = devices.record_result(replace(self.policy, steps=steps), row, 0., finished=.25 + steps / 8)
        self.assertEqual(receipt["status"], "recorded")
        self.assertEqual(receipt["full_calibration"], steps > self.policy.repeats)
        return row

    def test_one_complete_calibration_can_veto_a_probe_but_cannot_vote(self):
        self.collect(cache_dir=self.cache)
        self.assertEqual(self.choose([], cache_dir=self.cache)["source"], "cache")
        strict = self.choose([], cache_dir=self.cache, require_calibration_agreement=True)
        reuse = strict["plan"]["profile_reuse"]
        self.assertEqual((reuse["reason"], reuse["runs"]), ("insufficient_profiles", 0))
        fresh = self.cache.parent / "uncached"
        forced = self.choose([], cache_dir=fresh, max_probe_fraction=None)
        for row in (strict, forced):
            self.assertEqual((row["source"], row["reason"]), ("budget", "historical_probe_over_budget"))
            self.assertEqual((row["selected_ranks"], row["candidates"], row["cache_written"]), ([0], [], False))
            plan = row["plan"]
            self.assertEqual(plan["completed_candidates"], 0)
            self.assertEqual(plan["probe_history"], dict(runs=1, source_steps=[128], minimum_seconds=12.,
                                                         estimated_seconds=8., decision="skip"))
            self.assertNotIn("probe_timing", plan)
            self.assertNotIn("budget_guard", plan)
        self.assertFalse(fresh.exists())
        receipt = devices.record_result(self.policy, forced, 0., finished=64.)
        self.assertEqual(receipt, dict(status="recorded", reason="committed", full_calibration=False))
        self.assertEqual(self.choose([])["plan"]["probe_history"]["runs"], 1)

    def test_minimum_cost_can_admit_equal_budget_then_live_guard_still_applies(self):
        self.collect(128, 3.)
        self.collect(256, 5.)
        row = self.choose([3.], max_probe_fraction=None)
        self.assertEqual(row["plan"]["probe_history"], dict(runs=2, source_steps=[128, 256], minimum_seconds=9.,
                                                            estimated_seconds=6., decision="run"))
        self.assertEqual((row["reason"], row["plan"]["completed_candidates"]), ("estimated_probe_over_budget", 1))

    def test_historical_tolerance_matches_live_threshold_and_keeps_evidence(self):
        observed = self.collect(wall=3.5, cache_dir=self.cache)
        self.assertEqual(self.choose([], cache_dir=self.cache, probe_forecast_tolerance_seconds=1.)["source"], "cache")
        refused = self.choose([], max_probe_fraction=None, probe_forecast_tolerance_seconds=.99)
        self.assertEqual(refused["reason"], "historical_probe_over_budget")
        self.assertEqual(refused["history_key"], observed["history_key"])
        admitted = self.choose([2.5], max_probe_fraction=None, probe_forecast_tolerance_seconds=1.)
        self.assertEqual(admitted["history_key"], observed["history_key"])
        self.assertEqual(admitted["plan"]["probe_history"], dict(runs=1, source_steps=[128], minimum_seconds=10.5,
                                                                  estimated_seconds=7., decision="run"))
        self.assertEqual(admitted["reason"], "estimated_probe_over_budget")
        self.assertEqual(admitted["plan"]["completed_candidates"], 1)

    def test_history_never_overrides_explicit_policy_or_changed_workload(self):
        self.collect()
        for opts in (dict(guard_probe_budget=False), dict(probe_cost_seconds=1.), dict(local_workload="other"),
                     dict(steps=3, max_probe_fraction=None), dict(max_candidates=2)):
            with self.subTest(opts=opts):
                row = self.choose([1.] * opts.get("max_candidates", 3), **opts)
                self.assertEqual(row["source"], "measured")
                self.assertNotIn("probe_history", row["plan"])
        for opts in (dict(fixed_ranks=(1,)), dict(probe_budget_seconds=0.)):
            self.assertNotIn("probe_history", self.choose([], **opts)["plan"])

    def test_failure_clock_rollback_and_formal_training_age_prevent_veto(self):
        with patch.object(devices.time, "time", return_value=1000.):
            self.collect()
            # A just-committed row follows 16.25 s of actual training.
            self.assertNotIn("probe_history", self.choose([3.], max_age_seconds=15.)["plan"])
            self.assertEqual(self.choose([])["reason"], "historical_probe_over_budget")
        with patch.object(devices.time, "time", return_value=1001.):
            manual = self.choose([], steps=256, fixed_ranks=(1,))
            devices.record_result(replace(self.policy, steps=256), manual, 0., error=TimeoutError(), finished=1.)
        # Filtering future rows out of SQL would hide the failure and revive the old veto.
        for now in (1000., 1002.):
            with patch.object(devices.time, "time", return_value=now):
                self.assertNotIn("probe_history", self.choose([3.])["plan"])

    def test_mismatched_or_wrapped_measurement_invalidates_older_cost_evidence(self):
        row = self.collect()
        reversed_groups = dict(row, candidates=row["candidates"][::-1])
        devices.record_result(replace(self.policy, steps=128), reversed_groups, 0., finished=16.)
        self.assertNotIn("probe_history", self.choose([3.])["plan"])
        self.collect()
        self.collect(3)
        self.assertNotIn("probe_history", self.choose([3.])["plan"])

    def test_guard_rejects_expired_paired_costs_even_when_just_committed(self):
        with patch.object(devices.time, "time", return_value=1000.):
            self.collect()
            self.collect()
            # Each complete comparison predates its commit by 16.25 seconds.
            row = self.choose([3.], max_age_seconds=15.)
            self.assertEqual(row["reason"], "estimated_probe_over_budget")
            self.assertNotIn("cost_prior", row["plan"])
            self.assertNotIn("probe_history", row["plan"])
            fresh = self.choose([], max_age_seconds=16.25)
            self.assertEqual(fresh["plan"]["cost_prior"]["runs"], 2)
            self.assertEqual(fresh["reason"], "seconds_budget_exceeded")

    def test_expired_clock_jump_neither_blocks_a_new_window_nor_revives_old_costs(self):
        with patch.object(devices.time, "time", return_value=1000.):
            self.collect()
        with patch.object(devices.time, "time", return_value=900.):
            older = self.choose([], steps=256, fixed_ranks=(1,))
            devices.record_result(replace(self.policy, steps=256), older, 0., error=TimeoutError(), finished=1.)
        with patch.object(devices.time, "time", return_value=1001.):
            # The latest commit has already expired. Do not reach across it.
            row = self.choose([3.], max_age_seconds=60.)
            self.assertNotIn("probe_history", row["plan"])
            self.assertEqual(self.choose([3.])["history"]["reason"], "history_clock_rollback")
        with patch.object(devices.time, "time", return_value=2000.):
            self.collect()
        with patch.object(devices.time, "time", return_value=2001.):
            fresh = self.choose([], max_age_seconds=60.)
            self.assertEqual(fresh["plan"]["probe_history"]["runs"], 1)
            self.assertEqual(fresh["reason"], "historical_probe_over_budget")

    def test_expired_fast_sample_cannot_mask_fresh_cost_and_drift_clears_it(self):
        from forest_p import _selection_history as history

        with patch.object(devices.time, "time", return_value=1000.):
            self.collect(128, 1.)
            row = self.collect(64, 4.)
            # The 128-step record took 16.25 s to train, the recent one 8.25 s.
            decision = self.choose([], max_age_seconds=15.)
            self.assertEqual(decision["plan"]["probe_history"]["source_steps"], [64])
            self.assertNotIn("cost_prior", decision["plan"])
            for n in (65, 90):
                self.assertTrue(history.record(self.policy.history_dir, row["history_key"], n, (1,),
                                               source="cache", elapsed_seconds=2., predicted_seconds=1.))
            after = self.choose([3.], max_age_seconds=15.)
            self.assertNotIn("probe_history", after["plan"])
            self.assertEqual(after["reason"], "estimated_probe_over_budget")
