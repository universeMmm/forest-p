"""Failure and drift apply across budgets, but training controls retain their original length."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices, _selection_history as history

if __package__:
    from . import test_probe_budget as budget
else:
    import test_probe_budget as budget


KEY = "34" * 32
GROUPS = ((0,), (1,), (0, 1))
TRIAL = dict(seconds=4., candidates=[
    dict(ranks=list(group), setup_seconds=.5, step_seconds=[.1] * 4) for group in GROUPS
])


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class HistoryBarrierTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.now = 1000.
        clock = patch.object(history.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def save(self, steps=256, ranks=(0,), source="measured", elapsed=10., predicted=10., **kwargs):
        self.assertTrue(history.record(self.path, KEY, steps, ranks, source=source,
                                       elapsed_seconds=elapsed, predicted_seconds=predicted,
                                       calibration=TRIAL if source == "measured" else None, **kwargs))

    def read(self, steps=256, *, cached_at=None, cached_winner=None, age=3600.):
        args = self.path, KEY, steps, GROUPS
        options = dict(cached_at=cached_at, cached_winner=cached_winner, min_gain=.05,
                       max_age_seconds=age, reuse_first_batch=True)
        current = history.inspect(*args, **options)
        controls, trials = history.inspect_calibration_samples(*args, repeats=3, **options)
        snapshot, votes, costs = history.inspect_with_calibrations(*args, repeats=3, age_from_probe=True, **options)
        self.assertEqual(controls, current)
        self.assertEqual(snapshot, current)
        self.assertEqual(votes, trials if len(trials) >= 2 else [])
        self.assertEqual(costs, [(n, trial["seconds"]) for n, trial in trials])
        self.assertEqual(votes, history.calibration_profiles(*args, repeats=3, max_age_seconds=age))
        return controls, len(trials)

    def test_cross_budget_failure_discards_preceding_controls_and_first_batches(self):
        for _ in range(3):
            self.save()
            self.save(ranks=(0, 1), source="manual", elapsed=7.,
                      first_batch=dict(allocations=[16, 16], times_s=[.4, 1.]))
        before, count = self.read()
        self.assertEqual((before["recommended_ranks"], count), ([0, 1], 3))
        self.assertEqual(before["observations"][1]["partition"]["reason"], "stable_bottleneck")
        self.now += 30
        self.save(64, ranks=(0, 1), source="cache", error=TimeoutError())
        failed, count = self.read()
        self.assertEqual((failed["reason"], failed["observations"], count), ("recent_failure", [], 0))
        self.assertTrue(self.read(512)[0]["invalidate"])
        self.assertEqual(self.read(64)[0]["observations"][0]["failures"], 1)
        self.save(source="manual")
        self.save(ranks=(0, 1), source="budget", elapsed=14.)
        self.assertTrue(self.read()[0]["invalidate"])
        self.now += 30
        self.save(32)
        fresh, count = self.read()
        self.assertFalse(fresh["invalidate"])
        self.assertEqual(count, 1)
        self.assertEqual([r["runs"] for r in fresh["observations"]], [1, 1])
        self.assertIsNone(fresh["observations"][1]["first_batch"])
        self.assertIsNone(fresh["recommended_ranks"])
        for _ in range(2):
            self.save(source="manual")
            self.save(ranks=(0, 1), source="manual", elapsed=14.)
        self.assertEqual(self.read()[0]["recommended_ranks"], [0])

    def test_strikes_follow_the_group_across_budgets_and_repeated_probes(self):
        for actual in (15., 5.):
            self.save()
            self.save(elapsed=actual)
            self.save(64, ranks=(1,), source="cache", elapsed=actual)
            self.assertFalse(self.read()[0]["invalidate"])
            self.save(64, elapsed=actual)
            for length in (64, 256):
                current, count = self.read(length)
                self.assertEqual((current["reason"], count), ("prediction_drift", 0))
            self.save(256, elapsed=actual)
            self.assertTrue(self.read()[0]["invalidate"])
            self.save(128)
            current, count = self.read()
            self.assertFalse(current["invalidate"])
            self.assertEqual((current["observations"], count), ([], 1))

    def test_same_budget_measured_misses_do_not_reset_each_other(self):
        for n in range(3):
            self.save(elapsed=16.)
            self.assertEqual(self.read()[0]["invalidate"], n > 0)
        self.save()
        current, count = self.read()
        self.assertEqual((current["invalidate"], current["observations"][0]["runs"], count), (False, 1, 1))

    def test_intermediate_healthy_prediction_clears_the_strike_without_becoming_a_vote(self):
        self.save(source="cache", elapsed=16.)
        self.save(128, source="cache")
        self.save(source="cache", elapsed=16.)
        current, _ = self.read()
        self.assertFalse(current["invalidate"])
        self.assertEqual(current["observations"][0]["runs"], 2)

    def test_recovery_does_not_restore_old_or_undated_cache_veto(self):
        self.save(64, source="manual", error=ValueError())
        self.now = 1100.
        self.save(128)
        for _ in range(3):
            self.save(source="manual")
            self.save(ranks=(0, 1), source="manual", elapsed=8.)
        for stamp in (None, 999., 1000., 1101., float("nan")):
            current, _ = self.read(cached_winner=[1], cached_at=stamp)
            self.assertTrue(current["discard_cache"])
            self.assertEqual(current["recommended_ranks"], [0, 1])
        fresh, _ = self.read(cached_winner=[1], cached_at=1001.)
        self.assertNotIn("discard_cache", fresh)
        self.assertEqual(fresh["reason"], "insufficient_cached_winner_history")

    def test_expired_barrier_cannot_disqualify_a_newer_cache_or_revive_an_expired_one(self):
        self.save(64, error=RuntimeError())
        self.now = 1011.
        self.save(source="manual")
        current, _ = self.read(cached_winner=[0], cached_at=1001., age=10.)
        self.assertFalse(current["invalidate"])
        self.assertNotIn("discard_cache", current)
        expired, _ = self.read(cached_winner=[0], cached_at=1000., age=10.)
        self.assertTrue(expired["discard_cache"])


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class CacheBarrierTests(unittest.TestCase):
    choose = budget.ProbeBudgetTests.choose

    def setUp(self):
        budget.ProbeBudgetTests.setUp(self)
        self.policy = replace(self.policy, history_dir=self.cache.parent / "history", steps=256,
                              probe_budget_seconds=0., inline_single=False)

    def collect(self, **changes):
        policy = replace(self.policy, **changes)
        # Distinct setup costs keep the best singleton outside the noise margin.
        row = self.choose([.75, 3., 2.], probe_budget_seconds=60., max_probe_fraction=None, **changes)
        self.assertTrue(devices.record_result(policy, row, 0., finished=policy.steps / 8 + .25)["full_calibration"])
        return row

    def test_failed_recalibration_protects_other_budgets_and_cache_directories(self):
        with patch.object(devices.time, "time", return_value=1000.):
            self.collect()
            self.assertEqual(self.choose([])["source"], "cache")
        old, = self.cache.glob("*.json")
        original = old.read_bytes()
        with patch.object(devices.time, "time", return_value=1050.):
            failed = self.choose([.75, 3., 2.], steps=64, cache_dir=None, max_probe_fraction=None,
                                 probe_budget_seconds=60.)
            devices.record_result(replace(self.policy, steps=64), failed, 0., error=RuntimeError(), finished=1.)
            for strict in (False, True):
                after = self.choose([], require_calibration_agreement=strict)
                self.assertEqual((after["source"], after["history"]["reason"]), ("budget", "recent_failure"))
            self.assertEqual(self.choose([], fixed_ranks=(0, 1))["source"], "manual")
        with patch.object(devices.time, "time", return_value=1100.):
            fresh = self.cache.parent / "other"
            self.collect(cache_dir=fresh, steps=64)
            after = self.choose([])
            self.assertEqual(after["source"], "budget")
            self.assertTrue(after["history"]["discard_cache"])
            self.assertFalse(after["history"]["invalidate"])
            self.assertEqual(self.choose([], cache_dir=fresh)["source"], "cache")
            self.collect(cache_dir=None, steps=128)
            strict = self.choose([], require_calibration_agreement=True)
            self.assertEqual((strict["source"], strict["plan"]["profile_reuse"]["cache_status"]),
                             ("profiles", "miss"))
        self.assertEqual(old.read_bytes(), original)

    def test_discarded_hit_uses_recovery_costs_for_median_and_guard_in_one_snapshot(self):
        with patch.object(devices.time, "time", return_value=1000.):
            key = self.collect()["history_key"]
        old, = self.cache.glob("*.json")
        original = old.read_bytes()
        with patch.object(devices.time, "time", return_value=1050.):
            self.assertTrue(history.record(self.policy.history_dir, key, 128, (0,), source="cache",
                                           elapsed_seconds=1., error=RuntimeError()))
        with patch.object(devices.time, "time", return_value=1100.):
            # A fresh comparison makes the CPU 2.25 s faster than the fallback.
            # Leave the pre-failure file in place to exercise the cache hit.
            fresh = self.choose([3., .75, 2.], steps=64, cache_dir=None, max_probe_fraction=None,
                                probe_budget_seconds=60.)
            self.assertEqual(fresh["selected_ranks"], [1])
            saved = devices.record_result(replace(self.policy, steps=64), fresh, 0., finished=8.25)
            self.assertTrue(saved["full_calibration"])
            for repeats in (1, 3):
                with self.subTest(expected_runs=repeats), patch.object(
                        history, "_launch_window", wraps=history._launch_window) as lookup:
                    row = self.choose([] if repeats == 1 else [3.], probe_payback="median",
                                      expected_runs=repeats, guard_probe_budget=True, probe_budget_seconds=6.)
                    self.assertEqual(lookup.call_count, 1)
                    self.assertTrue(row["history"]["discard_cache"])
                    self.assertEqual(row["source"], "budget")
                    plan = row["plan"]
                    self.assertEqual(plan["cost_source"], "history")
                    self.assertEqual(plan["cost_prior"]["source_steps"], [64])
                    self.assertEqual((plan["probe_cost_seconds"], plan["saving_per_run_seconds"]), (5.75, 2.25))
                    if repeats == 1:
                        self.assertEqual(row["reason"], "estimated_cost_exceeds_savings")
                        self.assertEqual(plan["completed_candidates"], 0)
                    else:
                        self.assertEqual(plan["probe_history"]["source_steps"], [64])
                        self.assertEqual(plan["probe_history"]["decision"], "run")
                        self.assertEqual(row["reason"], "estimated_probe_over_budget")
                        self.assertEqual(plan["completed_candidates"], 1)
            # Explicit calibration bypasses payback but not the seconds guard.
            forced = self.choose([], max_probe_fraction=None, probe_payback="median",
                                 probe_budget_seconds=3., guard_probe_budget=True)
            self.assertEqual(forced["reason"], "historical_probe_over_budget")
            self.assertEqual(forced["plan"]["probe_history"]["source_steps"], [64])
        self.assertEqual(old.read_bytes(), original)

    def test_two_misses_at_other_lengths_disable_a_cached_comparison(self):
        with patch.object(devices.time, "time", return_value=1000.):
            key = self.collect()["history_key"]
        for n, steps in enumerate((64, 128)):
            with patch.object(devices.time, "time", return_value=1100. + n * 100):
                self.assertTrue(history.record(self.policy.history_dir, key, steps, (0,), source="cache",
                                               elapsed_seconds=steps / 8, predicted_seconds=steps / 16))
                row = self.choose([])
                self.assertEqual(row["source"], "budget" if n else "cache")
                self.assertEqual(row["history"].get("discard_cache", False), bool(n))
                if n:
                    self.assertEqual(row["history"]["reason"], "prediction_drift")
                    self.assertEqual(row["plan"]["completed_candidates"], 0)
