"""Exercise contiguous probe timing on a virtual clock without starting torch."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices, _selection_history as history
from forest_p._cluster_membership import _check_selection

if __package__:
    from . import test_probe_budget as budget
else:
    import test_probe_budget as budget


class ProbeWindowTests(unittest.TestCase):
    def setUp(self):
        self.policy = devices.AutoDevices(self.fail, 100, "test", repeats=6, probe_window_steps=2)

    def test_width_requires_equal_windows_and_identical_launch_contracts(self):
        default = replace(self.policy, probe_window_steps=1)
        self.assertNotIn("probe_window_steps", default.contract())
        self.assertNotIn("probe_window_steps", devices._probe_plan(default, 3))
        self.assertEqual(self.policy.contract()["probe_window_steps"], 2)
        with self.assertRaisesRegex(ValueError, "disagree"):
            _check_selection([dict(selection_v1=p.contract()) for p in (default, self.policy)])
        for invalid in (None, True, False, 0, -2, 1., "2", 3, 4, 6, 7):
            with self.subTest(width=invalid), self.assertRaisesRegex(ValueError, "probe_window_steps"):
                replace(self.policy, probe_window_steps=invalid)
        with self.assertRaisesRegex(ValueError, "step_cycle"):
            replace(self.policy, step_cycle=(1, 2))
        self.assertEqual(devices._probe_plan(self.policy, 3)["probe_steps"], 21)
        self.assertEqual(devices._probe_plan(self.policy, 3)["skip_reason"], "insufficient_amortization")

    def test_cold_sync_and_warm_boundaries_preserve_all_updates(self):
        calls, syncs, data = [], [], {}
        now = 0.

        def step(index):
            nonlocal now
            calls.append(index)
            now += index + 1

        def synchronize():
            nonlocal now
            syncs.append(len(calls))
            now += .25

        policy = replace(self.policy, probe=lambda ctx: nullcontext(step))
        torch = SimpleNamespace(mps=SimpleNamespace(synchronize=synchronize))
        store = SimpleNamespace(set=data.__setitem__, wait=self.assertTrue)
        ctx = SimpleNamespace(rank=0, world_size=1, device=SimpleNamespace(type="mps"), store=store)
        with (patch.object(devices, "require_torch", return_value=torch),
              patch.object(devices.time, "perf_counter", side_effect=lambda: now)):
            devices.measure_worker(ctx, policy)
            self.assertEqual(calls, list(range(7)))
            self.assertEqual(syncs, [0, 1, 3, 5, 7])
            self.assertEqual(json.loads(data["elapsed/0"]), [1.25, 5.25, 9.25, 13.25])
            self.assertEqual(float(data["runtime/0"]), 29.25)
            calls.clear()
            syncs.clear()
            devices.measure_worker(ctx, replace(policy, probe_window_steps=1))
            self.assertEqual(syncs, list(range(8)))
            self.assertEqual(json.loads(data["elapsed/0"]), [i + 1.25 for i in range(7)])

    def test_each_window_uses_slowest_rank_before_calculating_mean_and_mad(self):
        times = devices._trial_durations(self.policy, [[2., 8., 4., 12.], [3., 6., 10., 4.]])
        self.assertEqual(times, [3., 4., 4., 5., 5., 6., 6.])
        profile = dict(step_seconds=times, setup_seconds=1., ranks=[0])
        estimate = devices._score(self.policy, [profile])["candidates"][0]
        self.assertEqual(estimate["projected_seconds"], 1. + 3. + 99 * 5.)
        self.assertEqual(estimate["uncertainty_seconds"], 99.)
        self.assertEqual(sum(times), 3. + 8. + 10. + 12.)

    def test_malformed_worker_must_not_hide_behind_a_slower_valid_peer(self):
        valid = [2., 4., 4., 4.]
        for bad in (None, "1234", [], valid[:-1], valid * 2, [True, 4., 4., 4.],
                    [1., 0., 1., 1.], [1., 2., 2., -1.], [1., 2., float("nan"), 1.], [float("inf")] * 4):
            with self.subTest(values=bad), self.assertRaisesRegex(ValueError, "worker timings"):
                devices._trial_durations(self.policy, [valid, bad])


class ProbeWindowLaunchTests(unittest.TestCase):
    choose = budget.ProbeBudgetTests.choose

    def setUp(self):
        # Virtual workers return four totals, one cold and three warm.
        budget.ProbeBudgetTests.setUp(self)
        self.policy = replace(self.policy, repeats=12, probe_window_steps=4,
                              history_dir=self.cache.parent / "history", max_probe_fraction=None)

    def test_one_step_windows_do_not_reuse_wrapped_samples_across_lengths(self):
        self.policy = replace(self.policy, repeats=3, probe_window_steps=1)
        short = self.choose([1.] * 3, steps=2)
        self.assertTrue(short["cache_written"])
        self.assertEqual(self.choose([], steps=2, probe_budget_seconds=0.)["source"], "cache")
        for length in (1, 3, 4, 384):
            for mode in ("optimistic", "median"):
                with self.subTest(length=length, mode=mode):
                    row = self.choose([], steps=length, probe_budget_seconds=0., probe_payback=mode)
                    self.assertEqual(row["source"], "budget")
                    self.assertEqual(row["history_key"], short["history_key"])
        complete = self.choose([1.] * 3, steps=4)
        self.assertEqual(len(list(self.cache.glob("*.json"))), 2)
        long = self.choose([], steps=384, probe_budget_seconds=0., probe_payback="median")
        self.assertEqual(long["source"], "cache")
        self.assertEqual(complete["history_key"], long["history_key"])
        self.assertEqual(self.choose([], steps=2, probe_budget_seconds=0.)["history_key"], short["history_key"])

    def test_legacy_cache_without_any_span_is_not_evidence_for_a_full_probe(self):
        self.policy = replace(self.policy, repeats=3, probe_window_steps=1)
        original = devices._digest
        legacy = []

        def record(value):
            digest = original(value)
            if isinstance(value, tuple) and value[0] == "v4":
                legacy.append(digest)
            return digest

        with patch.object(devices, "_digest", side_effect=record):
            self.choose([1.] * 3, steps=2)
        current, = self.cache.glob("*.json")
        old, = legacy
        previous = self.cache / (old + ".json")
        current.replace(previous)
        for steps in (2, 4, 384):
            self.assertEqual(self.choose([], steps=steps, probe_budget_seconds=0.)["source"], "budget")
        self.assertTrue(previous.is_file())

    def test_cache_reprices_per_step_means_and_isolates_width_and_wrapping(self):
        first = self.choose([1.] * 3)
        plan = first["plan"]
        self.assertEqual(plan["probe_window_steps"], 4)
        self.assertEqual(plan["probe_steps"], 39)
        self.assertEqual(plan["probe_timing"][0]["step_seconds"], [.125] + [.125 / 4] * 12)
        self.assertEqual(first["candidates"][0]["setup_seconds"], .25)
        second = self.choose([], steps=1024, probe_budget_seconds=0.)
        self.assertEqual(second["source"], "cache")
        self.assertEqual(second["candidates"][0]["projected_seconds"], .25 + .125 + 1023 * .125 / 4)
        self.assertEqual(first["history_key"], second["history_key"])
        for options in (dict(probe_window_steps=1), dict(probe_window_steps=3), dict(steps=12), dict(steps=2)):
            miss = self.choose([], probe_budget_seconds=0., **options)
            self.assertEqual(miss["source"], "budget")
            self.assertNotEqual(miss["history_key"], first["history_key"])
        manual = self.choose([], fixed_ranks=(1,))
        self.assertEqual((manual["source"], manual["selected_ranks"]), ("manual", [1]))
        path, = self.cache.glob("*.json")
        contents = json.loads(path.read_bytes())
        contents["profiles"][0]["step_seconds"][4] += 1.
        path.write_text(json.dumps(contents))
        self.assertEqual(self.choose([], probe_budget_seconds=0.)["source"], "budget")

    def test_budget_stops_between_trials_without_caching_partial_windows(self):
        decision = self.choose([3.])
        self.assertEqual(decision["source"], "budget")
        self.assertEqual(decision["plan"]["completed_candidates"], 1)
        self.assertEqual(decision["plan"]["probe_timing"][0]["wall_seconds"], 3.)
        self.assertFalse(decision["cache_written"])
        self.assertEqual(decision["candidates"], [])

    @unittest.skipUnless(find_spec("sqlite3"), "History requires sqlite3")
    def test_history_receipt_guard_and_votes_reject_unequal_expanded_means(self):
        trial = self.choose([1.] * 3)
        policy = self.policy
        expected = trial["candidates"][0]["projected_seconds"]
        key = trial["history_key"]
        groups = [p["ranks"] for p in trial["candidates"]]
        args = (policy.history_dir, key, 1024, groups)
        settings = dict(repeats=policy.repeats, probe_window_steps=4)
        for _ in range(2):
            receipt = devices.record_result(policy, trial, 0., finished=expected)
            self.assertTrue(receipt["full_calibration"])
        trials = history.calibration_profiles(*args, **settings)
        self.assertEqual(len(trials), 2)
        self.assertIsNotNone(history.calibration_prior(*args, probe_window_steps=4))
        guard = dict(max_age_seconds=3600., min_gain=.05, cached_winner=None,
                     reuse_first_batch=False, age_from_probe=True)
        _, votes, costs = history.inspect_with_calibrations(*args, **settings, **guard)
        self.assertEqual(votes, trials)
        self.assertEqual(costs, [(512, 3.)] * 2)

        # Simulate a damaged calibration in storage, keeping formal controls valid.
        damaged = deepcopy(trials[-1][1])
        damaged["candidates"][0]["step_seconds"][-1] *= 2
        self.assertTrue(history.record(policy.history_dir, key, policy.steps, [0], source="measured",
                                       elapsed_seconds=expected, calibration=damaged))
        self.assertEqual(history.calibration_profiles(*args, **settings), [])
        self.assertIsNone(history.calibration_prior(*args, probe_window_steps=4))
        _, votes, costs = history.inspect_with_calibrations(*args, **settings, **guard)
        self.assertEqual((votes, costs), ([], []))
        trial["candidates"][0]["step_seconds"][2] *= 2
        receipt = devices.record_result(policy, trial, 0., finished=expected)
        self.assertEqual(receipt["status"], "recorded")
        self.assertFalse(receipt["full_calibration"])
