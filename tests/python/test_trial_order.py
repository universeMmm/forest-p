"""Controlled probe clocks for local singletons, independent of the host GPU."""

from contextlib import closing
from dataclasses import replace
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p import _selection_history as history
from forest_p._cluster_membership import ClusterMembership, ClusterRank, _check_selection
from forest_p._selection_explanation import completed
from forest_p.training import TrainingJob


POOL = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "a", "mps"), ClusterRank(1, 1, 0, "a", "cpu")))
# Wall time, in-worker runtime, synchronized cold step and three warm steps.
CPU = (.020, .016, [.005, .003, .003, .003])
MPS = (.200, .195, [.140, .015, .013, .017])


class TrialOrderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=512, batch_size=7)
        self.policy = devices.AutoDevices(
            job.probe, job.steps, "copy", inline_single=True, local_single_trials=True,
            cache_dir=self.root / "cache", history_dir=self.root / "history",
            explain_selection=True, probe_budget_seconds=1.)
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        for guard in (patch.object(devices, "require_torch", return_value=torch),
                      patch.object(devices, "detect_environment", return_value={}),
                      patch("forest_p._experiment_context.context_key", return_value="stable")):
            guard.start()
            self.addCleanup(guard.stop)

    def choose(self, expected=(), *, preview=False, cpu=CPU, mps=MPS, **settings):
        policy = replace(self.policy, **settings)
        values, order = {}, []
        now = 0.

        def put(key, value):
            values[key] = value.encode() if isinstance(value, str) else value

        def run(candidate, phase):
            nonlocal now
            worker, = candidate.ranks
            order.append(worker.device)
            wall, runtime, times = {"mps": mps, "cpu": cpu}[worker.device]
            now += wall
            put(f"{phase}/workers/elapsed/0", json.dumps(times))
            put(f"{phase}/workers/runtime/0", str(runtime))
            return "inline"

        def wait(keys):
            self.assertTrue(all(k in values for k in keys))

        with patch.object(devices.time, "perf_counter", side_effect=lambda: now):
            result = devices.select(POOL, policy, SimpleNamespace(set=put, get=values.__getitem__),
                                    run, wait, (), preview=preview)
        self.assertEqual(order, list(expected))
        if preview:
            return result
        decision = result.selection
        self.assertEqual(decision["plan"]["completed_candidates"], len(order))
        if order and (policy.probe_budget_seconds or policy.selection_target_seconds):
            measured = decision["plan"]["probe_timing"]
            self.assertEqual([POOL.ranks[r["ranks"][0]].device for r in measured], order)
        return decision

    def test_policy_contract_and_scope(self):
        self.assertEqual(self.policy.local_trial_order, "registered")
        self.assertIsNone(self.policy.selection_target_seconds)
        custom = replace(self.policy, local_trial_order="cpu_first", selection_target_seconds=2.)
        for changed in (replace(custom, local_trial_order="registered"),
                        replace(custom, selection_target_seconds=1.)):
            with self.assertRaisesRegex(ValueError, "disagree"):
                _check_selection([dict(selection_v1=x.contract()) for x in (custom, changed)])
        for options in (dict(local_trial_order="random"), dict(local_trial_order=True),
                        dict(local_single_trials=False, local_trial_order="cpu_first"),
                        dict(local_single_trials=False, selection_target_seconds=2.)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(self.policy, **options)
        for bad in (True, 0., -1., 1e20, math.inf, math.nan, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.policy, selection_target_seconds=bad)

    def test_preview_keeps_roster_and_fallback_without_touching_devices(self):
        preview = self.choose(preview=True, local_trial_order="cpu_first", selection_target_seconds=2.)
        self.assertTrue(preview["estimate"]["would_probe"])
        self.assertEqual((preview["source"], preview["selected_ranks"]), ("pending", None))
        self.assertEqual((preview["groups"], preview["fallback_ranks"]), ([[0], [1]], [0]))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_only_execution_order_changes_on_a_tie(self):
        for name, expected in (("registered", ["mps", "cpu"]), ("cpu_first", ["cpu", "mps"])):
            with self.subTest(order=name):
                result = self.choose(expected, local_trial_order=name, mps=CPU, cache_dir=None)
                self.assertEqual(result["source"], "measured")
                self.assertEqual([r["ranks"] for r in result["candidates"]], [[0], [1]])
                self.assertEqual((result["selected_ranks"], result["baseline_rank"]), ([0], 0))
                self.assertEqual(result["explanation"]["fallback_ranks"], [0])

    def test_guard_depends_on_elapsed_first_candidate(self):
        limits = dict(guard_probe_budget=True, probe_budget_seconds=.30)
        first = self.choose(["mps"], **limits)
        self.assertEqual((first["reason"], first["source"]), ("estimated_probe_over_budget", "budget"))
        self.assertEqual(first["selected_ranks"], [0])
        self.assertEqual(first["candidates"], [])
        self.assertFalse(self.policy.cache_dir.exists())
        result = self.choose(["cpu", "mps"], local_trial_order="cpu_first", **limits)
        self.assertEqual((result["source"], result["selected_ranks"]), ("measured", [1]))
        self.assertEqual(result["plan"]["overrun_seconds"], 0.)
        self.assertAlmostEqual(result["calibration_seconds"], .22)
        self.assertEqual([r["step_seconds"] for r in result["candidates"]], [MPS[2], CPU[2]])
        self.assertTrue(result["cache_written"])

    def test_expiry_preserves_fallback_and_soft_overrun_is_charged(self):
        limits = dict(guard_probe_budget=True, local_trial_order="cpu_first")
        partial = self.choose(["cpu"], probe_budget_seconds=.015, **limits)
        self.assertEqual((partial["reason"], partial["selected_ranks"]), ("seconds_budget_exhausted", [0]))
        self.assertAlmostEqual(partial["plan"]["overrun_seconds"], .005)
        self.assertFalse(self.policy.cache_dir.exists())
        complete = self.choose(["cpu", "mps"], probe_budget_seconds=.1, **limits)
        self.assertEqual((complete["source"], complete["selected_ranks"]), ("measured", [1]))
        self.assertAlmostEqual(complete["plan"]["overrun_seconds"], .12)

    def test_order_isolates_cache_but_target_does_not(self):
        result = self.choose(["cpu", "mps"], local_trial_order="cpu_first")
        hit = self.choose(local_trial_order="cpu_first", selection_target_seconds=2.)
        self.assertEqual(hit["source"], "cache")
        self.assertEqual(hit["candidates"], result["candidates"])
        self.assertEqual(hit["history_key"], result["history_key"])
        other = self.choose(["mps", "cpu"])
        self.assertNotEqual(other["history_key"], result["history_key"])
        self.assertEqual(self.choose()["source"], "cache")
        self.assertEqual(len(list(self.policy.cache_dir.glob("*.json"))), 2)

    @unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
    def test_reversed_trial_order_retains_complete_history_in_roster_order(self):
        options = dict(local_trial_order="cpu_first", cache_dir=None)
        policy = replace(self.policy, **options)
        # Two separate complete trials are needed to read back a voting pair.
        for _ in range(2):
            decision = self.choose(["cpu", "mps"], **options)
            receipt = devices.record_result(policy, decision, 0., finished=1.54)
            self.assertTrue(receipt["full_calibration"])
        trials = history.calibration_profiles(policy.history_dir, decision["history_key"], policy.steps,
                                              [(0,), (1,)], repeats=policy.repeats)
        self.assertEqual(len(trials), 2)
        for _, trial in trials:
            self.assertEqual([r["ranks"] for r in trial["candidates"]], [[0], [1]])
        self.assertEqual(self.choose(preview=True)["history"]["observations"], [])
        shared = self.choose(preview=True, selection_target_seconds=2., **options)
        self.assertEqual(shared["history"]["observations"][0]["ranks"], [1])

    def test_early_acceptance_is_not_a_complete_calibration(self):
        opts = dict(local_trial_order="cpu_first", selection_target_seconds=2.)
        result = self.choose(["cpu"], **opts)
        self.assertEqual((result["source"], result["action"], result["reason"]),
                         ("target", "direct", "selection_target_met"))
        self.assertEqual((result["selected_ranks"], result["candidates"]), ([1], []))
        self.assertFalse(result["cache_written"])
        self.assertFalse(self.policy.cache_dir.exists())
        self.assertEqual(result["plan"]["candidate_count"], 2)
        self.assertEqual(result["explanation"]["source"], "target")
        self.assertAlmostEqual(result["calibration_seconds"], .02)
        target = result["plan"]["target"]
        self.assertEqual(target["limit_seconds"], 2.)
        check, = target["checks"]
        self.assertEqual((check["ranks"], check["decision"]), ([1], "accept"))
        self.assertEqual(check["elapsed_seconds"], .02)
        self.assertAlmostEqual(check["projected_seconds"], 1.54)
        self.assertAlmostEqual(check["uncertainty_seconds"], 0.)
        self.assertAlmostEqual(check["estimated_seconds"], 1.56)

    @unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
    def test_target_records_only_completed_work_and_cannot_elect_itself(self):
        import sqlite3

        opts = dict(local_trial_order="cpu_first", selection_target_seconds=2.)
        policy = replace(self.policy, **opts)
        for _ in range(3):
            result = self.choose(["cpu"], **opts)
            receipt = devices.record_result(policy, result, 0., finished=1.54)
            self.assertEqual(receipt["status"], "recorded")
            self.assertFalse(receipt["full_calibration"])
        key = result["history_key"]
        with closing(history._connect(sqlite3, policy.history_dir, write=False)) as db:
            rows = db.execute("SELECT source, elapsed, calibration FROM launches WHERE digest=?", (key,)).fetchall()
        self.assertEqual(rows, [("target", 1.54, None)] * 3)
        self.assertEqual(history.calibration_profiles(policy.history_dir, key, policy.steps,
                                                      [(0,), (1,)], repeats=policy.repeats), [])
        for _ in range(3):
            fallback = self.choose(probe_budget_seconds=0., **opts)
            devices.record_result(policy, fallback, 0., finished=8.)
        result = self.choose(probe_budget_seconds=0., **opts)
        self.assertEqual((result["source"], result["selected_ranks"]), ("budget", [0]))
        self.assertEqual([r["ranks"] for r in result["history"]["observations"] if r["runs"]], [[0]])

    def test_unmet_target_completes_comparison(self):
        result = self.choose(["cpu", "mps"], local_trial_order="cpu_first", selection_target_seconds=.1)
        self.assertEqual((result["source"], result["selected_ranks"]), ("measured", [1]))
        self.assertTrue(result["cache_written"])
        self.assertEqual(result["plan"]["target"]["checks"][0]["decision"], "continue")
        self.assertFalse(result["explanation"]["target"]["accepted"])

    def test_elapsed_uncertainty_and_root_charge_can_each_veto_early_acceptance(self):
        uncertain = (.020, .016, [.004, .001, .003, .005])
        for limit, settings, estimate in ((1.55, {}, 1.56), (2., dict(cpu=uncertain), 2.582),
                                          (2., dict(root_costs_seconds=(.5,)), 2.06)):
            with self.subTest(settings=settings):
                result = self.choose(["cpu", "mps"], cache_dir=None, local_trial_order="cpu_first",
                                     selection_target_seconds=limit, **settings)
                self.assertEqual(result["source"], "measured")
                check, = result["plan"]["target"]["checks"]
                self.assertEqual(check["decision"], "continue")
                self.assertAlmostEqual(check["estimated_seconds"], estimate)

    def test_target_weights_uneven_step_cycle_over_the_expected_horizon(self):
        # The two classes each get two samples but cover 384 and 128 updates.
        opts = dict(local_trial_order="cpu_first", cpu=(.020, .016, [.005, .001, .005, .003]),
                    step_cycle=(1, 1, 1, 2), selection_target_seconds=1., cache_dir=None)
        full = self.choose(["cpu", "mps"], **opts)
        self.assertEqual(full["source"], "measured")
        check, = full["plan"]["target"]["checks"]
        self.assertAlmostEqual(check["estimated_seconds"], .020 + .776 + .760)
        short = self.choose(["cpu"], expected_steps=256, **opts)
        self.assertEqual(short["source"], "target")
        check, = short["plan"]["target"]["checks"]
        self.assertAlmostEqual(check["estimated_seconds"], .020 + .392 + .376)

    def test_target_is_not_a_hard_deadline_or_a_claim_about_other_candidates(self):
        result = self.choose(["mps"], selection_target_seconds=10., probe_budget_seconds=None,
                             root_costs_seconds=(.5,))
        self.assertEqual((result["source"], result["selected_ranks"]), ("target", [0]))
        self.assertEqual(result["candidates"], [])
        detail = result["explanation"]
        self.assertIsNone(detail["vs_fallback"])
        for elapsed, steps, met in ((9., 512, True), (9.4, 512, False), (7., 256, None)):
            observed = completed(detail, elapsed, None, steps)["target"]
            self.assertAlmostEqual(observed["actual_seconds"], elapsed + .2 + .5)
            self.assertIs(observed["within_target"], met)

    def test_target_cannot_override_an_expired_probe_budget(self):
        for limit in (.02, .015):
            with self.subTest(limit=limit):
                result = self.choose(["cpu"], local_trial_order="cpu_first",
                                     selection_target_seconds=2., probe_budget_seconds=limit)
                self.assertEqual((result["source"], result["selected_ranks"]), ("budget", [0]))
                check, = result["plan"]["target"]["checks"]
                self.assertEqual(check["decision"], "over_budget")
                self.assertAlmostEqual(result["plan"]["overrun_seconds"], .02 - limit)
                self.assertFalse(self.policy.cache_dir.exists())

    def test_forced_calibration_manual_and_zero_budget_keep_priority(self):
        opts = dict(local_trial_order="cpu_first", selection_target_seconds=2.)
        zero = self.choose(probe_budget_seconds=0., **opts)
        self.assertEqual((zero["source"], zero["selected_ranks"]), ("budget", [0]))
        manual = self.choose(fixed_devices=("mps",), **opts)
        self.assertEqual((manual["source"], manual["selected_ranks"]), ("manual", [0]))
        forced = self.choose(["cpu", "mps"], max_probe_fraction=None, **opts)
        self.assertEqual((forced["source"], forced["selected_ranks"]), ("measured", [1]))
        self.assertTrue(forced["cache_written"])
        for result in (zero, manual, forced):
            self.assertFalse(result["plan"]["target"]["checks"])
