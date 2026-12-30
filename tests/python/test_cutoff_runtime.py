"""Stop real inline CPU challenges at deterministic synchronized boundaries."""

from contextlib import closing
from dataclasses import replace
from importlib.util import find_spec
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _device_selection as selection, _selection_history as history
from forest_p.cluster import AutoDevices, preview_devices
from forest_p.training import Checkpoints

if __package__:
    from . import test_local_trial_runtime as fixture
else:
    import test_local_trial_runtime as fixture


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class CutoffRuntimeTests(unittest.TestCase):
    # The launcher fixture checks the caller's Python and PyTorch RNG states,
    # inference mode and gradient mode on both successful and failed launches.
    execute = fixture.LocalTrialRuntimeTests.execute
    assert_reference = fixture.LocalTrialRuntimeTests.assert_reference

    def setUp(self):
        fixture.LocalTrialRuntimeTests.setUp(self)
        self.now = 100.
        # Keep real FileStore deadlines and formal training clocks. Advance
        # only the selection clock during the first microbatch of each step.
        clock = SimpleNamespace(perf_counter=lambda: self.now, time=time.time)
        timer = patch.object(selection, "time", clock)
        timer.start()
        self.addCleanup(timer.stop)

    def recipe(self, *, costs=None, **options):
        base = fixture.LocalTrialRuntimeTests.recipe(self, steps=8, **options)

        def batch(step, first, stop, device):
            if first == 0:
                self.now += costs[step] if costs else 1.
            return base.batch(step, first, stop, device)

        return replace(base, batch=batch)

    def policy(self, job, **options):
        settings = dict(inline_single=True, local_single_trials=True, local_trial_order="challenge",
                        challenge_cutoff="elapsed", selection_target_seconds=100., min_gain=0.,
                        max_probe_fraction=1., cache_dir=self.root / "cache", history_dir=self.root / "history",
                        explain_selection=True)
        settings.update(options)
        return AutoDevices(job.probe, job.steps, "cutoff-cpu", **settings)

    def assert_partial(self, decision, policy, indices, reason):
        self.assertEqual((decision["source"], decision["selected_ranks"]), ("budget", [0]))
        self.assertEqual(decision["reason"], reason)
        self.assertEqual(decision["candidates"], [])
        self.assertEqual(self.entries, ["budget"])
        self.assertEqual(self.validations, [2])
        self.assertFalse(policy.cache_dir.exists())
        self.assertFalse(decision["cache_written"])
        self.assertFalse(decision["history_write"]["full_calibration"])
        plan = decision["plan"]
        self.assertEqual(plan["completed_candidates"], 0)
        self.assertEqual(plan["probe_timing"], [])
        self.assertFalse(plan["target"]["checks"])
        partial, cutoff = plan["partial_probe"], plan["probe_cutoff"]
        self.assertEqual(partial["ranks"], [1])
        self.assertEqual(len(partial["step_seconds"]), len(indices))
        self.assertEqual(cutoff["completed_steps"], len(indices))
        self.assertEqual(cutoff["planned_steps"], policy.repeats + 1)
        self.assertEqual(cutoff["reason"], reason)
        self.assertEqual(cutoff["checks"][-1]["decision"], reason)
        self.assertTrue(all(c["decision"] == "continue" for c in cutoff["checks"][:-1]))
        expected = [[(i, first, stop) for i in steps for first, stop in ((0, 2), (2, 3))]
                    for steps in (indices, range(policy.steps))]
        self.assertEqual(self.calls, expected)
        return cutoff["checks"]

    def test_cold_expiry_discards_the_probe_before_checkpointed_training(self):
        job = self.recipe(checkpoints=Checkpoints(self.root / "saved", "cutoff", interval=4))
        policy = self.policy(job, probe_budget_seconds=.5)
        decision, result = self.execute(job, policy)
        check, = self.assert_partial(decision, policy, [0], "seconds_budget_exhausted")
        self.assertEqual(check["elapsed_seconds"], 1.)
        self.assertEqual(decision["plan"]["overrun_seconds"], .5)
        self.assertTrue(job.checkpoints.folder.exists())
        if find_spec("sqlite3"):
            import sqlite3

            with closing(history._connect(sqlite3, policy.history_dir, write=False)) as db:
                rows = db.execute("SELECT source, ranks, predicted, calibration, first_batch FROM launches").fetchall()
            self.assertEqual(rows, [("fallback", "0", None, None, None)])
            observed = history.inspect(policy.history_dir, decision["history_key"], job.steps, [(0,), (1,)])
            self.assertFalse(observed["observations"])
            self.assertIsNone(observed["recommended_ranks"])
        self.assert_reference(job, result)

    def test_grouped_probe_finishes_the_whole_window_and_reports_its_mean(self):
        job = self.recipe(costs=[1., 2., 4., 1., 1., 1., 1., 1.])
        policy = self.policy(job, probe_budget_seconds=2., repeats=6, probe_window_steps=2)
        with patch.object(selection, "_sync", wraps=selection._sync) as sync:
            decision, result = self.execute(job, policy)
        self.assertEqual(sync.call_count, 3)  # Ready, cold update, one warm pair.
        checks = self.assert_partial(decision, policy, [0, 1, 2], "seconds_budget_exhausted")
        self.assertEqual([c["completed_steps"] for c in checks], [1, 3])
        self.assertEqual([c["elapsed_seconds"] for c in checks], [1., 7.])
        self.assertEqual(decision["plan"]["partial_probe"]["step_seconds"], [1., 3., 3.])
        self.assertEqual(decision["plan"]["probe_cutoff"]["window_seconds"], [1., 6.])
        self.assert_reference(job, result)

    def test_elapsed_includes_startup_and_root_cost_without_charging_them_to_the_probe(self):
        job = self.recipe()
        policy = self.policy(job, target_start_time=99.5, root_costs_seconds=(.25,),
                             selection_target_seconds=3.5, probe_budget_seconds=10.)
        decision, result = self.execute(job, policy)
        checks = self.assert_partial(decision, policy, [0, 1, 2], "challenge_target_exhausted")
        self.assertEqual(checks[-1]["estimated_min_seconds"], 3.75)
        self.assertEqual(decision["calibration_seconds"], 3.)
        self.assertEqual(decision["plan"]["overrun_seconds"], 0.)
        self.assert_reference(job, result)

    def test_sparse_probe_stops_at_the_bound_then_training_starts_at_zero(self):
        job = self.recipe()
        policy = self.policy(job, challenge_cutoff="bound", selection_target_seconds=7.,
                             step_cycle=(2, 2, 2, 2, 8, 8, 8, 8))
        decision, result = self.execute(job, policy)
        self.assertEqual(decision["plan"]["step_cycle"]["indices"], [0, 1, 4, 5])
        checks = self.assert_partial(decision, policy, [0, 1, 4], "challenge_projection_over_target")
        self.assertEqual([c["training_floor_seconds"] for c in checks], [1., 4., 5.])
        self.assertEqual(checks[-1]["estimated_min_seconds"], 8.)
        self.assert_reference(job, result)

    def test_expiry_in_the_last_window_is_a_complete_challenge(self):
        job = self.recipe()
        policy = self.policy(job, probe_budget_seconds=3.5)
        decision, result = self.execute(job, policy)
        self.assertEqual((decision["source"], decision["reason"]), ("budget", "seconds_budget_exhausted"))
        plan = decision["plan"]
        self.assertNotIn("partial_probe", plan)
        self.assertEqual(plan["completed_candidates"], 1)
        self.assertEqual(plan["probe_timing"][0]["step_seconds"], [1.] * 4)
        self.assertEqual(plan["probe_cutoff"]["completed_steps"], 4)
        self.assertEqual([c["completed_steps"] for c in plan["probe_cutoff"]["checks"]], [1, 2, 3])
        self.assertEqual(plan["target"]["checks"][0]["decision"], "over_budget")
        self.assert_reference(job, result)

    def test_precheck_rejection_never_creates_a_partial_worker(self):
        job = self.recipe()
        policy = self.policy(job, guard_challenge_target=True, target_start_time=98., selection_target_seconds=1.)
        decision, result = self.execute(job, policy)
        self.assertEqual((decision["source"], decision["reason"]), ("budget", "challenge_target_exhausted"))
        self.assertNotIn("partial_probe", decision["plan"])
        self.assertEqual(decision["plan"]["completed_candidates"], 0)
        self.assertEqual(self.validations, [1])
        self.assertEqual(len(self.calls), 1)
        self.assert_reference(job, result)

    def test_slow_checks_are_paid_once_and_excluded_from_formal_setup(self):
        from forest_p import _challenge_cutoff
        assess = _challenge_cutoff.assess

        def slow(*args):
            self.now += 1.
            return assess(*args)

        job = self.recipe()
        policy = self.policy(job, selection_target_seconds=19.)
        with patch.object(_challenge_cutoff, "assess", slow):
            decision, result = self.execute(job, policy)
        trial, = decision["plan"]["probe_timing"]
        # Three worker checks and three independent launcher checks.
        self.assertEqual(decision["calibration_seconds"], 10.)
        self.assertEqual(trial["wall_seconds"], 7.)
        self.assertEqual(trial["modeled_seconds"], 4.)
        self.assertEqual(decision["source"], "target")
        self.assert_reference(job, result)

    def test_complete_bound_challenge_can_still_select_the_other_worker(self):
        job = self.recipe()
        policy = self.policy(job, challenge_cutoff="bound", selection_target_seconds=15.)
        decision, result = self.execute(job, policy)
        self.assertEqual((decision["source"], decision["selected_ranks"]), ("target", [1]))
        plan = decision["plan"]
        self.assertNotIn("partial_probe", plan)
        self.assertIsNone(plan["probe_cutoff"]["reason"])
        self.assertEqual(plan["completed_candidates"], 1)
        self.assertEqual(plan["target"]["checks"][0]["decision"], "accept")
        self.assertFalse(policy.cache_dir.exists())
        self.assert_reference(job, result)

    @unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
    def test_elapsed_rechecks_a_known_worker_floor_after_admission(self):
        job = self.recipe()
        policy = self.policy(job, guard_challenge_target=True, local_budget_history=True,
                             selection_target_seconds=5.5)
        preview = preview_devices(policy, host="local", cpu_workers=2, store_kind="file")
        for _ in range(2):
            self.assertTrue(history.record(policy.history_dir, preview["history_key"], job.steps, [1],
                                           source="target", elapsed_seconds=5.))
        decision, result = self.execute(job, policy)
        self.assertEqual(decision["plan"]["target"]["precheck"]["decision"], "run")
        check, = self.assert_partial(decision, policy, [0], "challenge_worker_over_target")
        self.assertEqual(check["estimated_min_seconds"], 6.)
        self.assert_reference(job, result)

    def test_partial_work_still_requires_a_final_load_observation(self):
        job = self.recipe()
        policy = self.policy(job, check_cpu_load=True, probe_budget_seconds=.5)
        observations = [dict(status=status, hosts=[dict(status=status)]) for status in ("clear", "busy")]
        with patch.object(selection, "observe_load", side_effect=observations) as observe:
            decision, result = self.execute(job, policy)
        self.assertEqual([c.args[-1] for c in observe.call_args_list], ["start", "after_probe"])
        self.assertEqual((decision["source"], decision["reason"]), ("load", "cpu_busy"))
        self.assertIn("partial_probe", decision["plan"])
        self.assertNotIn("history_key", decision)
        self.assertFalse(policy.history_dir.exists())
        self.assertFalse(policy.cache_dir.exists())
        self.assert_reference(job, result)

    def test_probe_factory_settings_unwind_before_the_real_worker_starts(self):
        def settings():
            return torch.get_num_threads(), torch.get_default_dtype(), torch.get_float32_matmul_precision()

        def configure(threads, dtype, precision):
            torch.set_num_threads(threads)
            torch.set_default_dtype(dtype)
            torch.set_float32_matmul_precision(precision)

        original = settings()
        self.addCleanup(configure, *original)
        base = self.recipe()

        def factory():
            self.assertEqual(settings(), original)
            if not self.calls:
                configure(1 if original[0] != 1 else 2,
                          torch.float64 if original[1] != torch.float64 else torch.float32,
                          "high" if original[2] != "high" else "highest")
            return base.model_factory()

        job = replace(base, model_factory=factory)
        policy = self.policy(job, challenge_cutoff="bound", selection_target_seconds=1.5)
        decision, result = self.execute(job, policy)
        self.assert_partial(decision, policy, [0], "challenge_projection_over_target")
        self.assertEqual(settings(), original)
        self.assert_reference(job, result)

    def test_worker_error_inside_overdue_window_propagates_without_training(self):
        base = self.recipe(checkpoints=Checkpoints(self.root / "saved", "cutoff", interval=1))

        def objective(model, data):
            if self.calls[-1][-1][:2] == (2, 0):
                raise ValueError("failure inside second warm step")
            return base.loss(model, data)

        job = replace(base, loss=objective)
        # The deadline passes during update 1, before update 2 completes the pair.
        policy = self.policy(job, repeats=6, probe_window_steps=2, probe_budget_seconds=1.5)
        with self.assertRaisesRegex(RuntimeError, "failure inside second warm step"):
            self.execute(job, policy)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.entries)
        self.assertFalse(self.validations)
        for folder in (policy.cache_dir, policy.history_dir, job.checkpoints.folder):
            self.assertFalse(folder.exists())
