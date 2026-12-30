"""Run disposable single-device trials and the actual job against a real FileStore."""
from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _device_selection as selection, _selection_history as history
from forest_p.cluster import AutoDevices, launch, preview_devices
from forest_p.training import Checkpoints, TrainingJob


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class LocalTrialRuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Two CPU worker slots supply two equivalent singleton candidates.
        # There is no accelerator or speed assumption in these checks.
        devices = patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",))
        devices.start()
        self.addCleanup(devices.stop)
        self.pid = os.getpid()
        self.calls = []
        self.validations = []
        self.entries = []

    def recipe(self, *, steps=5, checkpoints=None):
        def model():
            self.assertEqual(os.getpid(), self.pid)
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())
            self.calls.append([])
            return torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(.25), torch.nn.Linear(4, 1))

        def batch(step, first, end, device):
            self.assertEqual(device.type, "cpu")
            self.calls[-1].append((step, first, end))
            rows = torch.randn(3, 2, generator=torch.Generator().manual_seed(410 + step))
            return rows[first:end]

        def validate(layer):
            self.assertFalse(layer.training)
            self.assertFalse(torch.is_grad_enabled())
            self.validations.append(len(self.calls))
            return layer(torch.ones(1, 2)).item()

        return TrainingJob(model, lambda m: torch.optim.SGD(m.parameters(), lr=.03, momentum=.8),
                           batch, lambda m, x: (m(x) - random.random()).square().mean(),
                           steps=steps, batch_size=3, microbatch_size=2, seed=143,
                           scheduler_factory=lambda opt: torch.optim.lr_scheduler.StepLR(opt, 2, gamma=.7),
                           dynamic=False, validate=validate, checkpoints=checkpoints)

    def policy(self, job, **options):
        return AutoDevices(job.probe, job.steps, "cpu-dropout", inline_single=True, local_single_trials=True,
                           cache_dir=self.root / "cache", max_probe_fraction=None, explain_selection=True,
                           **options)

    def execute(self, job, policy, *, workers=2):
        def train(ctx):
            self.assertEqual(os.getpid(), self.pid)
            self.assertEqual(ctx.world_size, 1)
            if job.checkpoints and not job.checkpoints.resume:
                self.assertFalse(job.checkpoints.folder.exists())
            self.entries.append(ctx.membership.selection["source"])
            results.append(job.run(ctx))

        results = []
        store = torch.distributed.FileStore(str(self.root / f"store-{len(self.entries)}"), -1)
        with torch.inference_mode():
            py_state, torch_state = random.getstate(), torch.get_rng_state()
            try:
                membership = launch(train, host="local", prefix="job", cpu_workers=workers, store=store,
                                    device_selection=policy)
            finally:
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertEqual(py_state, random.getstate())
                self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        result, = results
        return membership.selection, result

    def assert_reference(self, job, actual):
        expected = replace(job, checkpoints=None).run(device="cpu")
        self.assertEqual(actual.validation, expected.validation)
        self.assertEqual(actual.report["optimizer_steps"], job.steps)
        for part in ("model", "optimizer", "scheduler"):
            torch.testing.assert_close(getattr(actual, part).state_dict(), getattr(expected, part).state_dict(),
                                       rtol=0., atol=0.)

    def test_preview_then_two_trials_and_one_real_job(self):
        job = self.recipe()
        policy = self.policy(job, history_dir=self.root / "history", probe_budget_seconds=300.)
        preview = preview_devices(policy, host="local", cpu_workers=2, store_kind="file")
        self.assertEqual((preview["source"], preview["selected_ranks"]), ("pending", None))
        self.assertEqual(preview["groups"], [[0], [1]])
        self.assertEqual(self.calls, [])
        self.assertEqual(list(self.root.iterdir()), [])
        decision, actual = self.execute(job, policy)
        self.assertEqual(self.entries, ["measured"])
        self.assertEqual(decision["history_key"], preview["history_key"])
        self.assertEqual(decision["plan"]["completed_candidates"], 2)
        self.assertEqual([p["execution"] for p in decision["plan"]["probe_timing"]], ["inline", "inline"])
        self.assertEqual([r["ranks"] for r in decision["candidates"]], preview["groups"])
        self.assertTrue(decision["cache_written"])
        self.assertEqual(decision["explanation"]["execution"]["mode"], "inline")
        self.assertEqual(self.validations, [3])
        batches = [(i, a, b) for i in range(job.steps) for a, b in ((0, 2), (2, 3))]
        self.assertEqual(self.calls, [batches[:8], batches[:8], batches])
        if find_spec("sqlite3"):
            self.assertTrue(decision["history_write"]["full_calibration"])
            snapshot = history.inspect(policy.history_dir, decision["history_key"], job.steps, preview["groups"])
            self.assertEqual(sum(r["runs"] for r in snapshot["observations"]), 1)
        self.assert_reference(job, actual)

    def test_zero_budget_only_runs_training_then_reuses_a_complete_cache(self):
        job = self.recipe()
        policy = self.policy(job)
        free = replace(policy, probe_budget_seconds=0.)
        first, _ = self.execute(job, free)
        self.assertEqual(first["source"], "budget")
        self.assertEqual(first["plan"]["completed_candidates"], 0)
        self.assertFalse(first["cache_written"])
        self.assertFalse(policy.cache_dir.exists())
        self.assertEqual(len(self.calls), 1)
        measured, _ = self.execute(job, policy)
        cached, actual = self.execute(job, free)
        self.assertEqual(self.entries, ["budget", "measured", "cache"])
        self.assertEqual(cached["selected_ranks"], measured["selected_ranks"])
        self.assertEqual(cached["plan"]["completed_candidates"], 0)
        self.assertEqual(self.validations, [1, 4, 5])
        self.assert_reference(job, actual)

    def test_budget_expiry_after_first_trial_does_not_publish_partial_profiles(self):
        job = self.recipe()
        policy = self.policy(job, probe_budget_seconds=60., history_dir=self.root / "history")
        admit = selection._admit_trial

        def exhaust(plan, elapsed, remaining):
            return admit(plan, plan["budget_seconds"] if remaining == 1 else 0., remaining)

        with patch.object(selection, "_admit_trial", side_effect=exhaust):
            decision, actual = self.execute(job, policy)
        self.assertEqual(self.entries, ["budget"])
        self.assertEqual(self.validations, [2])
        self.assertEqual(decision["plan"]["completed_candidates"], 1)
        self.assertEqual(decision["candidates"], [])
        self.assertFalse(decision["cache_written"])
        self.assertFalse(policy.cache_dir.exists())
        self.assertFalse(decision["history_write"]["full_calibration"])
        self.assert_reference(job, actual)

    def test_second_trial_failure_propagates_without_training_or_publishing(self):
        job = self.recipe(checkpoints=Checkpoints(self.root / "saved", "trial", interval=1))
        objective = job.loss

        def fail(layer, x):
            result = objective(layer, x)
            if len(self.calls) == 2:
                raise ValueError("second trial failed")
            return result

        job = replace(job, loss=fail)
        policy = self.policy(job, history_dir=self.root / "history")
        with self.assertRaisesRegex(RuntimeError, "second trial failed"):
            self.execute(job, policy)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.entries, [])
        self.assertEqual(self.validations, [])
        for folder in (policy.cache_dir, policy.history_dir, job.checkpoints.folder):
            self.assertFalse(folder.exists())

    def test_restore_trial_settings_before_next_candidate_and_on_factory_failure(self):
        def settings():
            return torch.get_num_threads(), torch.get_default_dtype(), torch.get_float32_matmul_precision()

        def set_settings(threads, dtype, precision):
            torch.set_num_threads(threads)
            torch.set_default_dtype(dtype)
            torch.set_float32_matmul_precision(precision)

        original = settings()
        self.addCleanup(set_settings, *original)
        changed = (1 if original[0] != 1 else 2,
                   torch.float64 if original[1] != torch.float64 else torch.float32,
                   "high" if original[2] != "high" else "highest")
        recipe = self.recipe()

        def configure():
            self.assertEqual(settings(), original)
            set_settings(*changed)
            self.assertEqual(settings(), changed)
            if self.calls:
                raise LookupError("second factory failed")
            return recipe.model_factory()

        job = replace(recipe, model_factory=configure)
        with self.assertRaisesRegex(LookupError, "second factory failed"):
            self.execute(job, self.policy(job))
        self.assertEqual(settings(), original)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.entries, [])

    def test_only_formal_steps_are_saved_and_resume_skips_trials(self):
        job = self.recipe(steps=4, checkpoints=Checkpoints(self.root / "saved", "trial", interval=2))
        self.execute(job, self.policy(job))
        resumed = replace(job, steps=7, checkpoints=replace(job.checkpoints, resume=True))
        policy = self.policy(resumed, history_dir=self.root / "history")
        # A saved singleton CPU needs one unambiguous CPU offer for restart.
        with patch.object(selection, "_shortlist", side_effect=AssertionError("restart entered selection")):
            decision, actual = self.execute(resumed, policy, workers=1)
        self.assertEqual(self.entries, ["measured", "checkpoint"])
        self.assertEqual(self.validations, [3, 4])
        self.assertEqual(decision["plan"]["completed_candidates"], 0)
        self.assertEqual(actual.report["resumed_from_step"], 4)
        self.assertEqual([i for i, a, _ in self.calls[-1] if a == 0], [4, 5, 6])
        self.assertEqual(decision["history_write"]["status"], "skipped")
        self.assertFalse(policy.history_dir.exists())
        self.assert_reference(resumed, actual)
