"""Local plan invariants and checkpoint routing without a PyTorch installation."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as selection
from forest_p import _training_checkpoint as checkpoint
from forest_p import cluster
from forest_p.training import Checkpoints, LocalTraining, TrainingJob


class LocalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=10, batch_size=5)

    def test_factory_owns_worker_shape_and_binds_the_actual_job(self):
        for key, value in (("probe", self.job.probe), ("steps", self.job.steps), ("fixed_ranks", (0,)),
                           ("fixed_devices", ("cpu",)), ("inline_single", False), ("local_single_trials", False)):
            with self.subTest(option=key), self.assertRaisesRegex(TypeError, key):
                self.job.local("forecast", **{key: value})
        plan = self.job.local("forecast", probe_budget_seconds=0.)
        self.assertIsInstance(plan, LocalTraining)
        self.assertIs(plan.policy.probe.__self__, self.job)
        self.assertTrue(plan.policy.inline_single and plan.policy.local_single_trials)
        self.assertTrue(plan.policy.explain_selection)
        self.assertEqual(plan.policy.probe_budget_seconds, 0.)
        self.assertIsNone(plan.policy.fixed_devices)
        fixed = self.job.local("forecast", device="cuda:0", explain_selection=False)
        self.assertEqual(fixed.policy.fixed_devices, ("cuda:0",))
        self.assertFalse(fixed.policy.explain_selection)

    def test_invalid_workload_device_and_resume_flag_fail_before_launch(self):
        for key in (None, 42, "", "  "):
            for options in ({}, {"checkpoint_dir": "snapshots"}):
                with self.subTest(key=key, options=options), self.assertRaisesRegex(ValueError, "workload"):
                    self.job.local(key, **options)
        for device in ("", "cuda", "cuda:-1", "CPU", ("cpu", "mps"), 0):
            with self.subTest(device=device), self.assertRaises(ValueError):
                self.job.local("forecast", device=device)
        for resume in (1, None, "yes"):
            with self.subTest(resume=resume), self.assertRaisesRegex(ValueError, "boolean"):
                self.job.local("forecast", checkpoint_dir="snapshots", resume=resume)

    def test_checkpoint_overrides_cannot_silently_discard_configuration(self):
        with self.assertRaisesRegex(ValueError, "resume requires"):
            self.job.local("forecast", resume=True)
        with self.assertRaisesRegex(ValueError, "checkpoint_interval"):
            self.job.local("forecast", checkpoint_interval=3)
        for interval in (0, -1, True, 1.5):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "interval"):
                self.job.local("forecast", checkpoint_dir="snapshots", checkpoint_interval=interval)
        spec = Checkpoints("snapshots", "data-seed-12", interval=3, omit_frozen=True)
        original = replace(self.job, checkpoints=spec, frozen_base=True)
        for options in (dict(checkpoint_dir="other"), dict(checkpoint_interval=2)):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "checkpoint_dir"):
                original.local("forecast", **options)
        resumed = original.local("forecast", resume=True)
        self.assertEqual(resumed.job.checkpoints, replace(spec, resume=True))
        self.assertIs(resumed.policy.probe.__self__, resumed.job)
        self.assertEqual(resumed.policy.workload, "forecast")
        self.assertFalse(original.checkpoints.resume)

    def test_saved_device_must_control_the_restart(self):
        spec = Checkpoints("snapshots", "forecast", resume=True)
        resumed = replace(self.job, checkpoints=spec)
        with self.assertRaisesRegex(ValueError, "allow_shrink"):
            replace(resumed, checkpoints=replace(spec, allow_shrink=True)).local("forecast")
        with self.assertRaisesRegex(ValueError, "device"):
            resumed.local("forecast", device="cpu")
        with self.assertRaisesRegex(ValueError, "device"):
            self.job.local("forecast", checkpoint_dir="snapshots", device="mps", resume=True)
        plan = resumed.local("forecast", device="auto")
        self.assertTrue(plan.job.checkpoints.resume)
        self.assertIsNone(plan.policy.fixed_devices)
        with self.assertRaisesRegex(ValueError, "device"):
            replace(plan, policy=replace(plan.policy, fixed_devices=("cpu",)))

    def test_replacement_cannot_detach_probe_or_enable_spawned_groups(self):
        plan = self.job.local("forecast")
        other = replace(self.job)
        self.assertEqual(self.job, other)
        with self.assertRaisesRegex(ValueError, "single-device"):
            replace(plan, job=other)
        for policy in (None, other.local("forecast").policy, replace(plan.policy, local_single_trials=False),
                       replace(plan.policy, fixed_ranks=(0,)), replace(plan.policy, fixed_devices=("cpu", "mps"))):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "single-device"):
                replace(plan, policy=policy)

    def test_multi_device_checkpoint_never_reaches_local_preview_or_dispatch(self):
        job = replace(self.job, dynamic=False)
        plan = job.local("forecast", checkpoint_dir="snapshots", checkpoint_interval=2, resume=True)
        self.assertEqual(plan.job.checkpoints, Checkpoints("snapshots", "forecast", interval=2, resume=True))
        self.assertIsNone(job.checkpoints)
        self.assertIs(plan.policy.probe.__self__, plan.job)
        pool = cluster.ClusterMembership(1, 0, (cluster.ClusterRank(0, 0, 0, "localhost", "mps"),
                                               cluster.ClusterRank(1, 1, 0, "localhost", "cpu")))
        stub = SimpleNamespace(distributed=SimpleNamespace(is_available=lambda: True))
        with patch.object(cluster, "require_torch", return_value=stub), \
                patch.object(cluster, "register_cluster", return_value=pool), \
                patch.object(checkpoint, "_resume_group", return_value=((0, 1), 4)) as route, \
                patch.object(selection, "_shortlist", side_effect=AssertionError("unexpected search")):
            with self.assertRaisesRegex(ValueError, "Multi-device"):
                plan.preview()
            route.assert_called_once_with(plan.job, pool, skipped={})
            with self.assertRaisesRegex(ValueError, "Multi-device"):
                selection.select(pool, plan.policy, None, self.fail, self.fail, ())
            # Joint training can still restore the saved group, even with inline_single enabled.
            joint = replace(plan.policy, local_single_trials=False)
            resumed = selection.select(pool, joint, None, self.fail, self.fail, ())
            self.assertEqual(resumed.world_size, 2)
            self.assertEqual(resumed.selection["source"], "checkpoint")
            self.assertEqual(resumed.selection["selected_ranks"], [0, 1])
            self.assertEqual(resumed.selection["plan"]["completed_candidates"], 0)
