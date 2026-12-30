"""Finite batch schedules, real inline probes and checkpoint routing."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p._probe_schedule import remaining_work
from forest_p.cluster import AutoDevices
from forest_p.training import TrainingJob

if __package__:
    from . import test_local_trial_runtime as runtime, test_training_cli as cli
else:
    import test_local_trial_runtime as runtime
    import test_training_cli as cli


CLASSES = (177, 177, 177, 177, 177, 588, 317, 177, 317, 588, 317, 588)


class FinitePlanTests(unittest.TestCase):
    def setUp(self):
        self.job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=12, batch_size=3,
                               step_classes=CLASSES)

    def test_no_implicit_wrap_or_conflicting_period(self):
        for value in (None, list(CLASSES), CLASSES[:-1], (True,)*12, (0,)*12, (2**63,)*12):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "step_classes"):
                replace(self.job, step_classes=value)
        with self.assertRaisesRegex(ValueError, "step_classes"):
            replace(self.job, steps=13)
        with self.assertRaisesRegex(ValueError, "matching steps"):
            AutoDevices(self.job.probe, 11, "test")
        with self.assertRaisesRegex(ValueError, "step_cycle"):
            self.job.local("test", step_cycle=CLASSES)
        with self.assertRaisesRegex(ValueError, "probe_window_steps"):
            self.job.local("test", repeats=6, probe_window_steps=2)

    def test_digest_is_private_and_binds_the_unseen_tail(self):
        job = replace(self.job, steps=4)
        contract = job.local("test").policy.contract()
        self.assertRegex(contract["step_classes_sha256"], "[0-9a-f]{64}")
        self.assertNotIn("step_cycle", contract)
        self.assertNotIn(list(CLASSES), contract.values())
        changed = replace(job, step_classes=(*CLASSES[:-1], 177))
        self.assertNotEqual(contract, changed.local("test").policy.contract())

    def test_suffix_histogram_matches_naive_expansion_and_keeps_zeroes(self):
        for steps in range(1, 38):
            expanded = (CLASSES * 4)[:steps]
            for cursor in range(steps + 1):
                result = remaining_work(CLASSES, cursor, steps)
                self.assertEqual(result["counts"], [expanded[cursor:].count(n) for n in dict.fromkeys(expanded)])
                self.assertEqual(result["steps"], steps - cursor)
                self.assertEqual(result["distinct"], len(set(expanded[cursor:])))
        self.assertEqual(remaining_work((1, 2), 2**63 - 5, 2**63 - 1)["counts"], [2, 2])
        self.assertNotIn("counts", remaining_work(tuple(range(1, 150)), 7, 149))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class FiniteRuntimeTests(unittest.TestCase):
    setUp = runtime.LocalTrialRuntimeTests.setUp
    recipe = runtime.LocalTrialRuntimeTests.recipe
    policy = runtime.LocalTrialRuntimeTests.policy
    execute = runtime.LocalTrialRuntimeTests.execute
    assert_reference = runtime.LocalTrialRuntimeTests.assert_reference

    def test_disposable_probes_sample_the_late_batches_then_run_in_order(self):
        job = replace(self.recipe(steps=12), step_classes=CLASSES)
        policy = self.policy(job, history_dir=self.root / "history")
        decision, result = self.execute(job, policy)
        self.assertEqual(decision["source"], "measured")
        plan = decision["plan"]
        self.assertEqual(plan["step_plan"], "finite")
        self.assertEqual(plan["step_cycle"]["counts"], [6, 3, 3])
        indices = [[i for i, start, _ in batch if start == 0] for batch in self.calls]
        self.assertEqual(indices, [[0, 1, 5, 6], [0, 1, 5, 6], list(range(12))])
        self.assert_reference(job, result)
        # A different tail with the same sampled indices must miss both stores.
        changed = replace(job, step_classes=(*CLASSES[:-1], 177))
        other, _ = self.execute(changed, replace(policy, probe=changed.probe, probe_budget_seconds=0.))
        self.assertNotEqual(decision["history_key"], other["history_key"])
        self.assertEqual(other["source"], "budget")
        self.assertEqual(other["history"]["reason"], "no_history")

    def test_reject_different_schedule_including_on_direct_restore(self):
        job = replace(self.recipe(steps=5), step_classes=CLASSES)
        plan = job.local("key", device="cpu", checkpoint_dir=self.root)
        plan.run()
        original = {p.name: p.read_bytes() for p in plan.job.checkpoints.folder.glob("*.pt")}
        for labels in ((), CLASSES[::-1], (*CLASSES[:-1], 177)):
            new = replace(job, steps=12, step_classes=labels).local("key", checkpoint_dir=self.root, resume=True)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                new.preview()
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                new.run()
        self.assertEqual(original, {p.name: p.read_bytes() for p in plan.job.checkpoints.folder.glob("*.pt")})
        direct = replace(plan.job, checkpoints=replace(plan.job.checkpoints, workload="direct"))
        direct.run(device="cpu")
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            replace(direct, checkpoints=replace(direct.checkpoints, resume=True),
                    step_classes=CLASSES[::-1]).run(device="cpu")

    def test_damage_and_finished_job_change_only_the_remaining_projection(self):
        job = replace(self.recipe(steps=8), step_classes=CLASSES)
        plan = job.local("key", device="cpu", checkpoint_dir=self.root, checkpoint_interval=4)
        plan.run()
        max(plan.job.checkpoints.folder.glob("*.pt")).write_bytes(b"damaged")
        longer = replace(job, steps=12).local("key", checkpoint_dir=self.root, resume=True, expected_steps=7)
        before = len(self.calls)
        preview = longer.preview()
        self.assertEqual(len(self.calls), before)
        self.assertEqual(preview["remaining_hint"], dict(steps=8, counts=[2, 3, 3], distinct=3))
        self.assertEqual((preview["estimate"]["steps"], preview["estimate"]["max_steps"]), (3, 8))
        result = longer.run()
        self.assertEqual(result.selection["completed_steps"], 8)
        self.assertEqual(result.selection["explanation"]["projected_steps"], 3)
        self.assertEqual(result.report["resumed_from_step"], 4)
        self.assert_reference(longer.job, result)
        done = longer.preview()
        self.assertEqual(done["remaining_hint"]["counts"], [0, 0, 0])
        self.assertEqual(done["estimate"]["steps"], 0)


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class PlanCliTests(unittest.TestCase):
    setUp = cli.TrainingCliTests.setUp
    append = cli.TrainingCliTests.append
    command = cli.TrainingCliTests.command

    def test_cli_previews_and_resumes_the_same_suffix(self):
        self.append("from dataclasses import replace\noriginal = make_job\n"
                    f"def make_job(): return replace(original(), step_classes={CLASSES})")
        opts = [self.recipe, "--checkpoint-dir", self.ckpt]
        self.command("train", *opts, "--device", "cpu", "--steps", 5)
        before = {p: p.read_bytes() for p in self.ckpt.rglob("*") if p.is_file()}
        preview = self.command("plan", *opts, "--resume", "--steps", 12)["preview"]
        self.assertEqual(preview["remaining_hint"]["counts"], [1, 3, 3])
        self.assertEqual(preview["plan"]["probe_steps"], 0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.ckpt.rglob("*") if p.is_file()})
        row = self.command("resume", *opts, "--steps", 12)
        self.assertTrue(row["quality_ok"])
        self.assertEqual(row["selection"]["completed_steps"], 7)

    def test_invalid_history_and_resume_requests_do_not_import_recipe(self):
        self.append("raise RuntimeError('unexpected import')")
        for args in (("--resume",), ("--resume", "--checkpoint-dir", self.ckpt, "--device", "cpu"),
                     ("--resume", "--checkpoint-dir", self.ckpt, "--probe-budget-seconds", 2),
                     ("--local-fallback", "interval"), ("--reuse-calibrations",)):
            self.assertEqual(self.command("plan", self.recipe, *args, fails=True)["error"], "ValueError")

    def test_manual_controls_select_at_zero_budget_and_do_not_write_on_preview(self):
        from forest_p import _selection_history as history

        opts = [self.recipe, "--history-dir", self.hist, "--workload", "task-v1"]
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("mps", "cpu")):
            key = self.command("plan", *opts, "--device", "cpu")["preview"]["history_key"]
            for _ in range(2):
                for rank, seconds in enumerate((5., 1.)):
                    self.assertTrue(history.record(self.hist, key, 4, [rank], source="manual",
                                                   elapsed_seconds=seconds))
            db = self.hist / history._FILE
            before = db.read_bytes()
            opts += ["--local-fallback", "interval", "--reuse-calibrations"]
            preview = self.command("plan", *opts)["preview"]
            self.assertEqual(preview["plan"]["local_fallback"]["reason"], "separated_controls")
            self.assertEqual(before, db.read_bytes())
            result = self.command("train", *opts)
            self.assertEqual(result["devices"], ["cpu"])
            self.assertEqual(result["selection"]["plan"]["completed_candidates"], 0)
            self.assertTrue(result["quality_ok"])
