"""Exercise the public local entry point with real CPU jobs and FileStores."""
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _device_selection as selection, _selection_history as history, cluster, training
from forest_p.training import Checkpoints, LocalTraining, TrainingResult

if __package__:
    from . import test_local_trial_runtime as fixture
else:
    import test_local_trial_runtime as fixture


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class LocalEntryTests(unittest.TestCase):
    recipe = fixture.LocalTrialRuntimeTests.recipe
    assert_reference = fixture.LocalTrialRuntimeTests.assert_reference

    def setUp(self):
        fixture.LocalTrialRuntimeTests.setUp(self)
        self.stores = []
        open_store = cluster._open_store

        def observe(dist, store, *args, **kwargs):
            self.assertIsInstance(store, dist.FileStore)
            self.stores.append(Path(store.path))
            return open_store(dist, store, *args, **kwargs)

        for hook in (patch.object(cluster, "_open_store", observe),
                     patch.object(training, "TemporaryDirectory", partial(TemporaryDirectory, dir=self.root))):
            hook.start()
            self.addCleanup(hook.stop)

    def execute(self, entry):
        before = len(self.stores)
        with torch.inference_mode():
            py_state, torch_state = random.getstate(), torch.get_rng_state()
            try:
                result = entry.run()
            finally:
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(py_state, random.getstate())
                self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
                self.assertEqual(len(self.stores), before + 1)
                self.assertFalse(self.stores[-1].parent.exists())
        self.assertIsInstance(result, TrainingResult)
        self.assertIs(result.selection, result.report["device_selection"])
        self.assertNotIn("preview", result.selection)
        return result

    def test_automatic_cpu_returns_original_objects_and_finalized_decision(self):
        base = self.recipe()
        created = {}

        def capture(name):
            def build(*args):
                created[name] = getattr(base, name + "_factory")(*args)
                return created[name]
            return build

        job = replace(base, model_factory=capture("model"), optimizer_factory=capture("optimizer"),
                      scheduler_factory=capture("scheduler"))
        entry = job.local("dropout")
        self.assertIsInstance(entry, LocalTraining)
        self.assertIs(entry.job, job)
        self.assertIs(entry.policy.probe.__self__, job)
        self.assertTrue(entry.policy.explain_selection and entry.policy.inline_single
                        and entry.policy.local_single_trials)
        self.assertEqual(entry.preview()["source"], "only_device")
        self.assertEqual((created, self.calls, self.stores), ({}, [], []))
        result = self.execute(entry)
        self.assertEqual(self.validations, [1])
        for name in ("model", "optimizer", "scheduler"):
            self.assertIs(getattr(result, name), created[name])
        self.assertEqual(result.selection["source"], "only_device")
        self.assertEqual(result.selection["plan"]["completed_candidates"], 0)
        detail = result.selection["explanation"]
        self.assertEqual(detail["execution"]["mode"], "inline")
        self.assertEqual(detail["actual"]["steps"], job.steps)
        direct = base.run(device="cpu")
        self.assertIsNone(direct.selection)
        self.assertEqual(result.validation, direct.validation)
        for name, part in created.items():
            torch.testing.assert_close(part.state_dict(), getattr(direct, name).state_dict(), rtol=0., atol=0.)

    def test_fixed_cpu_reuses_plan_with_fresh_store_and_one_history_row_per_run(self):
        job = replace(self.recipe(), timing_window_steps=2)
        entry = job.local("fixed", device="cpu", cache_dir=self.root / "cache", history_dir=self.root / "history")
        preview = entry.preview()
        self.assertEqual(preview["source"], "manual")
        self.assertEqual(list(self.root.iterdir()), [])
        first, second = self.execute(entry), self.execute(entry)
        self.assertNotEqual(self.stores[0], self.stores[1])
        self.assertIsNot(first.model, second.model)
        self.assertEqual(first.validation, second.validation)
        self.assertEqual(self.validations, [1, 2])
        self.assertFalse(entry.policy.cache_dir.exists())
        for result in (first, second):
            decision = result.selection
            self.assertEqual(decision["source"], "manual")
            self.assertEqual(decision["history_key"], preview["history_key"])
            actual = decision["explanation"]["actual"]
            windows = result.report["timing_windows"]
            self.assertEqual(actual["training_seconds"], sum(w["training_seconds"] for w in windows))
            if find_spec("sqlite3"):
                self.assertEqual(decision["history_write"]["status"], "recorded")
                self.assertFalse(decision["history_write"]["full_calibration"])
        if find_spec("sqlite3"):
            snapshot = history.inspect(entry.policy.history_dir, preview["history_key"], job.steps, [(0,)])
            self.assertEqual([r["runs"] for r in snapshot["observations"]], [2])

    def test_preview_measured_then_cached_without_training_in_preview(self):
        # Exercise two singleton candidates without depending on an accelerator or timing order.
        register = cluster.register_cluster

        def two_slots(*args, **kwargs):
            kwargs["cpu_workers"] = 2
            return register(*args, **kwargs)

        job = self.recipe()
        entry = job.local("compare", device="auto", cache_dir=self.root / "cache",
                          max_probe_fraction=None, probe_budget_seconds=300.)
        with patch.object(cluster, "register_cluster", two_slots):
            cold = entry.preview()
            self.assertEqual((cold["source"], cold["groups"]), ("pending", [[0], [1]]))
            self.assertEqual((self.stores, self.calls, list(self.root.iterdir())), ([], [], []))
            first = self.execute(entry)
            self.assertEqual(first.selection["source"], "measured")
            self.assertTrue(first.selection["cache_written"])
            self.assertEqual(first.selection["plan"]["completed_candidates"], 2)
            warm = entry.preview()
            self.assertEqual(warm["source"], "cache")
            self.assertEqual(len(self.stores), 1)
            second = self.execute(entry)
        self.assertEqual(second.selection["source"], "cache")
        self.assertEqual(second.selection["selected_ranks"], warm["selected_ranks"])
        self.assertEqual(second.selection["plan"]["completed_candidates"], 0)
        self.assertEqual(self.validations, [3, 4])
        self.assertEqual([len(batches) for batches in self.calls], [8, 8, 10, 10])
        self.assertEqual(first.validation, second.validation)
        self.assert_reference(job, second)

    def test_checkpoint_shortcut_and_existing_spec_restore_without_probes(self):
        base = self.recipe(steps=3)
        spec = Checkpoints(self.root / "saved", "snapshot", interval=2)
        first = base.local("snapshot", device="cpu", checkpoint_dir=spec.directory, checkpoint_interval=2)
        self.assertIsNone(base.checkpoints)
        self.assertEqual(first.job.checkpoints, spec)
        first.preview()
        self.assertFalse(spec.folder.exists())
        self.execute(first)
        self.assertEqual(len(list(spec.folder.glob("*.pt"))), 2)
        longer = replace(base, checkpoints=spec, steps=6)
        again = longer.local("selector", resume=True, history_dir=self.root / "history")
        self.assertEqual(again.job.checkpoints, replace(spec, resume=True))
        self.assertFalse(longer.checkpoints.resume)
        with patch.object(selection, "_shortlist", side_effect=AssertionError("unexpected selection on resume")):
            self.assertEqual(again.preview()["source"], "checkpoint")
            actual = self.execute(again)
        self.assertEqual(actual.selection["source"], "checkpoint")
        self.assertEqual(actual.report["resumed_from_step"], 3)
        self.assertEqual(actual.selection["completed_steps"], 3)
        self.assertEqual(actual.selection["history_write"]["reason"], "partial_training")
        self.assertFalse(again.policy.history_dir.exists())
        self.assertEqual(self.validations, [1, 2])
        self.assertEqual([i for i, a, _ in self.calls[-1] if a == 0], [3, 4, 5])
        self.assert_reference(longer, actual)

    def test_already_finished_shortcut_resume_only_validates(self):
        job = replace(self.recipe(steps=2), timing_window_steps=1)
        first = job.local("finished", checkpoint_dir=self.root / "saved")
        trained = self.execute(first)
        folder = first.job.checkpoints.folder
        snapshots = set(folder.iterdir())
        resumed = self.execute(job.local("finished", checkpoint_dir=self.root / "saved", resume=True))
        self.assertEqual(resumed.selection["source"], "checkpoint")
        self.assertEqual(resumed.selection["completed_steps"], 0)
        self.assertEqual(resumed.report["resumed_from_step"], job.steps)
        self.assertEqual(resumed.report["timing_windows"], [])
        self.assertEqual(resumed.validation, trained.validation)
        self.assertEqual(self.validations, [1, 2])
        self.assertEqual(self.calls[-1], [])
        self.assertEqual(set(folder.iterdir()), snapshots)

    def test_quality_checked_run_restores_rng_and_detaches_metrics(self):
        plan = self.recipe().local("checked", device="cpu")
        metrics = {"quality_ok": True, "values": [17]}

        def check(job, result):
            self.assertIs(job, plan.job)
            self.assertIsNotNone(result.validation)
            self.assertTrue(torch.is_grad_enabled())
            random.random()
            torch.rand(3)
            return metrics

        before = random.getstate(), torch.get_rng_state()
        with torch.inference_mode():
            result = plan.run(check=check)
        metrics["values"].clear()
        self.assertEqual(random.getstate(), before[0])
        self.assertTrue(torch.equal(before[1], torch.get_rng_state()))
        self.assertEqual(result.report["check"], dict(quality_ok=True, values=[17]))
        self.assertGreater(result.report["check_seconds"], 0.)
        self.assertGreaterEqual(result.selection["explanation"]["actual"]["elapsed_seconds"],
                                result.report["check_seconds"])

    @unittest.skipUnless(find_spec("sqlite3"), "requires SQLite")
    def test_rejected_quality_is_a_history_barrier_even_after_a_previous_success(self):
        plan = self.recipe().local("quality", device="cpu", history_dir=self.root / "history")
        with self.assertRaisesRegex(TypeError, "callable"):
            plan.run(check=True)
        self.assertEqual(self.calls, [])
        plan.run(check=lambda *_: {"quality_ok": True})
        for metrics in (None, {"quality_ok": 1}, {"quality_ok": True, "metric": float("nan")}):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                plan.run(check=lambda *_: metrics)
            view = plan.preview()["history"]
            self.assertTrue(view["invalidate"])
            self.assertEqual(view["reason"], "recent_failure")
            self.assertIsNone(view["recommended_ranks"])

    def test_validation_failure_propagates_and_same_plan_can_retry(self):
        job = self.recipe()
        seen = []

        def validate(model):
            seen.append(model)
            if len(seen) == 1:
                raise LookupError("failed validation")
            return job.validate(model)

        entry = replace(job, validate=validate).local("retry", device="cpu")
        with self.assertRaisesRegex(LookupError, "failed validation"):
            self.execute(entry)
        self.assertTrue(seen[0].training)
        self.assertEqual(list(self.root.iterdir()), [])
        result = self.execute(entry)
        self.assertIsNot(result.model, seen[0])
        self.assertIs(result.model, seen[1])
        self.assertEqual(self.validations, [2])
        self.assert_reference(job, result)
