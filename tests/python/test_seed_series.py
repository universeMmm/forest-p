"""Run the experiment adapter with real CPU training, FileStores and history."""
from dataclasses import replace
import gc
from importlib.util import find_spec
from itertools import count
import json
import os
import random
import unittest
from unittest.mock import Mock, patch
import weakref

from benchmarks._test_support import setUpModule, torch
from forest_p import _experiment_execution, _series_execution
from forest_p.experiments import ExperimentHistory, RunEstimate, SeedSeries, SeriesSpec
from forest_p.training import Checkpoints, TrainingJob

if __package__:
    from . import test_local_entry as fixture
else:
    import test_local_entry as fixture


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class SeedSeriesTests(unittest.TestCase):
    recipe = fixture.LocalEntryTests.recipe

    def setUp(self):
        fixture.LocalEntryTests.setUp(self)
        self.history = ExperimentHistory(self.root / "experiments", "regression-v1", "cpu-host")
        self.seeds = {"last": 29, "first": 0, "middle": 37}
        self.jobs = {task: [RunEstimate(("cpu",))] for task in self.seeds}

    @staticmethod
    def verify(job, result):
        return dict(quality_ok=True, prediction=result.validation)

    def test_lazy_recipe_order_and_fresh_models_match_whole_batch_pytorch(self):
        retained = []
        checked = []

        def released():
            if retained:
                gc.collect()
                self.assertTrue(all(ref() is None for ref in retained))

        def model():
            released()
            return torch.nn.Linear(1, 1)

        def batch(step, first, end, device):
            x = torch.arange(-1., 2., device=device)[first:end, None]
            return x, x + step * .25

        def check(job, result):
            self.assertEqual(os.getpid(), self.pid)
            checked.append(job.seed)
            retained.extend(weakref.ref(obj) for obj in (result, result.model, result.optimizer))
            random.random()
            torch.rand(1)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(job.seed)
                reference = torch.nn.Linear(1, 1)
                optimizer = torch.optim.SGD(reference.parameters(), lr=.02, momentum=.5)
                x = torch.tensor([[-1.], [0.], [1.]])
                for step in range(job.steps):
                    optimizer.zero_grad(set_to_none=True)
                    (reference(x) - (x + step * .25)).square().mean().backward()
                    optimizer.step()
                torch.testing.assert_close(result.model.state_dict(), reference.state_dict())
                torch.testing.assert_close(result.optimizer.state_dict(), optimizer.state_dict())
                self.assertAlmostEqual(result.validation, reference(x).sum().item(), places=5)
            return dict(quality_ok=True, prediction=result.validation)

        job = TrainingJob(model, lambda m: torch.optim.SGD(m.parameters(), lr=.02, momentum=.5),
                          batch, lambda m, pair: (m(pair[0]) - pair[1]).square().mean(),
                          batch_size=3, steps=3, microbatch_size=2, seed=999,
                          validate=lambda m: m(torch.arange(-1., 2.)[:, None]).sum().item())
        make_job = Mock(return_value=job)
        adapter = SeedSeries(self.seeds, make_job, check, base="linear-v1")
        spec = adapter.spec("cpu")
        self.assertIsInstance(spec, SeriesSpec)
        self.assertEqual(spec.tasks, tuple(self.seeds))
        make_job.assert_not_called()
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        with torch.inference_mode():
            report = self.history.run_series(spec, adapter.open_series)
            self.assertTrue(torch.is_inference_mode_enabled())
        self.assertTrue(report["quality_ok"], report)
        make_job.assert_called_once_with()
        self.assertEqual(job.seed, 999)
        self.assertEqual(checked, list(self.seeds.values()))
        self.assertEqual(py_state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(len(set(self.stores)), 3)
        self.assertTrue(all(not path.parent.exists() for path in self.stores))
        released()
        json.dumps(report, allow_nan=False)
        self.assertEqual([row["task"] for row in report["tasks"]], list(self.seeds))
        for row in report["tasks"]:
            attempt, = row["attempts"]
            result = attempt["result"]
            self.assertIs(result["quality_ok"], True)
            self.assertEqual(result["seed"], self.seeds[row["task"]])
            self.assertEqual(result["devices"], ["cpu"])
            self.assertEqual(result["selection"]["source"], "manual")
            self.assertEqual(result["selection"]["explanation"]["execution"]["mode"], "inline")
            self.assertIs(result["metrics"]["quality_ok"], True)
            self.assertEqual((result["steps"], result["optimizer_steps"]), (3, 3))
            self.assertIsNone(result["valid_tokens"])
            self.assertEqual(result["resumed_from_step"], 0)
            self.assertGreaterEqual(result["run_seconds"], result["check_seconds"])
            self.assertGreater(result["check_seconds"], 0.)

    @unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
    def test_only_complete_series_supply_samples_for_planning_and_execution(self):
        make_job = Mock(side_effect=self.recipe)
        adapter = SeedSeries(self.seeds, make_job, self.verify, base="dropout")
        spec = adapter.spec("cpu")

        def plan():
            return self.history.plan(self.jobs, series=spec)

        self.assertIsNone(plan()["selected"])
        make_job.assert_not_called()
        # Keep the outer scheduler clock steady across tiny runs. FileStore,
        # training and quality checks all use their actual clocks.
        tick = count(0.).__next__
        with patch.object(_series_execution, "perf_counter", tick), \
                patch.object(_experiment_execution, "perf_counter", tick):
            for samples in (1, 2):
                report = self.history.run_series(spec, adapter.open_series)
                self.assertTrue(report["quality_ok"], report)
                self.assertEqual(report["history"]["batches"], 1)
                proposal = plan()
                evidence = proposal["history"]["series"]
                self.assertEqual(evidence["samples"], samples)
                self.assertEqual(evidence["seconds"], report["makespan_seconds"])
                self.assertEqual(proposal["selected"], "series" if samples == 2 else None)
            replay = self.history.execute(json.loads(json.dumps(proposal)), None, open_series=adapter.open_series)
        self.assertTrue(replay["quality_ok"], replay)
        self.assertEqual(make_job.call_count, 3)
        self.assertEqual(plan()["history"]["series"]["samples"], 3)
        self.assertIsNone(self.history.plan(self.jobs)["selected"])
        # A different draw from the same workload can use this cost. A
        # reordered submission or a changed workload must collect its own.
        other = SeedSeries(dict(self.seeds, middle=11), make_job, self.verify, base="dropout")
        self.assertEqual(self.history.plan(self.jobs, series=other.spec("cpu"))["selected"], "series")
        for changed in (replace(spec, base="other"), replace(spec, tasks=spec.tasks[::-1])):
            self.assertIsNone(self.history.plan(self.jobs, series=changed)["selected"])

    def test_rejected_check_stops_later_work_and_records_no_successful_sample(self):
        checked = []

        def reject_second(job, result):
            random.random()
            torch.rand(1)
            checked.append(job.seed)
            return dict(quality_ok=len(checked) != 2)

        adapter = SeedSeries(self.seeds, self.recipe, reject_second, base="failed")
        spec = adapter.spec("cpu")
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        report = self.history.run_series(spec, adapter.open_series)
        self.assertEqual(py_state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertFalse(report["quality_ok"])
        self.assertEqual(checked, [29, 0])
        self.assertEqual(self.validations, [1, 2])
        first, failed, later = report["tasks"]
        self.assertTrue(first["quality_ok"])
        self.assertFalse(failed["quality_ok"])
        self.assertEqual(len(failed["attempts"]), 1)
        self.assertEqual(later["attempts"], [])
        self.assertEqual(later["failure"], "not_started")
        if find_spec("sqlite3"):
            plan = self.history.plan(self.jobs, series=spec)
            self.assertIsNone(plan["selected"])
            evidence = plan["history"]["series"]
            self.assertEqual((evidence["samples"], evidence["rejection"]), (0, "series_failed"))
            self.assertIsNone(self.history.plan({"last": self.jobs["last"]})["selected"])

    def test_checkpoints_cannot_turn_partial_work_into_a_series_timing(self):
        saved = Checkpoints(self.root / "snapshots", "partial")
        for resume in (False, True):
            with self.subTest(resume=resume):
                def make_job():
                    return self.recipe(checkpoints=replace(saved, resume=resume))

                adapter = SeedSeries(self.seeds, make_job, self.verify, base="checkpoint")
                report = self.history.run_series(adapter.spec("cpu"), adapter.open_series)
                self.assertFalse(report["quality_ok"])
                self.assertEqual(report["series"]["failure"], "startup_failed")
                self.assertTrue(all(row["attempts"] == [] for row in report["tasks"]))
        self.assertEqual((self.calls, self.stores), ([], []))
        self.assertFalse(saved.directory.exists())

    def test_open_series_binds_the_spec_and_checks_every_dispatch(self):
        make_job = Mock(side_effect=self.recipe)
        seeds = dict(self.seeds)
        adapter = SeedSeries(seeds, make_job, self.verify, base="bound")
        seeds.clear()
        spec = adapter.spec("cpu")
        self.assertEqual(spec, SeriesSpec(tuple(self.seeds), "cpu", "bound"))
        for changed in (replace(spec, base="other"), replace(spec, tasks=spec.tasks[::-1]),
                        replace(spec, resource="auto")):
            with self.subTest(spec=changed), self.assertRaises(ValueError):
                with adapter.open_series(changed):
                    self.fail("incompatible spec opened")
        make_job.assert_not_called()
        for args in (("first", ("cpu",), 1), ("last", ("mps",), 1), ("last", ("cpu",), 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                with adapter.open_series(spec) as run:
                    run(*args)
        self.assertEqual((self.calls, self.stores), ([], []))

    def test_failed_or_closed_session_cannot_be_reused(self):
        adapter = SeedSeries(self.seeds, self.recipe, self.verify, base="closed")
        with adapter.open_series(adapter.spec("cpu")) as closed:
            pass
        with self.assertRaises(ValueError):
            closed("last", ("cpu",), 1)
        failed = SeedSeries(self.seeds, self.recipe, Mock(side_effect=LookupError("check failed")), base="failed")
        with failed.open_series(failed.spec("cpu")) as run:
            with self.assertRaisesRegex(LookupError, "check failed"):
                run("last", ("cpu",), 1)
            for task in ("last", "first"):
                with self.assertRaises(ValueError):
                    run(task, ("cpu",), 1)
        self.assertEqual(self.validations, [1])

    def test_invalid_seeds_and_nonconcrete_devices_are_rejected_without_loading(self):
        make_job = Mock(side_effect=self.recipe)
        for seeds in ({}, {"one": 1}, {" ": 2, "b": 3}, {"a": 1, "b": 1},
                      {"a": 1, "b": 1 + 2**32}, {"a": True, "b": 2},
                      {"a": -1, "b": 2}, {"a": 2**64, "b": 2}):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                SeedSeries(seeds, make_job, self.verify, base="invalid")
        adapter = SeedSeries(self.seeds, make_job, self.verify, base="devices")
        for device in ("cpu", "mps", "cuda:0"):
            self.assertEqual(adapter.spec(device).resource, device)
        for device in ("", "auto", "cpu:1", "cuda:-1", "cuda", "other"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                adapter.spec(device)
        make_job.assert_not_called()
