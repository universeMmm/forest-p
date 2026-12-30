"""Timing is optional and describes only this invocation of TrainingJob.run."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.training import Checkpoints, CheckpointSession, TrainingJob


def recipe(**options):
    def batch(index, first, last, device):
        return torch.full((last - first, 1), index + 1., device=device)

    return TrainingJob(lambda: torch.nn.Linear(1, 1), lambda m: torch.optim.SGD(m.parameters(), lr=.001),
                       batch, lambda m, x: m(x).square().mean(), steps=5, batch_size=3, **options)


class TrainingWindowTests(unittest.TestCase):
    def test_training_example_and_serialized_checkpoint_windows(self):
        from benchmarks.validate_training_windows import compare

        with TemporaryDirectory() as folder:
            results = compare(Path(folder), "cpu")
        self.assertTrue(results["passed"])
        self.assertEqual(results["runs"]["done"]["timing_windows"], [])
        self.assertEqual([w["samples_by_rank"] for w in results["runs"]["resume"]["timing_windows"]],
                         [[21], [14]])

    def test_requires_positive_integer(self):
        for value in (0, -1, True, False, "1", 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "timing_window_steps"):
                recipe(timing_window_steps=value)

    def test_probe_and_default_run_ignore_timing(self):
        timed = recipe(timing_window_steps=9)
        with patch("forest_p.training.perf_counter", side_effect=AssertionError):
            baseline = replace(timed, timing_window_steps=None).run(device="cpu")
            with timed.probe(device="cpu") as update:
                update(0)
        self.assertNotIn("timing_windows", baseline.report)
        result = timed.run(device="cpu")
        self.assertNotIn("validation_seconds", result.report)
        torch.testing.assert_close(result.model.state_dict(), baseline.model.state_dict(), rtol=0., atol=0.)
        window, = result.report["timing_windows"]
        self.assertGreater(window["training_seconds"], 0)
        self.assertNotIn("valid_tokens", window)
        self.assertEqual(window["samples_by_rank"], [15])

    def test_actual_allocations_and_coordinator_boundaries(self):
        job = recipe(timing_window_steps=2)
        events = []
        history = []

        def update(index):
            events.append(index)
            counts = [[2, 1], [2, 1], [1, 2], [0, 3], [3, 0]][index]
            history.append(dict(allocations=counts, next_allocations=counts[::-1]))

        trainer = SimpleNamespace(rank=0, world_size=2, model=None, optimizer=None,
                                  _sync=lambda: events.append("sync"), report=lambda: dict(history=history))
        session = nullcontext((trainer, update, None, None))
        with patch.object(TrainingJob, "_session", return_value=session), \
                patch("forest_p.training.perf_counter", side_effect=[4., 6., 11., 14.]):
            report = job.run().report
            trainer.rank = 1
            self.assertNotIn("timing_windows", job.run().report)
        self.assertEqual(events, ["sync", 0, 1, "sync", 2, 3, "sync", 4, "sync", 0, 1, 2, 3, 4])
        self.assertEqual(report["timing_windows"], [
            dict(first_step=1, last_step=2, training_seconds=2., samples_by_rank=[4, 2], optimizer_steps=2),
            dict(first_step=3, last_step=4, training_seconds=5., samples_by_rank=[1, 5], optimizer_steps=2),
            dict(first_step=5, last_step=5, training_seconds=3., samples_by_rank=[3, 0], optimizer_steps=1),
        ])

    def test_all_masked_batches_still_cover_samples(self):
        def loss(model, values):
            selected = values[values[:, 0] > 3]
            return model(selected).square().sum(), len(selected)

        job = replace(recipe(timing_window_steps=2, normalization="tokens", microbatch_size=2), loss=loss)
        report = job.run(device="cpu").report
        self.assertEqual([(w["samples_by_rank"], w["optimizer_steps"], w["valid_tokens"])
                          for w in report["timing_windows"]], [([6], 0, 0), ([6], 1, 3), ([3], 1, 3)])
        self.assertEqual((report["optimizer_steps"], report["valid_tokens"]), (2, 6))

    def test_scheduler_and_checkpoint_costs_but_no_setup_or_validation(self):
        clock = 0

        class Scheduler(torch.optim.lr_scheduler.StepLR):
            def step(self):
                nonlocal clock
                clock += 2
                super().step()

        def validate(model):
            nonlocal clock
            clock += 100

        original = CheckpointSession.commit

        def commit(*args):
            nonlocal clock
            clock += 3
            original(*args)

        with TemporaryDirectory() as tmp, patch.object(CheckpointSession, "commit", commit), \
                patch("forest_p.training.perf_counter", side_effect=lambda: clock):
            job = recipe(timing_window_steps=2, validate=validate, checkpoints=Checkpoints(tmp, "cost"),
                         scheduler_factory=lambda opt: Scheduler(opt, 2))
            report = job.run(device="cpu").report
        self.assertEqual([w["training_seconds"] for w in report["timing_windows"]], [10, 10, 5])
        self.assertEqual(report["validation_seconds"], 100)
        self.assertEqual(clock, 2 + 25 + 100)

    def test_validation_without_windows_is_untimed(self):
        with patch("forest_p.training.perf_counter", side_effect=AssertionError):
            result = recipe(validate=lambda m: m.training).run(device="cpu")
        self.assertIs(result.validation, False)
        self.assertNotIn("validation_seconds", result.report)

    def test_resume_starts_fresh_window_and_completed_restart_is_empty(self):
        with TemporaryDirectory() as tmp:
            checkpoint = Checkpoints(tmp, "window", interval=2)
            job = recipe(timing_window_steps=3, checkpoints=checkpoint)
            replace(job, steps=1).run(device="cpu")
            resume = replace(job, checkpoints=replace(checkpoint, resume=True), timing_window_steps=2)
            result = resume.run(device="cpu")
            report = result.report
            self.assertEqual(report["resumed_from_step"], 1)
            self.assertEqual([(w["first_step"], w["last_step"], w["samples_by_rank"])
                              for w in report["timing_windows"]], [(2, 3, [6]), (4, 5, [6])])
            snapshot = torch.load(checkpoint.folder / report["checkpoint"], weights_only=True)
            self.assertNotIn("timing_windows", snapshot)
            self.assertNotIn("timing_window_steps", snapshot["config"])
            self.assertTrue(all("training_seconds" not in row for row in snapshot["history"]))
            with patch("forest_p.training.perf_counter", side_effect=AssertionError):
                done = resume.run(device="cpu").report
            self.assertEqual(done["timing_windows"], [])
            self.assertEqual(done["optimizer_steps"], 5)
            self.assertNotIn("timing_windows", replace(resume, timing_window_steps=None).run(device="cpu").report)


class TransformerTimingCliTests(unittest.TestCase):
    def invoke(self, *args):
        from examples import train_transformer

        with patch("sys.argv", ["train_transformer.py", *args]), redirect_stdout(StringIO()) as output:
            train_transformer.main()
        return json.loads(output.getvalue())

    def test_direct_cpu_timing_and_invalid_widths(self):
        result = self.invoke("--device", "cpu", "--steps", "3", "--timing-window-steps", "2")
        self.assertEqual([(w["first_step"], w["last_step"], w["samples_by_rank"])
                          for w in result["timing_windows"]], [(1, 2, [14]), (3, 3, [7])])
        timed = self.invoke("--device", "cpu", "--steps", "2", "--timing-window-steps", "2", "--trace-startup")
        trace = timed["startup"]
        self.assertGreater(trace["validation_s"], 0.)
        self.assertLess(trace["validation_s"] + timed["timing_windows"][0]["training_seconds"],
                        trace["worker_end"] - trace["worker_start"])
        for width in ("0", "-1", "1.5"):
            with self.subTest(width=width), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke("--timing-window-steps", width)

    def test_launcher_preserves_empty_windows_and_separates_history(self):
        from examples import train_transformer

        workloads = []

        def launch(worker, *, args, device_selection, **kwargs):
            workloads.append(device_selection.workload)
            job, path = args
            report = dict(optimizer_steps=3, devices=["cpu"], history=[dict(loss=1.)], resumed_from_step=3)
            if job.timing_window_steps is not None:
                report["timing_windows"] = []
            with patch.object(TrainingJob, "run", return_value=SimpleNamespace(report=report, validation=1.)):
                worker(SimpleNamespace(rank=1), job, path)
                self.assertFalse(path.exists())
                worker(SimpleNamespace(rank=0), job, path)
            return SimpleNamespace(selection={})

        with patch.object(train_transformer, "launch", launch):
            base = ["--cluster", "--history-dir", "history"]
            self.assertNotIn("timing_windows", self.invoke(*base))
            for width in ("1", "2"):
                result = self.invoke(*base, "--timing-window-steps", width)
                self.assertEqual(result["timing_windows"], [])
        self.assertEqual(len(set(workloads)), 3)
