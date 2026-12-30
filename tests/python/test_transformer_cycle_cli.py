"""Train and preview the same ordered sequence lengths, including after a restart."""

from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from importlib.util import find_spec
from io import StringIO
import json
import pickle
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices

if __package__:
    from . import test_transformer_history_cli as fixture
else:
    import test_transformer_history_cli as fixture


class SequenceCycleCLI(unittest.TestCase):
    setUp = fixture.TransformerHistoryCliTests.setUp
    invoke = fixture.TransformerHistoryCliTests.invoke
    launch = fixture.TransformerHistoryCliTests.launch

    def test_invalid_cycles_fail_before_any_model_import_or_launch(self):
        invalid = [("--sequence-cycle", value) for value in
                   ("", ",", "4,", ",4", "4,,12", "4,  ,12", "1", "0,4", "17", "2.0", "4，12", "x", "1_2")]
        invalid += [("--model", "gpt2", "--sequence-cycle", "2,129"),
                    ("--cluster", "--sequence-cycle", "4,12", "--probe-window-steps", "2",
                     "--probe-repeats", "6")]
        for args in invalid:
            with self.subTest(args=args), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                self.invoke(*args)
            self.assertIn("--sequence-cycle", err.getvalue().splitlines()[-1])
        self.cli.TrainingJob.assert_not_called()
        self.cli.AutoDevices.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_defaults_and_all_reporting_paths(self):
        original = json.loads(self.invoke("--cluster"))
        self.assertNotIn("sequence_cycle", original)
        self.assertNotIn("step_cycle", self.cli.AutoDevices.call_args.kwargs)
        self.assertIs(self.cli.TrainingJob.call_args.args[2], self.cli.batch)
        self.cli.torch.get_num_threads = lambda: 2
        for options in (("--device", "cpu"), ("--device", "cpu", "--trace-startup")):
            out = json.loads(self.invoke(*options, "--sequence-cycle", "2, 16,2"))
            self.assertEqual(out["sequence_cycle"], [2, 16, 2])
            self.assertNotIn("step_cycle", out)
            self.assertEqual("startup" in out, "--trace-startup" in options)
        schedule = dict(covered=True, indices=[0, 1, 2, 0], classes=[0, 1, 0, 0], counts=[2, 1])
        self.selection = dict(source="budget", plan=dict(step_cycle=schedule))
        self.result.report["device_selection"] = self.selection
        for options in ((), ("--history-dir", "history"), ("--explain-selection",), ("--trace-startup",)):
            with self.subTest(options=options):
                out = json.loads(self.invoke("--cluster", "--sequence-cycle", "2,16,2", *options))
                self.assertEqual(out["sequence_cycle"], [2, 16, 2])
                self.assertEqual(out["step_cycle"], schedule)
                self.assertEqual("startup" in out, "--trace-startup" in options)
                recipe = self.cli.TrainingJob.call_args
                make_batch = recipe.args[2]
                self.assertIsInstance(make_batch, partial)
                self.assertIs(make_batch.func, self.cli.batch)
                self.assertEqual(make_batch.keywords["sequence_cycle"], (2, 16, 2))
                self.assertIs(recipe.kwargs["validate"], self.cli.validate)
                policy = self.cli.AutoDevices.call_args.kwargs
                self.assertEqual(policy["step_cycle"], (2, 16, 2))
                self.assertNotIn("repeats", policy)

    def test_preview_can_report_incomplete_coverage_without_importing_transformers(self):
        def preview(policy):
            return dict(plan=devices._probe_plan(policy, 2))

        self.cli.AutoDevices.side_effect = lambda probe, **kwargs: devices.AutoDevices(self.fail, **kwargs)
        options = ("--cluster", "--preview-devices", "--model", "gpt2", "--steps", "192",
                   "--sequence-cycle", "2,4,16,64,128")
        with patch.dict(sys.modules, {"forest_p.cluster": SimpleNamespace(preview_devices=preview),
                                      "transformers": None}):
            sparse = json.loads(self.invoke(*options))
            covered = json.loads(self.invoke(*options, "--probe-repeats", "4"))
        self.assertEqual(sparse["sequence_cycle"], [2, 4, 16, 64, 128])
        self.assertEqual(sparse["step_cycle"], sparse["plan"]["step_cycle"])
        self.assertFalse(sparse["step_cycle"]["covered"])
        self.assertEqual(sparse["plan"]["skip_reason"], "incomplete_step_coverage")
        self.assertTrue(covered["step_cycle"]["covered"])
        self.assertEqual(covered["step_cycle"]["counts"], [39, 39, 38, 38, 38])
        self.assertIs(self.cli.TrainingJob.call_args.args[2].func, self.cli._gpt_batch)
        self.assertIs(self.cli.TrainingJob.call_args.kwargs["validate"], self.cli._gpt_validate)
        self.cli.launch.assert_not_called()

    def test_history_and_checkpoint_keys_include_the_ordered_unseen_suffix(self):
        def keys(cycle, *extra):
            self.invoke("--cluster", "--checkpoint-dir", "snap", "--sequence-cycle", cycle, *extra)
            return self.cli.AutoDevices.call_args.kwargs["workload"], self.cli.Checkpoints.call_args.args[1]

        first = keys("4,4,4,12")
        self.assertEqual(first, keys("4,4,4,12", "--steps", "10", "--resume"))
        for other in ("4,4,12,4", "4,4,4,16", "4,4,4,12,4,4,4,12", "4," * 1000 + "12"):
            with self.subTest(cycle=other[:20]):
                alternate = keys(other)
                for old, new in zip(first, alternate, strict=True):
                    self.assertNotEqual(old, new)
                    self.assertEqual(len(old), len(new))


class SequenceCycleCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from forest_p._optional import optional_torch

        cls.torch, reason = optional_torch()
        if cls.torch is None:
            raise unittest.SkipTest(reason)
        from examples import train_transformer
        cls.example = train_transformer
        cls.addClassCleanup(cls.torch.set_num_threads, cls.torch.get_num_threads())
        cls.torch.set_num_threads(1)

    def run_cpu(self, *args):
        with patch.object(sys, "argv", ["train_transformer.py", "--device", "cpu", *args]), \
                redirect_stdout(StringIO()) as stream:
            self.example.main()
        return json.loads(stream.getvalue())

    def test_pickled_batches_replay_global_rows_at_sparse_indices(self):
        for model in ("copy", "gpt2"):
            with self.subTest(model=model):
                args = SimpleNamespace(model=model, steps=12, sequence_cycle=(2, 4, 16), seed=120,
                                       checkpoint_dir=None, timing_window_steps=None, preview_devices=True)
                job = pickle.loads(pickle.dumps(self.example._make_job(args)))

                def rows(step, start, stop):
                    part = job.batch(step, start, stop, "cpu")
                    return part["input_ids"] if model == "gpt2" else part

                for index, length in ((0, 2), (8, 16), (4, 4), (9, 2)):
                    full = rows(index, 0, job.batch_size)
                    self.assertEqual(full.size(1), length)
                    parts = self.torch.cat((rows(index, 0, 3), rows(index, 3, job.batch_size)))
                    self.assertTrue(self.torch.equal(full, parts))

    def test_copy_resume_continues_at_global_step_and_validation_length_is_fixed(self):
        opts = ("--sequence-cycle", "2,4,16", "--timing-window-steps", "3")
        with TemporaryDirectory() as folder:
            with patch.object(self.example, "batch", wraps=self.example.batch) as batches:
                full = self.run_cpu("--steps", "5", *opts)
            self.assertEqual(batches.call_args.args[0], -1)
            self.assertFalse(batches.call_args.kwargs)
            self.run_cpu("--steps", "2", "--checkpoint-dir", folder, *opts)
            resumed = self.run_cpu("--steps", "5", "--checkpoint-dir", folder, "--resume", *opts)
            self.assertEqual(resumed["resumed_from_step"], 2)
            self.assertEqual(resumed["sequence_cycle"], [2, 4, 16])
            for key in ("loss", "validation", "steps"):
                self.assertEqual(resumed[key], full[key])
            window, = resumed["timing_windows"]
            self.assertEqual((window["first_step"], window["last_step"], window["samples_by_rank"]), (3, 5, [21]))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                self.run_cpu("--steps", "5", "--checkpoint-dir", folder, "--resume", "--sequence-cycle", "2,16,4")

    @unittest.skipUnless(find_spec("transformers"), "requires forest-p[hf]")
    def test_gpt_token_counts_follow_the_partial_final_cycle(self):
        with patch.object(self.example, "_gpt_batch", wraps=self.example._gpt_batch) as batches:
            out = self.run_cpu("--model", "gpt2", "--steps", "4", "--sequence-cycle", "2,8,16",
                               "--timing-window-steps", "3")
        self.assertEqual(out["sequence_cycle"], [2, 8, 16])
        self.assertEqual(out["valid_tokens"], 16 * (1 + 7 + 15 + 1))
        self.assertEqual([w["valid_tokens"] for w in out["timing_windows"]], [16 * 23, 16])
        self.assertEqual(batches.call_args.args[0], -1)
        self.assertFalse(batches.call_args.kwargs)
