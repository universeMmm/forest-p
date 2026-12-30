"""Exercise the installed CLI dispatch on the example's real two-worker CPU state."""
from contextlib import redirect_stderr
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from shutil import copyfile, copytree
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.__main__ import main
from forest_p._cli_training import _digest

if __package__:
    from . import test_training_cli as cli
else:
    import test_training_cli as cli


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires PyTorch FileStore")
class RootCliTests(unittest.TestCase):
    command = cli.TrainingCliTests.command
    append = cli.TrainingCliTests.append

    @classmethod
    def setUpClass(cls):
        from examples import resume_root

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.state = Path(tmp.name) / "pair"
        cls.source = Path(resume_root.__file__)
        resume_root.start(cls.state, "cpu", interrupt=False)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recipe = self.root / "my recipe.py"
        copyfile(self.source, self.recipe)
        self.ckpt = copytree(self.state, self.root / "pair")
        self.output = self.root / "receipt.json"
        self.weights = self.root / "weights.pt"
        self.opts = ("resume-root", self.recipe, "--checkpoint-dir", self.ckpt, "--device", "cpu")

    def snapshots(self):
        return {p.name: p.read_bytes() for p in self.ckpt.rglob("*.pt")}

    def test_resume_export_and_repeat_verify_the_same_finished_job(self):
        key = "demo-root-v1"
        data = self.command(*self.opts, "--workload", key, "--checkpoint-interval", 2,
                            "--require-check", "--export-weights", self.weights, "--output", self.output)
        self.assertEqual(data, json.loads(self.output.read_bytes()))
        self.assertEqual(data["command"], "resume-root")
        self.assertEqual(data["workload"], sha256(key.encode()).hexdigest())
        self.assertEqual(data["recipe_sha256"], sha256(self.recipe.read_bytes()).hexdigest())
        self.assertEqual(data["selection"]["source"], "manual")
        self.assertEqual(data["selection"]["action"], "direct")
        self.assertEqual(data["recovery"], dict(initial_ranks=2, executed_steps=3, batch_size=8,
                                               checkpoint_interval=2, samples_by_rank=[32],
                                               retired_samples_by_rank=[8]))
        self.assertEqual((data["resumed_from_step"], data["steps"], data["valid_tokens"]), (2, 5, 26))
        self.assertEqual((data["optimizer_steps"], data["check"]["scheduler_epoch"]), (4, 4))
        self.assertTrue(data["quality_ok"])
        for metric in ("step_loss_gap", "validation_gap", "parameter_gap", "momentum_gap"):
            self.assertLessEqual(data["check"][metric], 2e-5)
        self.assertEqual(sorted(int(name.split("-")[0]) for name in self.snapshots()), [2, 4, 5])
        for private in (key, str(self.root), "demo-helper"):
            self.assertNotIn(private, self.output.read_text())
        self.assertFalse(any("host" in rank for rank in data["selection"]["roster"]))

        before = self.snapshots()
        repeat = self.command(*self.opts, "--host", socket.gethostname(), "--require-check")
        self.assertEqual(repeat["resumed_from_step"], 5)
        self.assertEqual(repeat["recovery"]["executed_steps"], 0)
        self.assertEqual(repeat["validation"], data["validation"])
        self.assertEqual(repeat["check"], data["check"])
        self.assertEqual(self.snapshots(), before)

        self.recipe.write_text("raise RuntimeError('recipe imported by report')")
        with patch.object(torch, "load", side_effect=AssertionError("report deserialized state")):
            report = self.command("report", self.output, "--verify-export", self.weights)
        self.assertEqual(report["recovery"], data["recovery"])
        self.assertEqual(report["device"], "cpu")
        self.assertTrue(report["export_verified"])
        self.weights.write_bytes(b"changed")
        self.command("report", self.output, "--verify-export", self.weights, fails=True)

    def test_ordinary_resume_cannot_implicitly_shrink_or_replace_identity(self):
        before = self.snapshots()
        self.command("resume", self.recipe, "--checkpoint-dir", self.ckpt, "--workload", "demo-root-v1", fails=True)
        for extra in (("--host", "demo-helper"), ("--steps", 1), ("--workload", "different"),
                      ("--omit-frozen",), ("--workload", "  ")):
            with self.subTest(extra=extra):
                self.command(*self.opts, *extra, fails=True)
        self.assertEqual(self.snapshots(), before)

    def test_workload_function_or_explicit_key_is_required(self):
        self.append("del checkpoint_workload")
        self.assertIn("--workload", self.command(*self.opts, fails=True)["message"])
        self.command(*self.opts, "--workload", "other-data-v2", fails=True)
        result = self.command(*self.opts, "--workload", "demo-root-v1", "--steps", 4)
        self.assertEqual((result["resumed_from_step"], result["steps"], result["valid_tokens"]), (2, 4, 20))
        self.assertEqual(result["recovery"]["executed_steps"], 2)

    def test_workload_disagreement_rejected_before_model_construction(self):
        self.append("def model(): raise AssertionError('constructed model')")
        self.assertIn("checkpoint_workload", self.command(*self.opts, "--workload", "other", fails=True)["message"])
        for value in ("None", "False", "''", "' '"):
            with self.subTest(value=value):
                self.append("def checkpoint_workload(job): return " + value)
                error = self.command(*self.opts, "--workload", "demo-root-v1", fails=True)
                self.assertIn("checkpoint_workload", error["message"])
        self.assertEqual(len(self.snapshots()), 1)

    def test_required_device_and_directory_no_automatic_routing_options(self):
        for options in (("--device", "cpu"), ("--checkpoint-dir", str(self.ckpt)),
                        ("--checkpoint-dir", str(self.ckpt), "--device", "auto"),
                        ("--checkpoint-dir", str(self.ckpt), "--device", "cpu", "--probe-budget-seconds", "1"),
                        ("--checkpoint-dir", str(self.ckpt), "--device", "cpu", "--history-dir", str(self.root))):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                main(["resume-root", str(self.recipe), *options])
            self.assertEqual(raised.exception.code, 2)

    def test_invalid_options_and_checkpoint_output_conflicts_fail_before_recipe_import(self):
        self.append("raise AssertionError('unexpected import')")
        before = self.snapshots()
        namespace, = self.ckpt.glob("forest-p-v1-*")
        for option, value in (("--host", " "), ("--checkpoint-interval", 0), ("--checkpoint-interval", -1),
                              ("--output", self.ckpt / "report.json"), ("--export-weights", namespace / "file.pt"),
                              ("--export-adapter", self.ckpt / "adapter")):
            with self.subTest(option=option, value=value):
                error = self.command(*self.opts, option, value, fails=True)
                self.assertEqual(error["error"], "ValueError")
        self.assertEqual(self.snapshots(), before)

    def test_failed_comparison_never_publishes_and_completed_state_can_be_rechecked(self):
        original = self.recipe.read_bytes()
        self.append("def compare(result, job): return {'quality_ok': False}")
        options = (*self.opts, "--require-check", "--output", self.output, "--export-weights", self.weights)
        error = self.command(*options, fails=True)
        self.assertIn("quality_ok", error["message"])
        self.assertFalse(self.output.exists() or self.weights.exists())
        self.recipe.write_bytes(original)
        verified = self.command(*options)
        self.assertEqual(verified["recovery"]["executed_steps"], 0)
        self.assertTrue(verified["quality_ok"])

    def test_missing_comparison_requires_explicitly_allowing_unchecked_results(self):
        self.append("compare = None")
        self.command(*self.opts, "--require-check", fails=True)
        self.assertEqual(len(self.snapshots()), 1)
        receipt = self.command(*self.opts)
        self.assertIsNone(receipt["quality_ok"])
        self.assertIsNone(receipt["check"])

    def test_relative_paths_are_bound_before_recipe_changes_directory(self):
        self.append("os.chdir('other')")
        other = self.root / "other"
        other.mkdir()
        original = Path.cwd()
        try:
            os.chdir(self.root)
            self.command("resume-root", self.recipe.name, "--device", "cpu", "--checkpoint-dir", self.ckpt.name,
                         "--output", self.output.name, "--export-weights", self.weights.name)
        finally:
            os.chdir(original)
        self.assertTrue(self.output.is_file() and self.weights.is_file())
        self.assertFalse(list(other.iterdir()))

    def test_report_rejects_inconsistent_recovery_even_with_updated_checksum(self):
        valid = self.command(*self.opts)
        for section, key, value in (("recovery", "initial_ranks", 1), ("recovery", "executed_steps", 2),
                                    ("recovery", "batch_size", 9), ("recovery", "checkpoint_interval", True),
                                    ("recovery", "samples_by_rank", [31]), ("recovery", "samples_by_rank", [16, 16]),
                                    ("recovery", "retired_samples_by_rank", []), ("recovery", "extra", 1),
                                    ("selection", "source", "checkpoint"), ("selection", "action", "probe"),
                                    (None, "resumed_from_step", 0), (None, "recovery", None),
                                    (None, "command", "resume")):
            with self.subTest(section=section, key=key, value=value):
                body = deepcopy(valid)
                (body[section] if section else body)[key] = value
                del body["sha256"]
                self.output.write_text(json.dumps(dict(body, sha256=_digest(body))))
                self.assertEqual(self.command("report", self.output, fails=True)["error"], "ValueError")
