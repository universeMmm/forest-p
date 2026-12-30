"""Check the actual CLI dispatch, including failure paths, against real CPU jobs."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.__main__ import main
from forest_p._cli_training import _digest


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires PyTorch FileStore")
class TrainingCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recipe = self.root / "my model.py"
        self.ckpt = self.root / "saved"
        self.output = self.root / "result.json"
        self.hist = self.root / "history"
        self.command("init", self.recipe)

    def command(self, *args, fails=False):
        out, err = io.StringIO(), io.StringIO()
        argv, path, bytecode = sys.argv, sys.path, sys.dont_write_bytecode
        with redirect_stdout(out), redirect_stderr(err):
            status = main(list(map(str, args)))
        self.assertIs(sys.argv, argv)
        self.assertIs(sys.path, path)
        self.assertIs(sys.dont_write_bytecode, bytecode)
        self.assertEqual(status, int(fails), err.getvalue())
        if fails:
            self.assertEqual(out.getvalue(), "")
            error = json.loads(err.getvalue().splitlines()[-1])
            self.assertIs(error["passed"], False)
            return error
        return json.loads(out.getvalue())

    def append(self, source):
        with self.recipe.open("a", encoding="utf-8") as f:
            print("\n" + source, file=f)

    def test_init_no_clobber_and_no_main_block(self):
        data = self.recipe.read_bytes()
        self.command("init", self.recipe, fails=True)
        self.assertEqual(self.recipe.read_bytes(), data)
        self.append("if __name__ == '__main__': raise RuntimeError('unwanted training')")
        self.append("print('data loading log')")
        self.append("def model(): raise AssertionError('preview built model')")
        self.append("def batch(*args): raise AssertionError('preview accessed batch')")
        planned = self.command("plan", self.recipe, "--checkpoint-dir", self.ckpt, "--workload", "data-v1",
                               "--history-dir", self.hist, "--device", "cpu")
        self.assertEqual(planned["preview"]["source"], "manual")
        self.assertTrue(planned["has_check"])
        self.assertEqual(list(self.root.iterdir()), [self.recipe])

    def test_cpu_checkpoint_and_independent_check(self):
        train = self.command("train", self.recipe, "--device", "cpu", "--checkpoint-dir", self.ckpt,
                             "--steps", 2, "--require-check")
        self.assertIs(train["quality_ok"], True)
        resumed = self.command("resume", self.recipe, "--checkpoint-dir", self.ckpt, "--require-check",
                               "--output", self.output)
        self.assertEqual(resumed, json.loads(self.output.read_bytes()))
        self.assertEqual(resumed["workload"], train["workload"])
        self.assertEqual(resumed["check"]["optimizer_steps"], 4)
        self.assertEqual(resumed["resumed_from_step"], 2)
        self.assertEqual(resumed["selection"]["source"], "checkpoint")
        self.append("raise RuntimeError('report imported recipe')")
        summary = self.command("report", self.output)
        self.assertEqual(summary["device"], "cpu")
        self.assertEqual(summary["validation"], resumed["validation"])
        self.assertTrue(summary["quality_ok"])

    def test_change_interval_and_recover_prior_generation_without_overwriting(self):
        opts = [self.recipe, "--checkpoint-dir", self.ckpt]
        fresh = self.command("train", *opts, "--device", "cpu", "--steps", 3, "--checkpoint-interval", 2)
        self.assertEqual(fresh["checkpoint_summary"], dict(interval=2, commits=2, skipped={}))
        first, latest = sorted(self.ckpt.rglob("*.pt"))
        original = first.read_bytes()
        latest.write_bytes(b"interrupted copy")
        preview = self.command("plan", *opts, "--resume", "--checkpoint-interval", 3)
        self.assertEqual(preview["checkpoint_plan"], dict(interval=3, commits=2))
        self.assertEqual(preview["preview"]["checkpoint_skipped_hint"], {"integrity": 1})
        self.assertEqual(preview["preview"]["checkpoint_cursor_hint"], 2)
        resumed = self.command("resume", *opts, "--checkpoint-interval", 3, "--output", self.output)
        self.assertEqual(fresh["workload"], resumed["workload"])
        self.assertEqual(resumed["quality_ok"], True)
        self.assertEqual(resumed["resumed_from_step"], 2)
        self.assertEqual(resumed["checkpoint_summary"], dict(interval=3, commits=2, skipped={"integrity": 1}))
        self.assertEqual(self.command("report", self.output)["checkpoint_summary"], resumed["checkpoint_summary"])
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(latest.read_bytes(), b"interrupted copy")
        self.assertEqual(self.command("resume", *opts)["checkpoint_summary"]["commits"], 0)
        resumed.pop("sha256")
        resumed["checkpoint_summary"]["commits"] = 999
        resumed["sha256"] = _digest(resumed)
        self.output.write_text(json.dumps(resumed))
        self.assertIn("checkpoint summary", self.command("report", self.output, fails=True)["message"])

    def test_interval_must_be_positive_and_have_a_destination(self):
        for opts in (["--checkpoint-interval", 1],
                     ["--checkpoint-dir", self.ckpt, "--checkpoint-interval", 0]):
            self.command("train", self.recipe, *opts, fails=True)
        self.assertFalse(self.ckpt.exists())

    def test_resume_rejects_different_data_revision_or_source(self):
        opts = ["--checkpoint-dir", self.ckpt]
        self.command("train", self.recipe, "--device", "cpu", "--steps", 2, "--workload", "v1", *opts)
        before = {p: p.read_bytes() for p in self.ckpt.rglob("*") if p.is_file()}
        self.assertTrue(before)
        self.command("resume", self.recipe, "--workload", "v2", *opts, fails=True)
        self.append("# changed the script")
        self.command("resume", self.recipe, "--workload", "v1", *opts, fails=True)
        self.assertEqual(before, {p: p.read_bytes() for p in self.ckpt.rglob("*") if p.is_file()})

    def test_optional_check_does_not_certify_quality(self):
        self.append("compare = None")
        result = self.command("train", self.recipe, "--device", "cpu", "--output", self.output)
        self.assertIsNone(result["quality_ok"])
        self.assertIsNone(self.command("report", self.output)["quality_ok"])
        opts = ["--checkpoint-dir", self.ckpt]
        self.command("train", self.recipe, "--require-check", *opts, fails=True)
        self.command("train", self.recipe, "--history-dir", self.hist, "--workload", "one", *opts, fails=True)
        self.assertFalse(self.hist.exists())
        self.assertFalse(self.ckpt.exists())

    def test_failed_checks_never_return_success_receipts(self):
        for metrics in ("None", "{'quality_ok':1}", "{'quality_ok':False}",
                        "{'quality_ok':True, 'score':float('inf')}"):
            with self.subTest(metrics=metrics):
                self.append("def compare(result, job): return " + metrics)
                self.command("train", self.recipe, "--output", self.output, "--device", "cpu",
                             "--workload", "a", "--history-dir", self.hist, fails=True)
                self.assertFalse(self.output.exists())

    def test_history_requires_revision_and_plan_does_not_write(self):
        opts = ["--device", "cpu", "--history-dir", self.hist]
        self.command("train", self.recipe, *opts, fails=True)
        opts += ["--workload", "dataset-v1"]
        self.assertIs(self.command("train", self.recipe, *opts)["quality_ok"], True)
        before = {p: p.read_bytes() for p in self.hist.rglob("*") if p.is_file()}
        self.command("plan", self.recipe, *opts)
        self.assertEqual(before, {p: p.read_bytes() for p in self.hist.rglob("*") if p.is_file()})

    def test_existing_or_conflicting_output_prevents_recipe_import(self):
        self.append("raise RuntimeError('must not import')")
        self.output.write_text("existing")
        for dest in (self.output, self.ckpt, self.hist):
            error = self.command("train", self.recipe, "--output", dest, "--checkpoint-dir", self.ckpt,
                                 "--history-dir", self.hist / "subdir", "--workload", "one", fails=True)
            self.assertIn("--output", error["message"])
        self.assertEqual(self.output.read_text(), "existing")

    def test_report_on_one_device_and_rejection_of_edited_result(self):
        row = self.command("train", self.recipe, "--device", "cpu")
        row.pop("sha256")
        row["selection"].pop("reason", None)
        row["selection"]["source"] = "only_device"
        self.output.write_text(json.dumps(dict(row, sha256=_digest(row))))
        self.assertEqual(self.command("report", self.output)["reason"], "only_device")
        row["quality_ok"] = False
        for checksum in ("old", _digest(row)):
            self.output.write_text(json.dumps(dict(row, sha256=checksum)))
            self.command("report", self.output, fails=True)

    def test_report_accepts_scalar_tensor_and_normalizes_numeric_keys(self):
        self.append("def validate(net): return loss(net, batch(100, 0, 7, next(net.parameters()).device))")
        row = self.command("train", self.recipe, "--device", "cpu", "--output", self.output)
        self.assertIsInstance(row["validation"], float)
        self.assertTrue(self.command("report", self.output)["quality_ok"])
        self.output.write_text('{"steps":99,' + self.output.read_text()[1:])
        self.assertIn("Duplicate", self.command("report", self.output, fails=True)["message"])
        self.append("compare = None\ndef validate(net): return {2:0.1, 10:0.2}")
        saved = self.root / "other.json"
        self.command("train", self.recipe, "--device", "cpu", "--output", saved)
        self.assertEqual(self.command("report", saved)["validation"], {"2": 0.1, "10": 0.2})

    def test_history_filename_collision_prevents_training(self):
        from forest_p._selection_history import _FILE
        args = ["--device", "cpu", "--workload", "v1", "--history-dir", self.root, "--checkpoint-dir", self.ckpt]
        error = self.command("train", self.recipe, *args, "--output", self.root / _FILE, fails=True)
        self.assertIn("--output", error["message"])
        self.assertFalse(self.ckpt.exists())

    def test_bad_script_and_early_exit_are_failures(self):
        for code in ("pass", "make_job = lambda: 7", "raise SystemExit(0)"):
            self.recipe.write_text(code)
            self.command("plan", self.recipe, fails=True)

    def test_invalid_parameters_fail_before_import(self):
        self.append("raise RuntimeError('must not import')")
        for args in (("--steps", "0"), ("--probe-budget-seconds", "nan"), ("--workload", " ")):
            err = self.command("train", self.recipe, *args, fails=True)
            self.assertEqual(err["error"], "ValueError")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["resume", str(self.recipe), "--device", "cpu", "--checkpoint-dir", str(self.ckpt)])
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["train", str(self.recipe), "--device", "cuda:256"])

    def test_doctor_failure_exit_code(self):
        with patch("forest_p._cli_doctor.doctor", return_value=dict(passed=False)), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["doctor"]), 1)

