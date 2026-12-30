"""Checked dispatch, history isolation and artifact verification for real CPU seeds."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.__main__ import main
from forest_p._cli_experiments import _contract, _isolated, _make, _worker, summarize
from forest_p._cli_training import _digest, _recipe


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires PyTorch FileStore")
class ExperimentCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.history = self.root / "history"
        self.script = self.root / "my job.py"
        self.receipt = self.root / "pair.json"
        self.models = self.root / "exports"
        self.cli("init", self.script)

    def cli(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main(list(map(str, args)))
        self.assertEqual(status, code, err.getvalue())
        if out.getvalue():
            return json.loads(out.getvalue())
        return json.loads(err.getvalue().splitlines()[-1])

    def pair(self, *args, seeds=(101, 102), code=0):
        return self.cli("experiments", self.script, "--seeds", *seeds, "--workload", "v1",
                        "--history-dir", self.history, *args, code=code)

    def test_read_only_inspect_then_automatic_cold_start_and_confirmation(self):
        preview = self.pair()
        self.assertIsNone(preview["report"])
        self.assertIsNone(preview["plan"]["selected"])
        self.assertEqual(preview["advice"]["action"], "first")
        self.assertFalse(self.history.exists())
        for mode in ("confirm", "auto"):
            self.assertFalse(self.pair("--run", mode, code=1)["passed"])
        self.assertFalse(self.history.exists())
        first = self.pair("--run", "learn")
        self.assertTrue(first["report"]["quality_ok"])
        self.assertEqual(first["advice"]["action"], "first")
        self.assertEqual(first["report"]["series_start"]["action"], "first")
        self.assertEqual(self.pair()["advice"]["action"], "confirm")
        # Eliminate timer noise for this dispatch test. The drift threshold
        # has dedicated tests and is left intact for end-to-end measurements.
        with patch("forest_p._experiment_history._changed", return_value=False):
            second = self.pair("--run", "confirm")
            self.assertTrue(summarize(second)["quality_ok"])
            self.assertEqual(self.pair()["plan"]["selected"], "series")
            result = self.pair("--run", "auto")
            self.assertEqual(summarize(result)["selected"], "series")

    def test_eligibility_scope_is_conservative_and_includes_export(self):
        original = self.pair()["workload"]
        for item in (self.pair(seeds=(101, 103)), self.pair("--steps", 2), self.pair("--export", "weights")):
            self.assertNotEqual(item["workload"], original)
        first = self.pair("--run", "cpu", "--interchangeable")
        second = self.pair("--interchangeable", seeds=(201, 202))
        self.assertEqual(first["workload"], second["workload"])
        self.assertNotEqual(first["workload"], original)
        self.assertEqual(second["plan"]["history"]["series"]["samples"], 1)
        self.assertEqual(self.pair()["plan"]["history"]["series"]["samples"], 0)
        with self.script.open("a") as stream:
            stream.write("\n# new recipe revision\n")
        self.assertNotEqual(self.pair()["workload"], original)

    def test_verify_individual_checked_weights_without_importing_script(self):
        data = self.pair("--run", "cpu", "--export", "weights", "--export-dir", self.models,
                         "--output", self.receipt)
        self.assertEqual(data, json.loads(self.receipt.read_bytes()))
        self.assertEqual(len(list(self.models.iterdir())), 2)
        self.script.write_text("raise AssertionError('report loaded the recipe')")
        info = self.cli("report", self.receipt, "--verify-export", self.models)
        self.assertEqual([row["seed"] for row in info["tasks"]], [101, 102])
        self.assertTrue(all(row["export_verified"] for row in info["tasks"]))
        a, b = sorted(self.models.glob("*.pt"))
        self.assertNotEqual(sha256(a.read_bytes()).digest(), sha256(b.read_bytes()).digest())
        a.write_bytes(b.read_bytes())
        self.assertFalse(self.cli("report", self.receipt, "--verify-export", self.models, code=1)["passed"])

    def test_missing_check_nonfinite_result_failed_seed_and_unstarted_suffix(self):
        original = self.script.read_bytes()
        self.script.write_bytes(original + b"\ndel compare\n")
        self.assertFalse(self.pair("--run", "cpu", code=1)["passed"])
        self.assertFalse(self.history.exists())
        for body in ("dict(quality_ok=False)", "dict(quality_ok=True, score=float('nan'))"):
            self.script.write_bytes(original + f"\ndef compare(result,job): return {body}\n".encode())
            data = self.pair("--run", "cpu", code=1)
            self.assertFalse(data["report"]["quality_ok"])
            self.assertEqual(data["report"]["tasks"][1]["failure"], "not_started")
            self.assertIsNone(self.pair()["plan"]["selected"])
            with self.assertRaises(ValueError):
                summarize(data)

    def test_reject_rehashed_edit_of_seed_assignment_and_check(self):
        good = self.pair("--run", "cpu")
        for path, value in ((("seed",), 102), (("devices",), ["mps"]), (("optimizer_steps",), 10),
                            (("metrics", "check", "quality_ok"), 1)):
            data = deepcopy(good)
            result = data["report"]["tasks"][0]["attempts"][0]["result"]
            for field in path[:-1]:
                result = result[field]
            result[path[-1]] = value
            data.pop("sha256")
            data["sha256"] = _digest(data)
            with self.subTest(path=path), self.assertRaises(ValueError):
                summarize(data)

    def test_invalid_inputs_and_preexisting_destinations_do_not_execute(self):
        self.receipt.write_text("retain")
        self.models.mkdir()
        for args in (("--run", "cpu", "--output", self.receipt),
                     ("--run", "cpu", "--export", "weights", "--export-dir", self.models),
                     ("--run", "cpu", "--export", "weights"), ("--run", "parallel"), ("--run", "joint"),
                     ("--remaining", 0), ("--run", "cpu", "--remaining", 3), ("--output", self.receipt)):
            with self.subTest(args=args):
                self.assertFalse(self.pair(*args, code=1)["passed"])
        self.pair("--run", "cpu", seeds=(1, 1 + 2**32), code=1)
        self.assertEqual(self.receipt.read_text(), "retain")
        self.assertFalse(self.history.exists())

    def test_isolated_worker_rechecks_source_and_plan(self):
        with _recipe(self.script) as (module, digest):
            contract = _contract(module, _make(module, None))
        spec = dict(recipe=str(self.script), digest=digest, contract=contract, export=None, steps=None)
        result = _isolated(spec, 777, joint=False)
        self.assertTrue(result["quality_ok"])
        self.assertEqual(result["seed"], 777)
        with self.assertRaisesRegex(ValueError, "workload changed"):
            _worker(dict(spec, contract="ab"), 888, self.receipt)
        self.script.write_text("raise AssertionError('executed changed code')")
        with self.assertRaisesRegex(ValueError, "script changed"):
            _worker(spec, 888, self.receipt)
        self.assertFalse(self.receipt.exists())

    @unittest.skipUnless(find_spec("peft") and find_spec("transformers"), "requires LoRA")
    def test_verified_adapter_per_seed(self):
        self.script = self.root / "qv.py"
        self.cli("init", self.script, "--template", "qwen2-lora")
        data = self.pair("--run", "cpu", "--export", "adapter", "--export-dir", self.models)
        summary = summarize(data, self.models)
        self.assertEqual([item["valid_tokens"] for item in summary["tasks"]], [62, 62])
        self.assertTrue(all(item["export"]["parameter_count"] == 896 for item in summary["tasks"]))
        (self.models / "seed-101.adapter" / "adapter_config.json").write_text("{}")
        with self.assertRaises(ValueError):
            summarize(data, self.models)
