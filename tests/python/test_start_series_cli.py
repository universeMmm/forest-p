"""Exercise the standalone series example on CPU and inspect its saved timings."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import torch
from examples import start_series as cli, variable_decoder


class StartSeriesArgumentsTests(unittest.TestCase):
    def test_only_matching_distribution_metadata_supplies_a_version(self):
        source = SimpleNamespace(__file__="source/forest_p/__init__.py")
        installed = SimpleNamespace(__file__="installed/forest_p/__init__.py")
        with patch.object(cli, "distribution", side_effect=PackageNotFoundError):
            self.assertIsNone(cli._installed_version(source))
        dist = SimpleNamespace(locate_file=Path("installed").joinpath, version="1.2.3",
                               read_text=lambda name: None)
        with patch.object(cli, "distribution", return_value=dist):
            self.assertIsNone(cli._installed_version(installed))
            dist.read_text = lambda name: "Wheel-Version: 1.0" if name == "WHEEL" else None
            self.assertIsNone(cli._installed_version(source))
            self.assertEqual(cli._installed_version(installed), "1.2.3")

    def test_inspect_defaults_and_explicit_fixed_choice(self):
        args = ["--history-dir", "times", "--remaining", "4", "--seeds", "1", "2"]
        parsed = cli.parse(args)
        self.assertEqual((parsed.mode, parsed.devices, parsed.fixed), ("inspect", ["cpu"], None))
        self.assertEqual((parsed.history_dir, parsed.remaining, parsed.seeds), (Path("times"), 4, [1, 2]))
        explicit = cli.parse([*args, "--devices", "cuda:0", "cpu", "--mode", "fixed", "--fixed", "cpu"])
        self.assertEqual((explicit.devices, explicit.fixed), (["cuda:0", "cpu"], "cpu"))

    def test_invalid_arguments_fail_before_any_work(self):
        args = ["--history-dir", "times", "--remaining", "3", "--seeds", "1", "2"]
        for invalid in (["--remaining", "0"], ["--steps", "-1"], ["--batch-size", "0"],
                        ["--lengths", "2", "257"], ["--lengths", "1"], ["--microbatch-size", "0"],
                        ["--batch-size", "3", "--microbatch-size", "4"], ["--environment", " "],
                        ["--devices", "cpu", "cpu"], ["--mode", "fixed"], ["--fixed", "cpu"],
                        ["--mode", "fixed", "--fixed", "cuda:0"], ["--seeds", "1"]):
            with self.subTest(invalid=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                cli.parse([*args, *invalid])
            self.assertEqual(caught.exception.code, 2)


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class StartSeriesCpuTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "history"

    def invoke(self, *options, seeds=(17, 18), remaining=3):
        argv = [cli.__file__, "--history-dir", str(self.directory), "--remaining", str(remaining),
                "--seeds", *map(str, seeds), "--steps", "2", "--lengths", "4", "6", "--batch-size", "3",
                *options]
        # Source-only test runs may have no installed distribution metadata.
        with patch.object(cli, "distribution", side_effect=PackageNotFoundError), patch.object(sys, "argv", argv), \
                patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)), \
                redirect_stdout(StringIO()) as output:
            cli.main()
        data = json.loads(output.getvalue())
        self.assertFalse(data["installed"])
        self.assertIsNone(data["trainer_version"])
        return data

    def inventory(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.directory.rglob("*") if p.is_file()}

    def assert_pair(self, data):
        report = data["report"]
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["history"], {"status": "recorded", "batches": 1})
        self.assertEqual([t["task"] for t in report["tasks"]], ["a", "b"])
        for task, seed in zip(report["tasks"], data["seeds"]):
            attempt, = task["attempts"]
            row = attempt["result"]
            self.assertEqual((row["seed"], row["devices"], row["optimizer_steps"]), (seed, ["cpu"], 2))
            self.assertTrue(row["metrics"]["quality_ok"])
            self.assertEqual(row["metrics"]["token_counts"], [9, 12])

    def test_inspect_learn_confirm_and_replan_with_real_durations(self):
        with patch.object(variable_decoder, "make_job", side_effect=AssertionError("inspect ran a job")):
            preview = self.invoke()
        self.assertIsNone(preview["report"])
        self.assertFalse(self.directory.exists())
        first = self.invoke("--mode", "learn")
        self.assert_pair(first)
        self.assertEqual(first["decision"]["action"], "first")
        self.assertEqual(first["decision"], preview["decision"])
        self.assertEqual(first["report"]["series_start"], first["decision"])
        second = self.invoke("--mode", "learn", seeds=(19, 20), remaining=2)
        self.assert_pair(second)
        self.assertEqual(second["decision"]["action"], "confirm")
        self.assertEqual(second["report"]["confirmation"]["sample_seconds"], first["report"]["makespan_seconds"])
        before = self.inventory()
        self.assertTrue(before)
        last = self.invoke(seeds=(21, 22), remaining=1)
        self.assertEqual(before, self.inventory())
        self.assertIsNone(last["report"])
        evidence = last["plan"]["history"]["series"]
        self.assertIn(evidence["samples"], (1, 2))
        if evidence["samples"] == 2:
            self.assertEqual((last["plan"]["selected"], last["decision"]["action"]), ("series", "execute"))
        else:
            self.assertIsNone(last["plan"]["selected"])
            self.assertEqual(last["decision"]["action"], "confirm")
            self.assertEqual(evidence["seconds"], second["report"]["makespan_seconds"])

    def test_fixed_price_is_reused_only_for_comparable_work(self):
        fixed = self.invoke("--mode", "fixed", "--fixed", "cpu")
        self.assert_pair(fixed)
        self.assertIsNone(fixed["plan"])
        self.assertIsNone(fixed["decision"])
        before = self.inventory()
        reuse = self.invoke(seeds=(29, 30), remaining=2)
        self.assertEqual(reuse["decision"]["action"], "confirm")
        self.assertEqual(reuse["plan"]["history"]["series"]["seconds"], fixed["report"]["makespan_seconds"])
        for change in (["--lengths", "6", "4"], ["--steps", "3"], ["--batch-size", "4"],
                       ["--microbatch-size", "1"], ["--environment", "other"]):
            with self.subTest(change=change):
                other = self.invoke(*change)
                self.assertEqual(other["decision"]["action"], "first")
                self.assertEqual(other["plan"]["history"]["series"]["samples"], 0)
        self.assertEqual(before, self.inventory())
