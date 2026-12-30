"""Exercise both age-limit flags with real selection policies and no tensor runtime."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import make_dataclass
from io import StringIO
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import benchmarks
from forest_p._device_selection import AutoDevices


ROOT = Path(__file__).resolve().parents[2]
COPY = ROOT / "examples" / "train_transformer.py"
DECODER = ROOT / "benchmarks" / "hybrid_decoder_scaling.py"
AUTO = ("--mode", "cluster", "--device-policy", "auto")
ENTRIES = ((COPY, ("--cluster",), "--cache-dir"), (DECODER, AUTO, "--selection-cache"))


class SelectionAgeCliTests(unittest.TestCase):
    def setUp(self):
        shape = make_dataclass("Shape", ["name", "width", "heads", "ffn", "layers", "length"])
        tiny = SimpleNamespace(TINY=shape("tiny", 16, 2, 32, 1, 128), __file__=str(DECODER))
        self.cluster = SimpleNamespace(AutoDevices=AutoDevices, launch=Mock(), preview_devices=Mock(return_value={}))
        modules = {
            "torch": ModuleType("torch"), "torch.nn": SimpleNamespace(functional=None),
            "forest_p": SimpleNamespace(hybrid=SimpleNamespace(__file__=str(DECODER))),
            "forest_p.cluster": self.cluster,
            "forest_p.training": SimpleNamespace(Checkpoints=None, TrainingJob=lambda *a, **kw: SimpleNamespace(
                probe=Mock(), **kw)),
        }
        imports = patch.dict(sys.modules, modules)
        imports.start()
        self.addCleanup(imports.stop)
        # Keep standard-library helpers such as the shared payload meter importable.
        stubs = patch.multiple(benchmarks, create=True, tiny_decoder=tiny, hybrid_training=None, train=None)
        stubs.start()
        self.addCleanup(stubs.stop)
        self.main = {path: run_path(str(path))["main"] for path, _, _ in ENTRIES}

    def invoke(self, path, *args):
        with patch.object(sys, "argv", [str(path), *args]), redirect_stdout(StringIO()):
            self.main[path]()

    def preview(self, path, *args):
        self.cluster.preview_devices.reset_mock()
        self.invoke(path, *args, "--preview-devices")
        self.cluster.launch.assert_not_called()
        self.cluster.preview_devices.assert_called_once()
        call = self.cluster.preview_devices.call_args
        return call.args[0] if path == COPY else call.kwargs["device_selection"]

    def test_explicit_age_preserves_workload_and_zero_budget_for_each_store(self):
        for path, auto, cache in ENTRIES:
            for store in ((cache, "cache"), ("--history-dir", "history", "--reuse-calibrations")):
                with self.subTest(script=path.name, store=store):
                    args = (*auto, *store, "--probe-budget-seconds", "0")
                    default = self.preview(path, *args)
                    limited = self.preview(path, *args, "--max-age-seconds", "0.001")
                    self.assertEqual(default.max_age_seconds, 3600)
                    self.assertEqual(limited.max_age_seconds, .001)
                    self.assertEqual(default.workload, limited.workload)
                    self.assertEqual(limited.probe_budget_seconds, 0.)
                    self.assertEqual(limited.reuse_calibrations, "--history-dir" in store)

    def test_invalid_age_or_missing_store_rejected_before_launch(self):
        for path, auto, cache in ENTRIES:
            arguments = [(("--max-age-seconds", "10"), "--cluster" if path == COPY else "--device-policy auto"),
                         ((*auto, "--max-age-seconds", "10"), "--max-age-seconds requires --history-dir")]
            arguments.extend(((*auto, cache, "cache", "--max-age-seconds", age), "--max-age-seconds must be")
                             for age in ("0", "-1", "inf", "nan", "1e20"))
            for args, message in arguments:
                with self.subTest(script=path.name, args=args), redirect_stderr(StringIO()) as errors:
                    with self.assertRaises(SystemExit) as exc:
                        self.invoke(path, *args)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(message, errors.getvalue().splitlines()[-1])
        self.cluster.launch.assert_not_called()
        self.cluster.preview_devices.assert_not_called()

    def test_launcher_uses_the_preview_age(self):
        for path, auto, cache in ENTRIES:
            with self.subTest(script=path.name):
                self.cluster.launch.reset_mock()
                args = (*auto, cache, "cache", "--max-age-seconds", "2.75")
                expected = self.preview(path, *args)
                output = ("--output", str(DECODER.with_suffix(".unused"))) if path == DECODER else ()
                self.invoke(path, *args, *output)
                self.cluster.launch.assert_called_once()
                actual = self.cluster.launch.call_args.kwargs["device_selection"]
                self.assertEqual(actual.max_age_seconds, expected.max_age_seconds)
                self.assertEqual(actual.workload, expected.workload)

    def test_noncoordinator_does_not_need_local_history(self):
        self.invoke(DECODER, *AUTO, "--num-nodes", "2", "--node-rank", "1", "--master-port", "12510",
                    "--store-prefix", "check", "--max-age-seconds", "30")
        self.cluster.launch.assert_called_once()
        policy = self.cluster.launch.call_args.kwargs["device_selection"]
        self.assertEqual(policy.max_age_seconds, 30.)
        self.assertIsNone(policy.cache_dir)
        self.assertIsNone(policy.history_dir)


if __name__ == "__main__":
    unittest.main()
