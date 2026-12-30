"""Check TinyDecoder selection flags without loading a tensor library."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import make_dataclass
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import benchmarks
from benchmarks.report import write_json_atomic


SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "hybrid_decoder_scaling.py"


class DecoderLoadCliTests(unittest.TestCase):
    def setUp(self):
        tiny = make_dataclass("Shape", ["name", "width", "heads", "ffn", "layers", "length"])
        shape = SimpleNamespace(TINY=tiny("tiny", 16, 2, 32, 1, 128), __file__=str(SCRIPT))
        stubs = patch.multiple(benchmarks, create=True, tiny_decoder=shape,
                               hybrid_training=SimpleNamespace(), train=SimpleNamespace())
        stubs.start()
        self.addCleanup(stubs.stop)
        cluster = SimpleNamespace(launch=Mock(), AutoDevices=Mock())
        engine = SimpleNamespace(hybrid=SimpleNamespace(__file__=str(SCRIPT)))
        modules = {"torch": ModuleType("torch"), "torch.nn": SimpleNamespace(functional=None),
                   "forest_p": engine, "forest_p.cluster": cluster}
        imports = patch.dict(sys.modules, modules)
        imports.start()
        self.addCleanup(imports.stop)
        self.cluster = cluster
        spec = spec_from_file_location("decoder_cli", SCRIPT)
        self.cli = module_from_spec(spec)
        spec.loader.exec_module(self.cli)

    def invoke(self, *args):
        with patch.object(sys, "argv", [str(SCRIPT), "--output", str(SCRIPT.with_suffix(".unused")), *args]):
            self.cli.main()

    def test_prefix_baseline_requires_cluster_auto_and_a_length_cycle(self):
        cycle = ["--length-cycle", "16,128"]
        auto = ["--device-policy", "auto"]
        for invalid in (["--mode", "cluster", *auto], ["--mode", "cluster", *cycle],
                        ["--mode", "native", *auto, *cycle], ["--mode", "hybrid", *auto, *cycle]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid, "--prefix-probes")
        self.cluster.AutoDevices.assert_not_called()
        self.cluster.launch.assert_not_called()

    def test_length_cycle_passes_ordered_classes_and_isolates_the_prefix_baseline(self):
        auto = ["--mode", "cluster", "--device-policy", "auto"]
        self.invoke(*auto)
        self.assertNotIn("step_cycle", self.cluster.AutoDevices.call_args.kwargs)
        cycle = (16,) * 7 + (128,) * 7
        flags = [*auto, "--length-cycle", ",".join(map(str, cycle)), "--steps", "8", "--announce-next-length"]
        schedule = Mock(return_value=dict(covered=True, indices=[0, 1, 2, 3, 4, 7]))
        with patch.dict(sys.modules, {"forest_p._probe_schedule": SimpleNamespace(make_schedule=schedule)}):
            self.invoke(*flags)
            schedule.assert_called_once_with(cycle, 8, 5)
            policy = self.cluster.AutoDevices.call_args.kwargs
            self.assertEqual(policy["step_cycle"], cycle)
            self.assertEqual(policy["repeats"], 5)
            # Even if both modes see identical rows they must not share history.
            schedule.return_value = dict(covered=True, indices=list(range(6)))
            self.invoke(*flags)
            contiguous = self.cluster.AutoDevices.call_args.kwargs
            self.assertNotEqual(contiguous["workload"], policy["workload"])
            schedule.reset_mock()
            self.invoke(*flags, "--prefix-probes")
            schedule.assert_not_called()
            prefix = self.cluster.AutoDevices.call_args.kwargs
            self.assertNotIn("step_cycle", prefix)
            self.assertNotEqual(prefix["workload"], contiguous["workload"])

    def test_phase_trace_is_limited_to_one_host_and_training(self):
        for invalid in (["--mode", "cluster", "--num-nodes", "2", "--master-port", "12480",
                         "--store-prefix", "trial"], ["--target-loss", "2.5"],
                        ["--make-fixture"]):
            with self.subTest(invalid=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid, "--trace-phases")
        self.cluster.launch.assert_not_called()

    def test_startup_trace_requires_native_or_cluster_launcher_and_phase_clocks(self):
        for invalid in ([], ["--mode", "cluster"], ["--trace-phases", "--mode", "hybrid"],
                        ["--trace-phases", "--rank", "0"], ["--trace-phases", "--num-nodes", "2"],
                        ["--trace-phases", "--target-loss", "2.5", "--validate-every", "1", "--num-nodes", "2"]):
            with self.subTest(invalid=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid, "--trace-startup")
        self.cluster.launch.assert_not_called()

    def test_startup_sidecar_orders_launcher_around_staged_publication(self):
        def finish(*_, args, **kwargs):
            self.assertTrue(args[0].trace_startup)
            self.assertNotEqual(args[0].output, output)
            args[0].output.write_text(json.dumps(dict(devices=["mps", "cpu"], seed=1, steps=1,
                                                     tokens_per_second=100., validation={},
                                                     phase_clock=dict(worker_start=4., training_start=5.,
                                                                      training_end=6., validation_start=7.,
                                                                      validation_end=8.))))
            return SimpleNamespace(selection=dict(source="measured"))

        def publish(path, result):
            if path == sidecar:
                self.assertTrue(output.is_file())
                self.assertFalse(self.cluster.launch.call_args.kwargs["args"][0].output.exists())
            write_json_atomic(path, result, overwrite=False)

        self.cluster.launch.side_effect = finish
        self.cli.common.publish = publish
        self.cli._SCRIPT_START, self.cli._IMPORTS_END = 1., 2.
        self.cli.time = SimpleNamespace(perf_counter=Mock(side_effect=[3., 9., 10.]))
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            output = Path(folder) / "report.json"
            sidecar = Path(str(output) + ".startup.json")
            self.invoke("--output", str(output), "--mode", "cluster", "--device-policy", "auto",
                        "--history-dir", folder, "--trace-phases", "--trace-startup")
            self.assertEqual(json.loads(sidecar.read_bytes()),
                             dict(script_start=1., imports_end=2., launch_start=3., launcher_end=10.))
            self.assertEqual(json.loads(output.read_bytes())["phase_clock"],
                             dict(worker_start=4., training_start=5., training_end=6., validation_start=7.,
                                  validation_end=8., publication_start=9.))

    def test_native_trace_rejects_existing_sidecar_before_work_and_leaves_legacy_output_alone(self):
        self.cli.torch.device = Mock(return_value=SimpleNamespace(type="cpu"))
        self.cli.launch = Mock()
        self.cli.common.publish = Mock()
        self.cli.time = SimpleNamespace(perf_counter=Mock(side_effect=[3., 5.]))
        with TemporaryDirectory() as folder:
            output = Path(folder) / "native.json"
            sidecar = Path(str(output) + ".startup.json")
            flags = ["--output", str(output), "--trace-phases"]
            self.invoke(*flags)
            self.cli.time.perf_counter.assert_not_called()
            self.cli.common.publish.assert_not_called()
            self.invoke(*flags, "--trace-startup")
            self.cli.common.publish.assert_called_once_with(sidecar, dict(
                script_start=self.cli._SCRIPT_START, imports_end=self.cli._IMPORTS_END,
                launch_start=3., launcher_end=5.))
            sidecar.write_text("owned")
            with self.assertRaises(FileExistsError):
                self.invoke(*flags, "--trace-startup")
            self.assertEqual(self.cli.launch.call_count, 2)
            self.assertEqual(sidecar.read_text(), "owned")

    def test_no_completed_startup_trace_after_launcher_error(self):
        self.cluster.launch.side_effect = RuntimeError("launcher failed")
        self.cli.common.publish = Mock()
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "launcher failed"):
                self.invoke("--mode", "cluster", "--output", str(Path(folder) / "new.json"),
                            "--trace-phases", "--trace-startup")
            self.assertFalse(list(Path(folder).iterdir()))
        self.cli.common.publish.assert_not_called()

    def test_load_check_requires_cluster_and_auto_policy(self):
        for invalid in ([], ["--mode", "cluster"], ["--mode", "native", "--device-policy", "auto"],
                        ["--mode", "hybrid", "--device-policy", "auto"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid, "--check-cpu-load")
        self.cluster.launch.assert_not_called()

    def test_load_check_with_zero_budget_preserves_fixed_rank_options(self):
        args = ["--mode", "cluster", "--device-policy", "auto"]
        self.invoke(*args)
        self.assertFalse(self.cluster.AutoDevices.call_args.kwargs["check_cpu_load"])
        self.invoke(*args, "--check-cpu-load", "--probe-budget-seconds", "0", "--fixed-ranks", "1")
        policy = self.cluster.AutoDevices.call_args.kwargs
        self.assertTrue(policy["check_cpu_load"])
        self.assertEqual(policy["fixed_ranks"], (1,))
        self.assertEqual(policy["probe_budget_seconds"], 0.)
        self.assertIsNone(policy["history_dir"])
        self.assertIsNone(policy["cache_dir"])
        self.assertIs(self.cluster.launch.call_args.kwargs["device_selection"], self.cluster.AutoDevices.return_value)

    def test_guard_needs_cluster_auto_and_an_explicit_budget(self):
        auto = ["--mode", "cluster", "--device-policy", "auto"]
        guard = ["--guard-probe-budget", "--probe-budget-seconds"]
        for invalid in ([*auto, "--guard-probe-budget"], ["--mode", "cluster", *guard, "3"],
                        ["--mode", "native", "--device-policy", "auto", *guard, "3"],
                        [*auto, "--calibrate", *guard, "0"], [*auto, "--calibrate", "--probe-budget-seconds", "0"],
                        [*auto, *guard, "nan"], [*auto, *guard, "-1"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid)
        self.cluster.AutoDevices.assert_not_called()
        self.cluster.launch.assert_not_called()

    def test_guard_does_not_change_workload_and_allows_bounded_calibration(self):
        auto = ["--mode", "cluster", "--device-policy", "auto", "--probe-budget-seconds"]
        self.invoke(*auto, "2.5")
        base = self.cluster.AutoDevices.call_args.kwargs
        self.assertNotIn("guard_probe_budget", base)
        self.invoke(*auto, "2.5", "--guard-probe-budget", "--calibrate")
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs,
                         dict(base, guard_probe_budget=True, max_probe_fraction=None))
        self.invoke(*auto, "0", "--guard-probe-budget")
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs,
                         dict(base, guard_probe_budget=True, probe_budget_seconds=0.))

    def test_forecast_tolerance_requires_auto_selection_and_a_sufficient_guarded_budget(self):
        flag = "--probe-forecast-tolerance-seconds"
        auto = ["--mode", "cluster", "--device-policy", "auto"]
        guarded = [*auto, "--guard-probe-budget", "--probe-budget-seconds", "2"]
        for invalid in (["--mode", "cluster", flag, "0"], ["--mode", "native", "--device-policy", "auto", flag, "0"],
                        [*auto, "--probe-budget-seconds", "2", flag, "1"],
                        [*auto, "--guard-probe-budget", "--probe-budget-seconds", "0", flag, ".01"],
                        *([*guarded, flag, value] for value in ("2.1", "-1", "inf", "nan"))):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid)
        self.cluster.AutoDevices.assert_not_called()
        self.cluster.launch.assert_not_called()

    def test_forecast_tolerance_preserves_budget_and_cache_identity(self):
        base = ["--mode", "cluster", "--device-policy", "auto", "--selection-cache", "cache",
                "--guard-probe-budget", "--probe-budget-seconds", "2.5"]
        self.invoke(*base)
        policy = self.cluster.AutoDevices.call_args.kwargs
        self.assertNotIn("probe_forecast_tolerance_seconds", policy)
        self.invoke(*base, "--probe-forecast-tolerance-seconds", "0")
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, policy)
        self.invoke(*base, "--probe-forecast-tolerance-seconds", "2.5")
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, dict(policy, probe_forecast_tolerance_seconds=2.5))

    def test_require_agreement_needs_auto_and_history_and_rejects_calibrate(self):
        auto = ["--mode", "cluster", "--device-policy", "auto"]
        for invalid in (["--mode", "cluster", "--history-dir", "history"],
                        ["--mode", "native", "--device-policy", "auto", "--history-dir", "history"],
                        auto, [*auto, "--history-dir", ""], [*auto, "--history-dir", " "],
                        [*auto, "--history-dir", "history", "--calibrate"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid, "--require-calibration-agreement")
        self.cluster.AutoDevices.assert_not_called()
        self.cluster.launch.assert_not_called()

    def test_history_report_is_private_if_launch_fails_after_worker(self):
        def fail(*_, args, **kwargs):
            args[0].output.write_text("{}")
            raise RuntimeError("late failure")

        self.cluster.launch.side_effect = fail
        self.cli._publish_result = Mock()
        with self.assertRaisesRegex(RuntimeError, "late failure"):
            self.invoke("--mode", "cluster", "--device-policy", "auto", "--history-dir", "history")
        self.cli._publish_result.assert_not_called()
        self.assertFalse(self.cluster.launch.call_args.kwargs["args"][0].output.exists())

    def test_older_launcher_without_history_receipt_keeps_real_result(self):
        def finish(*_, args, **kwargs):
            args[0].output.write_text('{"steps":7}')
            return SimpleNamespace(selection={"source": "cache"})

        self.cluster.launch.side_effect = finish
        self.cli._publish_result = Mock()
        self.invoke("--mode", "cluster", "--device-policy", "auto", "--history-dir", "history")
        self.assertEqual(self.cli._publish_result.call_args.args[1],
                         dict(steps=7, device_selection={"source": "cache"}))

    def test_require_agreement_alone_with_reuse_and_legacy_arguments(self):
        def finish(*_, args, **kwargs):
            args[0].output.write_text('{"device_selection":{},"steps":10}')
            return SimpleNamespace(selection=dict(cpu_load={"after_training": {"status": "busy"}},
                                                  history_write={"status": "skipped"}))

        self.cluster.launch.side_effect = finish
        self.cli._publish_result = Mock()
        base = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", "history",
                "--probe-budget-seconds", "0"]
        self.invoke(*base, "--require-calibration-agreement")
        path, result = self.cli._publish_result.call_args.args
        self.assertEqual(path, SCRIPT.with_suffix(".unused"))
        self.assertEqual(result, dict(device_selection={"cpu_load": {"after_training": {"status": "busy"}}},
                                      history_write={"status": "skipped"}, steps=10))
        self.assertFalse(self.cluster.launch.call_args.kwargs["args"][0].output.exists())
        profiles = self.cluster.AutoDevices.call_args.kwargs
        self.assertTrue(profiles["require_calibration_agreement"])
        self.assertFalse(profiles["reuse_calibrations"])
        self.assertIsNone(profiles["cache_dir"])
        self.assertEqual(profiles["history_dir"], Path("history"))
        self.assertEqual(profiles["probe_budget_seconds"], 0.)
        self.invoke(*base, "--require-calibration-agreement", "--reuse-calibrations", "--selection-cache", "cache")
        combined = self.cluster.AutoDevices.call_args.kwargs
        self.assertEqual(combined, dict(profiles, cache_dir=Path("cache"), reuse_calibrations=True))
        self.assertIs(self.cluster.launch.call_args.kwargs["device_selection"], self.cluster.AutoDevices.return_value)
        args, = self.cluster.launch.call_args.kwargs["args"]
        legacy = SimpleNamespace(**vars(args))
        del legacy.require_calibration_agreement
        self.cli._selection_policy(legacy)
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, dict(combined, require_calibration_agreement=False))
