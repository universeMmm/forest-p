"""Exercise the TinyDecoder trial CLI, sampled updates and private timing sidecars."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from benchmarks.report import write_json_atomic

if __package__:
    from . import test_decoder_load_cli as cli_tests
else:
    import test_decoder_load_cli as cli_tests


AUTO = ("--mode", "cluster", "--device-policy", "auto")


class DecoderWindowTests(unittest.TestCase):
    # Use the same lightweight launcher stubs as the other TinyDecoder CLI tests.
    invoke = cli_tests.DecoderLoadCliTests.invoke

    def setUp(self):
        cli_tests.DecoderLoadCliTests.setUp(self)
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)

    def auto(self, *args):
        self.invoke(*AUTO, *args)
        return self.cluster.AutoDevices.call_args.kwargs, self.cluster.launch.call_args.kwargs["args"][0]

    def test_only_accept_valid_automatic_sampling_settings(self):
        trace = ("--trace-probe-steps", str(self.path / "trace"))
        for flags in (("--probe-repeats", "5"), ("--probe-window-steps", "1"), trace, ("--accelerator-primary",)):
            for base in (("--mode", "cluster"), ("--device-policy", "auto")):
                with self.subTest(flags=flags, base=base), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    self.invoke(*base, *flags)
        for flags in (("--probe-repeats", "2"), ("--probe-repeats", "101"), ("--probe-window-steps", "0"),
                      ("--probe-repeats", "10", "--probe-window-steps", "3"),
                      ("--probe-repeats", "10", "--probe-window-steps", "5"),
                      ("--probe-repeats", "6", "--probe-window-steps", "2", "--length-cycle", "16,128"),
                      ("--accelerator-primary", "--fixed-ranks", "0"),
                      (*trace, "--num-nodes", "2", "--master-port", "12480", "--store-prefix", "trial"),
                      (*trace, "--output", str(self.path / "trace/0.json")),
                      (*trace, "--output", str(self.path)),
                      (*trace, "--selection-cache", str(self.path / "trace")),
                      (*trace, "--history-dir", str(self.path / "trace")),
                      (*trace, "--history-dir", str(self.path))):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.auto(*flags)
        self.cluster.launch.assert_not_called()
        self.assertFalse(list(self.path.iterdir()))

    def test_defaults_legacy_options_and_custom_warm_steps(self):
        default, args = self.auto()
        self.assertNotIn("accelerator_primary", default)
        self.assertNotIn("probe_window_steps", default)
        self.assertEqual(default["repeats"], 5)
        explicit, _ = self.auto("--probe-repeats", "5", "--probe-window-steps", "1")
        self.assertEqual(default, explicit)
        del args.accelerator_primary, args.probe_repeats, args.probe_window_steps, args.trace_probe_steps
        self.cli._selection_policy(args)
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, default)
        policy, args = self.auto("--probe-repeats", "15", "--probe-window-steps", "3", "--accelerator-primary",
                                 "--steps", "24", "--target-loss", "2.0", "--validate-every", "4")
        self.assertEqual(policy["repeats"], 15)
        self.assertEqual(policy["probe_window_steps"], 3)
        self.assertTrue(policy["accelerator_primary"])
        self.assertEqual(self.cli._probe_schedule(args), ((), list(range(16))))
        schedule = Mock(return_value=dict(indices=[0, 1, 2, 4]))
        with patch.dict(sys.modules, {"forest_p._probe_schedule": SimpleNamespace(make_schedule=schedule)}):
            self.auto("--probe-repeats", "3", "--length-cycle", "16,32")
            schedule.assert_called_once_with((16, 32), 8, 3)

    def test_trace_directory_is_private_exclusive_and_location_independent(self):
        plain, _ = self.auto()
        folder = self.path / "probe"
        first, _ = self.auto("--trace-probe-steps", str(folder))
        second, _ = self.auto("--trace-probe-steps", str(self.path / "other"), "--probe-budget-seconds", "0")
        self.assertNotEqual(plain["workload"], first["workload"])
        self.assertEqual(first["workload"], second["workload"])
        self.assertTrue(folder.is_dir())
        if os.name == "posix":
            self.assertEqual(folder.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            self.auto("--trace-probe-steps", str(folder))

    def trial(self, name, rank=0):
        _, args = self.auto("--steps", "5", "--probe-repeats", "6", "--probe-window-steps", "2",
                            "--microbatches", "8", "--trace-probe-steps", str(self.path / name))
        ctx = SimpleNamespace(rank=rank, world_size=2, _cpu_thread_budget=1, device=Mock(), trainer=Mock(), store=Mock(),
                              devices=[SimpleNamespace(device=d) for d in ("mps", "cpu")],
                              membership=SimpleNamespace(selection=dict(selected_ranks=[0, 1])))
        ctx.trainer.return_value.step.side_effect = [dict(allocations=[48, 16], route_challengers=i == 6)
                                                     for i in range(7)]
        self.cli.time = SimpleNamespace(perf_counter=Mock(side_effect=range(100)))
        self.cli.torch.set_float32_matmul_precision = Mock()
        self.cli.torch.optim = Mock()
        self.cli.tiny.TinyDecoder = Mock()
        self.cli.tiny.LR = .0003
        self.cli._probe_fixture = Mock(return_value=dict(train=MagicMock(), weights={}))
        self.cli.share_tokens = MagicMock()
        self.cli.share_tokens.return_value.long.return_value.numel.return_value = 1
        self.cli.common.publish = lambda path, report: write_json_atomic(path, report, overwrite=False)
        return self.cli.decoder_probe(ctx, args), args

    def test_complete_trace_contains_each_update_and_wrapped_indices_after_exit(self):
        trial, args = self.trial("probe")
        folder = args.trace_probe_steps
        with trial as update:
            self.cli._probe_fixture.assert_called_once_with(args, [0, 1, 2, 3, 4])
            for i in range(7):
                self.assertEqual(update(i)["allocations"], [48, 16])
                self.assertFalse(list(folder.iterdir()))
        expected = [dict(index=i % 5, allocations=[48, 16], rank0_trainer_step_seconds=1.,
                         route_challengers=i == 6) for i in range(7)]
        self.assertEqual(json.loads((folder / "0-1.json").read_bytes()), dict(
            ranks=[0, 1], devices=["mps", "cpu"], repeats=6, probe_window_steps=2, steps=expected))
        self.assertFalse(args.output.exists())

    def test_peer_or_incomplete_trial_cannot_publish_an_apparently_complete_trace(self):
        trial, args = self.trial("peer", rank=1)
        with trial as update:
            for i in range(7):
                update(i)
        self.assertFalse(list(args.trace_probe_steps.iterdir()))
        failed, args = self.trial("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"), failed as update:
            update(0)
            raise RuntimeError("failed")
        self.assertFalse(list(args.trace_probe_steps.iterdir()))
        partial, args = self.trial("partial")
        with self.assertRaisesRegex(RuntimeError, "scheduled"), partial as update:
            update(0)
        self.assertFalse(list(args.trace_probe_steps.iterdir()))
