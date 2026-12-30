"""Test the paired preview protocol with synthetic clocks and no training runtime."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks import validate_preview_overhead as overhead


def _report(seconds=.01):
    return dict(preview=True, cache_written=False, source="pending", preview_seconds=seconds,
                candidates=[], selected_ranks=None, history_key="a" * 64,
                plan=dict(completed_candidates=0, probe_payback="eligible"),
                estimate=dict(would_probe=True, steps=384, effective_runs=4, profile_count=0))


class PreviewOverheadTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def test_command_matches_api_policy_and_never_builds_a_model(self):
        example = ModuleType("examples.train_transformer")
        example.BATCH_SIZE = 7
        example.batch = example.build_model = example.build_optimizer = example.loss = example.validate = Mock()
        training = ModuleType("forest_p.training")
        training.Checkpoints = Mock()
        training.TrainingJob = Mock(return_value=SimpleNamespace(probe=Mock(), run=Mock()))
        cluster = ModuleType("forest_p.cluster")
        cluster.AutoDevices = Mock()
        cluster.preview_devices = Mock(return_value=_report())
        with patch.dict(sys.modules, {example.__name__: example, training.__name__: training,
                                      cluster.__name__: cluster}):
            api, command = overhead._prepare(self.work)
            cluster.preview_devices.assert_not_called()
            self.assertEqual(api(), _report())
        self.assertIn("--preview-devices", command)
        self.assertIn("--cluster", command)
        self.assertEqual("-B" in command, bool(sys.flags.dont_write_bytecode))
        options = cluster.AutoDevices.call_args.kwargs
        for key in ("steps", "expected_runs", "cache_dir", "history_dir", "probe_payback"):
            self.assertEqual(command[command.index("--" + key.replace("_", "-")) + 1], str(options[key]))
        self.assertEqual(command[command.index("--checkpoint-dir") + 1], training.Checkpoints.call_args.args[0])
        cluster.preview_devices.assert_called_once_with(cluster.AutoDevices.return_value)
        example.build_model.assert_not_called()
        training.TrainingJob.return_value.probe.assert_not_called()
        training.TrainingJob.return_value.run.assert_not_called()

    def test_first_and_warm_api_times_are_separate_from_new_processes(self):
        # Preparation 9, API 3, CLI 10, CLI 11, API 1, API 2, CLI 18.
        ticks = [0, 9, 10, 13, 14, 24, 25, 36, 37, 38, 39, 41, 42, 60]
        api = Mock(return_value=_report())
        with patch.object(overhead, "_prepare", return_value=(api, ["cli"])), \
                patch.object(overhead, "perf_counter", side_effect=ticks), \
                patch.object(overhead.subprocess, "check_output", return_value=json.dumps(_report(.02))) as cli:
            result = overhead.measure(self.work, 3)
        self.assertTrue(result["passed"])
        self.assertEqual((api.call_count, cli.call_count, result["unchanged_preview_inventories"]), (3, 3, 6))
        self.assertEqual((result["api_setup_s"], result["api_first_s"], result["api_warm_median_s"]), (9, 3, 1.5))
        self.assertEqual((result["cli_first_s"], result["cli_median_s"], result["cli_later_median_s"]), (10, 11, 14.5))
        self.assertEqual([r["decision_s"] for r in result["samples"]], [.01, .02, .02, .01, .01, .02])
        self.assertNotIn("preview_seconds", result["report"])

    def test_unexpected_side_effect_rejected_even_with_valid_report(self):
        for name in ("history", "cache", "checkpoints"):
            work = self.work / name
            work.mkdir()

            def write():
                (work / name / "changed").write_bytes(b"x")
                return _report()

            with self.subTest(name=name), patch.object(overhead, "_prepare", return_value=(write, ["cli"])), \
                    patch.object(overhead.subprocess, "check_output") as cli, \
                    self.assertRaisesRegex(ValueError, "changed the preview workspace"):
                overhead.measure(work, 2)
            cli.assert_not_called()

    def test_reject_changed_plan_or_runtime_identity_across_processes(self):
        for key in ("history_key", "action"):
            work = self.work / key
            work.mkdir()
            actual = _report()
            actual[key] = "changed"
            with self.subTest(key=key), patch.object(overhead, "perf_counter", side_effect=range(10)), \
                    patch.object(overhead, "_prepare", return_value=(_report, ["cli"])), \
                    patch.object(overhead.subprocess, "check_output", return_value=json.dumps(actual)), \
                    self.assertRaisesRegex(ValueError, "changed the plan"):
                overhead.measure(work, 2)

    def test_training_or_impossible_clocks_cannot_count_as_previews(self):
        original = _report()
        for patch_report in (dict(preview=False), dict(cache_written=True), dict(optimizer_steps=1),
                             dict(source="measured"), dict(selected_ranks=[0]), dict(preview_seconds=True),
                             dict(preview_seconds=5), dict(preview_seconds=float("nan")),
                             dict(plan=dict(original["plan"], completed_candidates=1))):
            with self.subTest(patch_report=patch_report), self.assertRaises(ValueError):
                overhead._validate(dict(original, **patch_report), 1)
        cpu = deepcopy(original)
        cpu.update(source="only_device", selected_ranks=[0])
        cpu["estimate"]["would_probe"] = False
        self.assertEqual(json.loads(overhead._validate(cpu, 1))["selected_ranks"], [0])

    def test_at_least_one_warm_call_required(self):
        with patch.object(overhead, "_prepare") as prepare:
            for n in (True, 0, 1, 2.5):
                with self.assertRaises(ValueError):
                    overhead.measure(self.work, n)
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
