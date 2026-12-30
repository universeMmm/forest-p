"""Exercise cluster preview and probe options without a device runtime."""

from contextlib import redirect_stderr
from io import StringIO
import json
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import test_transformer_history_cli as transformer
else:
    import test_transformer_history_cli as transformer


class TransformerPreviewCliTests(unittest.TestCase):
    setUp = transformer.TransformerHistoryCliTests.setUp
    invoke = transformer.TransformerHistoryCliTests.invoke
    launch = transformer.TransformerHistoryCliTests.launch

    def test_invalid_options_fail_before_job_creation(self):
        for flags in (("--preview-devices",), ("--expected-runs", "1"),
                      ("--cluster", "--probe-payback", "eligible"),
                      ("--cluster", "--probe-payback", "observed"),
                      ("--cluster", "--history-dir", " ", "--probe-payback", "eligible"),
                      *(("--cluster", "--expected-runs", n) for n in ("0", "-1", "1.5", "2147483648"))):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(*flags)
            self.assertEqual(error.exception.code, 2)
        self.cli.TrainingJob.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_observed_pricing_does_not_silently_enable_timing(self):
        self.selection = dict(source="budget", plan=dict(probe_payback="observed", effective_runs=1))
        flags = ("--cluster", "--steps", "512", "--probe-payback", "observed", "--history-dir", "history")
        self.assertEqual(json.loads(self.invoke(*flags))["probe_payback"], "observed")
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual(policy["probe_payback"], "observed")
        self.assertNotIn("explain_selection", policy)
        self.invoke(*flags, "--explain-selection")
        self.assertTrue(self.cli.AutoDevices.call_args.kwargs["explain_selection"])

    def test_preview_prints_complete_report_without_launch_or_temporary_directory(self):
        cluster = ModuleType("forest_p.cluster")
        for action, source, selected, flags in (
                ("probe", "pending", None, ("--history-dir", "history", "--probe-payback", "eligible")),
                ("reuse", "cache", [1], ("--cache-dir", "cache")),
                ("direct", "budget", [0], ("--probe-budget-seconds", "0"))):
            report = dict(preview=True, action=action, source=source, selected_ranks=selected,
                          roster=["cpu", "cuda:0"], groups=[[0], [1]], estimate=None, plan={})
            cluster.preview_devices = Mock(return_value=report)
            with self.subTest(action=action), patch.dict(sys.modules, {"forest_p.cluster": cluster}), \
                    patch.object(self.cli, "TemporaryDirectory") as temporary:
                output = self.invoke("--cluster", "--preview-devices", *flags)
                self.assertEqual(json.loads(output), report)
                cluster.preview_devices.assert_called_once_with(self.cli.AutoDevices.return_value)
                temporary.assert_not_called()
                self.cli.launch.assert_not_called()

    def test_preview_and_launch_build_identical_policy(self):
        flags = ("--cluster", "--steps", "64", "--cache-dir", "cache", "--history-dir", "history",
                 "--expected-runs", "5", "--probe-payback", "eligible", "--timing-window-steps", "2")
        cluster = ModuleType("forest_p.cluster")
        cluster.preview_devices = Mock(return_value={"preview": True})
        with patch.dict(sys.modules, {"forest_p.cluster": cluster}):
            self.invoke(*flags, "--preview-devices")
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual(policy["expected_runs"], 5)
        self.assertEqual(policy["probe_payback"], "eligible")
        self.assertEqual(policy["steps"], 64)
        self.assertTrue(policy["workload"].endswith("-timing-2"))
        self.selection = dict(source="budget", plan=dict(probe_payback="eligible", effective_runs=5))
        metrics = json.loads(self.invoke(*flags))
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs, policy)
        self.cli.launch.assert_called_once()
        self.assertEqual(metrics["probe_payback"], "eligible")
        self.assertEqual(metrics["effective_runs"], 5)


if __name__ == "__main__":
    unittest.main()
