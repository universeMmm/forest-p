"""Check launcher-owned device explanations without importing a tensor runtime."""
from contextlib import redirect_stderr
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import test_decoder_load_cli as decoder
    from . import test_transformer_history_cli as transformer
else:
    import test_decoder_load_cli as decoder
    import test_transformer_history_cli as transformer


AUTO = ("--mode", "cluster", "--device-policy", "auto")
FLAG = "--explain-selection"


class TransformerExplanationTests(unittest.TestCase):
    setUp = transformer.TransformerHistoryCliTests.setUp
    invoke = transformer.TransformerHistoryCliTests.invoke
    launch = transformer.TransformerHistoryCliTests.launch

    def test_requires_a_real_cluster_launch(self):
        for args in ((), ("--device", "cpu"), ("--cluster", "--preview-devices")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(*args, FLAG)
            self.assertEqual(error.exception.code, 2)
        self.cli.TrainingJob.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_opt_in_fetches_final_explanation_without_creating_history(self):
        args = ("--cluster", "--probe-budget-seconds", "0")
        plain = json.loads(self.invoke(*args))
        options = self.cli.AutoDevices.call_args.kwargs
        self.assertNotIn("explain_selection", options)
        self.assertNotIn("selection_explanation", plain)
        self.assertEqual(len(self.cli.launch.call_args.kwargs["args"]), 1)
        self.result.report["device_selection"] = dict(source="budget", explanation={"stage": "worker"})
        self.selection = dict(source="budget", explanation={"stage": "launcher"})
        result = json.loads(self.invoke(*args, FLAG))
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs, dict(options, explain_selection=True))
        self.assertIsNone(options["history_dir"])
        self.assertEqual(result, dict(plain, selection="budget", selection_explanation={"stage": "launcher"}))
        job, staged = self.cli.launch.call_args.kwargs["args"]
        job.run.assert_called_once()
        self.assertFalse(staged.exists())

    def test_history_receipt_and_explanation_survive_together(self):
        self.selection = dict(source="profiles", explanation={"count": 2}, history_write={"status": "recorded"})
        result = json.loads(self.invoke("--cluster", "--history-dir", "history", "--reuse-calibrations", FLAG))
        self.assertEqual(result["selection_explanation"], self.selection["explanation"])
        self.assertEqual(result["history_write"], self.selection["history_write"])
        self.assertEqual(result["selection"], "profiles")


class DecoderExplanationTests(unittest.TestCase):
    setUp = decoder.DecoderLoadCliTests.setUp
    invoke = decoder.DecoderLoadCliTests.invoke

    def test_rejects_other_modes_fixture_and_preview(self):
        for args in ((), ("--mode", "cluster"), ("--mode", "native", "--device-policy", "auto"),
                     ("--mode", "hybrid", "--device-policy", "auto"),
                     (*AUTO, "--make-fixture"), (*AUTO, "--preview-devices")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(*args, FLAG)
            self.assertEqual(error.exception.code, 2)
        self.cluster.AutoDevices.assert_not_called()
        self.cluster.launch.assert_not_called()

    def test_uses_launcher_measurements_and_preserves_workload(self):
        self.invoke(*AUTO)
        plain = self.cluster.AutoDevices.call_args.kwargs
        self.assertNotIn("explain_selection", plain)
        self.assertIsNone(plain["history_dir"])
        for history in (False, True):
            selection = dict(source="measured", explanation={"stage": "launcher"})
            expected = dict(steps=7, device_selection=selection.copy())
            flags = ("--history-dir", "history") if history else ()
            if history:
                selection["history_write"] = expected["history_write"] = {"status": "recorded"}

            def finish(*_, args, **kwargs):
                worker, = args
                self.assertTrue(worker._defer_publication)
                worker.output.write_text('{"steps":7,"device_selection":{"explanation":{"stage":"worker"}}}')
                return SimpleNamespace(selection=selection)

            self.cluster.launch.side_effect = finish
            with self.subTest(history=history), patch.object(self.cli, "_publish_result") as publish:
                self.invoke(*AUTO, FLAG, *flags)
                publish.assert_called_once_with(decoder.SCRIPT.with_suffix(".unused"), expected)
                options = self.cluster.AutoDevices.call_args.kwargs
                self.assertTrue(options["explain_selection"])
                self.assertEqual(options["workload"], plain["workload"])
                self.assertFalse(self.cluster.launch.call_args.kwargs["args"][0].output.exists())

    def test_only_fixed_step_loops_supply_a_training_duration(self):
        ctx = SimpleNamespace(membership=SimpleNamespace(selection={"source": "measured"}),
                              report_training_time=Mock())
        for explain, target in ((False, False), (True, True), (True, False)):
            with self.subTest(explain=explain, target=target):
                ctx.report_training_time.reset_mock()
                result = dict(training_seconds=2.75, steps=7)
                if target:
                    result["quality_target"] = {"validation_seconds": 1.}
                self.cli._record_selection(result, ctx, explain=explain)
                self.assertEqual(result["device_selection"], ctx.membership.selection)
                if explain and not target:
                    ctx.report_training_time.assert_called_once_with(2.75, steps=7)
                else:
                    ctx.report_training_time.assert_not_called()

    def test_helper_node_does_not_stage_or_publish(self):
        with patch.object(self.cli.tempfile, "TemporaryDirectory") as temporary, \
                patch.object(self.cli, "_publish_result") as publish:
            self.invoke(*AUTO, FLAG, "--node-rank", "1", "--num-nodes", "2",
                        "--master-port", "12488", "--store-prefix", "helper")
            self.assertTrue(self.cluster.AutoDevices.call_args.kwargs["explain_selection"])
            self.cluster.launch.assert_called_once()
            temporary.assert_not_called()
            publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
