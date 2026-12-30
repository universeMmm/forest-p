"""Check probe admission flags, workload isolation and time-to-target traces."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import test_decoder_load_cli as decoder
    from . import test_quality_target as quality
    from . import test_transformer_history_cli as transformer
else:
    import test_decoder_load_cli as decoder
    import test_quality_target as quality
    import test_transformer_history_cli as transformer


AUTO = ("--mode", "cluster", "--device-policy", "auto")
MEDIAN = ("--probe-payback", "median")
TARGET = ("--target-loss", "100", "--validate-every", "2")
TRACE = ("--trace-phases", "--trace-startup")


class DecoderPaybackCliTests(unittest.TestCase):
    setUp = decoder.DecoderLoadCliTests.setUp
    invoke = decoder.DecoderLoadCliTests.invoke

    def test_payback_needs_automatic_selection_and_median_needs_local_history_on_root(self):
        for args in (MEDIAN, ("--mode", "cluster", "--probe-payback", "optimistic"),
                     (*AUTO, *MEDIAN), (*AUTO, *MEDIAN, "--history-dir", " "),
                     (*AUTO, "--probe-payback", "observed"),
                     (*AUTO, "--probe-payback", "unsupported"),
                     (*AUTO, "--fixed-ranks", "0", "--probe-payback", "optimistic")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*args)
        self.cluster.launch.assert_not_called()
        self.invoke(*AUTO, *MEDIAN, "--node-rank", "1", "--num-nodes", "2",
                    "--master-port", "12480", "--store-prefix", "helper")
        policy = self.cluster.AutoDevices.call_args.kwargs
        self.assertIsNone(policy["history_dir"])
        self.assertEqual(policy["probe_payback"], "median")

    def test_payback_reuses_calibration_identity_across_budgets_but_respects_quality_seed(self):
        self.invoke(*AUTO)
        plain = self.cluster.AutoDevices.call_args.kwargs
        self.assertNotIn("probe_payback", plain)
        self.invoke(*AUTO, "--probe-payback", "optimistic")
        self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, plain)

        def policy(*flags):
            def finish(*_, args, **kwargs):
                args[0].output.write_text("{}")
                return SimpleNamespace(selection={})
            self.cluster.launch.side_effect = finish
            with patch.object(self.cli, "_publish_result"):
                self.invoke(*AUTO, "--history-dir", "history", *flags)
            return self.cluster.AutoDevices.call_args.kwargs

        first = policy("--steps", "64", "--seed", "1", "--calibrate")
        later = policy("--steps", "512", "--seed", "2", *MEDIAN, "--probe-cost-seconds", "2",
                       "--saving-per-run-seconds", "1")
        self.assertEqual(first["workload"], plain["workload"])
        self.assertEqual(first["workload"], later["workload"])
        self.assertIsNone(first["max_probe_fraction"])
        self.assertEqual(later["probe_payback"], "median")
        observed = policy("--steps", "512", "--seed", "2", "--probe-payback", "observed")
        self.assertEqual(observed["probe_payback"], "observed")
        self.assertEqual(observed["workload"], first["workload"])
        self.assertEqual((later["probe_cost_seconds"], later["saving_per_run_seconds"]), (2., 1.))
        study = policy("--steps", "64", "--seed", "3", *TARGET)
        changed = policy("--steps", "512", "--seed", "3", *TARGET, *MEDIAN)
        self.assertEqual(study["workload"], changed["workload"])
        other = policy("--steps", "512", "--seed", "4", *TARGET, *MEDIAN)
        self.assertNotEqual(changed["workload"], other["workload"])

    def test_peer_wall_time_only_measured_for_traced_training(self):
        trainer = Mock()
        counter = Mock(side_effect=[1., 1.2, 3., 3.7])
        self.cli.time = SimpleNamespace(perf_counter=counter)
        trainer.step.return_value = None
        self.cli.measured_trainer_step(trainer, 1, 16, None, 4)
        counter.assert_not_called()
        peer, root = [], []
        self.assertIsNone(self.cli.measured_trainer_step(trainer, 1, 16, None, 4, durations=peer))
        trainer.step.return_value = dict(loss=3.)
        event = self.cli.measured_trainer_step(trainer, 0, 16, None, 4, durations=root)
        self.assertAlmostEqual(peer[0], .2)
        self.assertAlmostEqual(root[0], .7)
        self.assertEqual(root, [event["rank0_trainer_step_seconds"]])


class TransformerPaybackCliTests(unittest.TestCase):
    setUp = transformer.TransformerHistoryCliTests.setUp
    invoke = transformer.TransformerHistoryCliTests.invoke
    launch = transformer.TransformerHistoryCliTests.launch

    def test_median_requires_history_and_cluster(self):
        for args in (MEDIAN, ("--probe-payback", "optimistic"), ("--cluster", *MEDIAN),
                     ("--cluster", "--history-dir", " ", *MEDIAN),
                     ("--cluster", "--probe-payback", "minimum")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*args)
        self.cli.launch.assert_not_called()

    def test_median_report_exposes_used_cost_and_original_decision(self):
        flags = ("--cluster", "--history-dir", "history")
        old = self.invoke(*flags)
        baseline = self.cli.AutoDevices.call_args.kwargs
        self.assertNotIn("probe_payback", baseline)
        self.assertEqual(self.invoke(*flags, "--probe-payback", "optimistic"), old)
        plan = dict(probe_payback="median", cost_source="history", cost_prior=dict(runs=1),
                    probe_cost_seconds=3., saving_per_run_seconds=0., effective_runs=1,
                    skip_reason="estimated_cost_exceeds_savings")
        self.selection = dict(source="budget", reason=plan["skip_reason"], plan=plan)
        observed = json.loads(self.invoke(*flags, *MEDIAN))
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs, dict(baseline, probe_payback="median"))
        self.assertEqual(observed["selection"], "budget")
        self.assertEqual(observed["selection_reason"], plan["skip_reason"])
        for key, value in plan.items():
            self.assertEqual(observed[key], value)


class TargetTraceTests(unittest.TestCase):
    native = quality.QualityTargetTests.native

    def setUp(self):
        quality.setUpModule()
        quality.QualityTargetTests.setUp(self)

    def check_clock(self, report):
        clock, target = report["phase_clock"], report["quality_target"]
        self.assertEqual(clock["training_end"] - clock["training_start"],
                         target["training_with_validation_seconds"])
        self.assertAlmostEqual(report["training_seconds"] + target["validation_seconds"],
                               target["training_with_validation_seconds"])
        self.assertGreater(target["validation_seconds"], 0.)
        self.assertLessEqual(clock["training_end"], clock["validation_start"])
        self.assertLessEqual(clock["validation_start"], clock["validation_end"])
        self.assertLessEqual(clock["validation_end"], clock["publication_start"])

    def test_native_startup_trace_accepts_early_stop_and_final_target_check(self):
        for loss, steps in (("100", 2), ("0", 3)):
            with self.subTest(loss=loss):
                name = f"native-{loss}"
                result = self.native(name, *TRACE, "--target-loss", loss, "--validate-every", "2")
                self.assertEqual(result["steps"], steps)
                self.assertNotIn("trainer_step_seconds", result["workers"][0])
                self.check_clock(result)
                sidecar = json.loads((self.path / f"{name}.json.startup.json").read_bytes())
                self.assertLessEqual(sidecar["launch_start"], result["phase_clock"]["worker_start"])
                self.assertLessEqual(result["phase_clock"]["publication_start"], sidecar["launcher_end"])

    def test_cluster_timing_only_includes_completed_updates(self):
        from benchmarks._test_support import local_test_store, torch
        from forest_p import cluster
        output = self.path / "worker.json"
        flags = [*self.flags, *AUTO, *TRACE, *TARGET, "--output", str(output)]
        with (patch.object(sys, "argv", flags), patch.object(cluster, "launch") as captured,
              patch.object(self.cli.common, "publish")):
            self.cli.main()
        args, = captured.call_args.kwargs["args"]
        member = cluster.ClusterRank(0, 0, 0, "local", "cpu")
        membership = cluster.ClusterMembership(1, 0, (member,), selection=dict(history_key="c" * 64))
        ctx = cluster.ClusterContext(member, membership, torch.device("cpu"), local_test_store())
        with redirect_stdout(StringIO()):
            self.cli.cluster_worker(ctx, args)
        report = json.loads(output.read_bytes())
        self.check_clock(report)
        self.assertEqual(ctx._selection_steps, [2])
        self.assertEqual(report["steps"], 2)
        self.assertEqual(report["workers"][0]["trainer_step_seconds"],
                         [e["rank0_trainer_step_seconds"] for e in report["history"]])
