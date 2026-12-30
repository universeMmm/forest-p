"""Single-host Transformer startup reports and paired end-to-end accounting."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks import compare_single_launch as comparison
if __package__:
    from . import test_transformer_history_cli as cli
else:
    import test_transformer_history_cli as cli


class SingleLaunchCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_explicit_cluster_options_and_preview_do_not_enable_training(self):
        for flags in (("--inline-single",), ("--fixed-device", "cpu"),
                      ("--cluster", "--fixed-device", "cuda:-1"),
                      ("--cluster", "--fixed-device", "cpu", "--accelerator-primary"),
                      ("--cluster", "--fixed-device", "mps", "--calibrate"),
                      ("--cluster", "--preview-devices", "--trace-startup"),
                      ("--seed", "-1"), ("--seed", str(2**64))):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*flags)
        self.cli.launch.assert_not_called()
        self.cli.TrainingJob.assert_not_called()

    def test_only_opt_in_changes_worker_execution(self):
        self.invoke("--cluster")
        self.assertNotIn("inline_single", self.cli.AutoDevices.call_args.kwargs)
        self.assertNotIn("fixed_devices", self.cli.AutoDevices.call_args.kwargs)
        self.assertEqual(self.cli.TrainingJob.call_args.kwargs["seed"], 120)
        self.invoke("--cluster", "--inline-single", "--fixed-device", "cpu", "--seed", "55751")
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(policy["inline_single"])
        self.assertEqual(policy["fixed_devices"], ("cpu",))
        self.assertEqual(self.cli.TrainingJob.call_args.kwargs["seed"], 55751)

    def test_worker_without_rank_zero_metrics_does_not_publish_a_trace(self):
        ctx = SimpleNamespace(rank=1)
        recipe = SimpleNamespace(run=Mock(return_value=None))
        path = Mock()
        self.cli.worker(ctx, recipe, path, trace_pid=100)
        recipe.run.assert_called_once_with(ctx)
        path.write_text.assert_not_called()

    def test_trace_gets_actual_mode_and_separate_timing_identity(self):
        with patch.object(self.cli.torch, "get_num_threads", return_value=4, create=True):
            local = json.loads(self.invoke("--trace-startup", "--device", "cpu", "--steps", "8"))
            # This stub executes on the same PID regardless of the requested mode.
            launch = json.loads(self.invoke("--cluster", "--trace-startup", "--steps", "8"))
            with patch.object(self.cli, "os") as processes:
                processes.getpid.side_effect = [100, 101]
                child = json.loads(self.invoke("--cluster", "--trace-startup", "--steps", "8"))
        self.assertEqual([m["startup"]["execution"] for m in (local, launch, child)],
                         ["direct", "inline", "spawn"])
        self.assertGreater(child["startup"]["worker_import_s"], 0.)
        self.assertEqual(launch["startup"]["worker_import_s"], 0.)
        self.assertEqual(self.cli.TrainingJob.call_args.kwargs["timing_window_steps"], 8)
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(policy["workload"].endswith("-timing-8"))
        self.assertTrue(policy["explain_selection"])


def record(arm, seed):
    mode, _, kind = arm.partition("_")
    steps = comparison.SHORT if kind == "collect" else comparison.STEPS
    devices = ["mps"] if arm == "mps" or kind == "zero" else ["cpu"]
    source = dict(collect="measured", cpu="manual", zero="budget", reuse="profiles").get(kind)
    trace = dict(seed=seed, threads=4, execution=mode if kind else "direct",
                 worker_import_s=1. if mode == "spawn" else 0.,
                 script_start=1., imports_end=2., launch_start=3., worker_start=6.,
                 worker_end=10., launcher_end=11.)
    window = dict(first_step=1, last_step=steps, optimizer_steps=steps,
                  training_seconds=3., samples_by_rank=[7 * steps])
    m = dict(devices=devices, startup=trace, steps=steps, validation=1., loss=.5,
             selection=source, timing_windows=[window])
    saved = None
    if kind:
        trace["history_key"] = ("a" if mode == "spawn" else "b") * 64
        ranks = [int(devices == ["cpu"])]
        m["history_write"] = dict(status="recorded", full_calibration=kind == "collect")
        saved = dict(source=source, steps=steps, elapsed_s=6., ranks=ranks, calibration_sha256=f"{seed:064x}")
        m["selection_explanation"] = dict(
            source=source, selection_seconds=1., selected_ranks=ranks,
            actual=dict(steps=steps, elapsed_seconds=6., training_seconds=3.),
            execution=dict(mode=mode, dispatch_seconds=1., callback_seconds=4., return_seconds=1.),
            candidates=[dict(ranks=r) for r in [[0], [1], [0, 1]]])
    return dict(arm=arm, seed=seed, metrics=m, wall_s=12., stored=saved, phases_s=comparison._phases(12., m))


class SingleLaunchReportTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(protocol=comparison.PROTOCOL, trainer_version="unit-test", steps=comparison.STEPS,
                         short_steps=comparison.SHORT, preparation=dict(wall_s=1., receipt=dict(files=123)),
                         calibration={m: [record(m + "_collect", s) for s in comparison.PRIOR]
                                      for m in comparison.MODES}, rounds=[])
        for i, seed in enumerate(comparison.HOLDOUT):
            order = list(comparison.ARMS if not i else comparison.ARMS[::-1])
            self.data["rounds"].append(dict(seed=seed, order=order, validation_gap=0.,
                                            runs={arm: record(arm, seed) for arm in order}))

    def test_separate_calibrations_and_nonoverlapping_timings(self):
        summary = comparison._summary(self.data)
        self.assertEqual(summary["inline_cpu"]["collection_s"], 0.)
        self.assertEqual(summary["spawn_reuse"]["collection_s"], 24.)
        self.assertEqual(summary["inline_reuse"]["collection_s"], 24.)
        phases = summary["spawn_reuse"]["median_phases_s"]
        self.assertEqual(sum(phases.values()), 12.)
        self.assertEqual(phases["selection"], 1.)
        self.assertEqual(phases["dispatch"], 1.)
        self.assertEqual(phases["worker_imports"], 1.)
        self.assertEqual(phases["training"], 3.)

    def test_reject_wrong_mode_bad_clocks_mixed_priors_and_unequal_work(self):
        for change in (
                lambda r: r["metrics"]["startup"].update(execution="inline"),
                lambda r: r["metrics"]["startup"].update(history_key="b" * 64),
                lambda r: r["metrics"]["startup"].update(worker_end=4.),
                lambda r: r["metrics"]["startup"].update(threads=2),
                lambda r: r["metrics"]["timing_windows"][0].update(samples_by_rank=[1]),
                lambda r: r["metrics"]["selection_explanation"]["execution"].update(return_seconds=2.),
                lambda r: r["metrics"].update(validation=2.),
                lambda r: r["phases_s"].update(training=2.),
                lambda r: r.update(seed=comparison.PRIOR[0]),
                lambda r: r["stored"].update(elapsed_s=5.)):
            data = deepcopy(self.data)
            change(data["rounds"][1]["runs"]["spawn_reuse"])
            with self.assertRaises(ValueError):
                comparison._summary(data)


if __name__ == "__main__":
    unittest.main()
