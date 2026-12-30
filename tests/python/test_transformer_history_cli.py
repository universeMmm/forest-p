"""Check the Transformer example's CLI without importing a training runtime."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import multiprocessing
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "train_transformer.py"


def _load_cli():
    cluster = ModuleType("forest_p.cluster")
    cluster.AutoDevices = Mock()
    cluster.launch = Mock()
    training = ModuleType("forest_p.training")
    training.Checkpoints = Mock()
    training.TrainingJob = Mock()
    modules = {"torch": ModuleType("torch"), "forest_p.cluster": cluster, "forest_p.training": training}
    spec = spec_from_file_location("transformer_cli", SCRIPT)
    cli = module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(cli)
    return cli


def _spawned_worker(result, path):
    cli = _load_cli()
    with redirect_stdout(StringIO()) as stdout:
        cli.worker(SimpleNamespace(rank=0), SimpleNamespace(run=lambda ctx: result), path)
    if stdout.getvalue():
        raise AssertionError("Worker published results before launch completed")


class TransformerHistoryCliTests(unittest.TestCase):
    def setUp(self):
        self.cli = _load_cli()
        self.result = SimpleNamespace(report=dict(devices=["cpu"], optimizer_steps=3, history=[dict(loss=1.2)]),
                                      validation=1.3)
        self.cli.TrainingJob.side_effect = lambda *args, **kwargs: SimpleNamespace(
            probe=object(), run=Mock(return_value=self.result), **kwargs)
        self.cli.launch.side_effect = self.launch
        self.selection = {}

    def launch(self, worker, *, args, **kwargs):
        worker(SimpleNamespace(rank=0), *args)
        return SimpleNamespace(selection=self.selection)

    def invoke(self, *args):
        self.stdout = StringIO()
        with patch.object(sys, "argv", [str(SCRIPT), *args]), redirect_stdout(self.stdout):
            self.cli.main()
        return self.stdout.getvalue()

    def test_selection_options_require_cluster_and_a_consistent_budget(self):
        for invalid in (["--cache-dir", "cache"], ["--history-dir", "history"], ["--calibrate"], ["--check-cpu-load"],
                        ["--reuse-calibrations"], ["--probe-budget-seconds", "0"], ["--guard-probe-budget"],
                        ["--cluster", "--guard-probe-budget"],
                        ["--cluster", "--guard-probe-budget", "--calibrate", "--probe-budget-seconds", "0"],
                        ["--require-calibration-agreement", "--history-dir", "history"],
                        ["--cluster", "--require-calibration-agreement"],
                        ["--cluster", "--require-calibration-agreement", "--history-dir", ""],
                        ["--cluster", "--require-calibration-agreement", "--history-dir", " "],
                        ["--cluster", "--require-calibration-agreement", "--history-dir", "history", "--calibrate"],
                        ["--cluster", "--history-dir", " "], ["--cluster", "--reuse-calibrations"],
                        ["--cluster", "--calibrate", "--probe-budget-seconds", "0"],
                        ["--cluster", "--calibrate", "--history-dir", "history", "--reuse-calibrations"],
                        ["--cluster", "--resume"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid)
        for invalid in ("-1", "nan", "inf", "1e20"):
            with self.subTest(budget=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke("--cluster", "--probe-budget-seconds", invalid)
        self.cli.TrainingJob.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_capture_and_reuse_share_the_same_training_recipe_and_probe(self):
        self.invoke("--cluster", "--steps", "8", "--history-dir", "history", "--calibrate")
        capture = self.cli.AutoDevices.call_args
        recipe = self.cli.TrainingJob.call_args
        self.assertIsNone(capture.kwargs["max_probe_fraction"])
        self.assertFalse(capture.kwargs["reuse_calibrations"])
        self.assertEqual(capture.kwargs["history_dir"], "history")
        self.assertEqual(capture.kwargs["steps"], 8)
        self.invoke("--cluster", "--steps", "64", "--history-dir", "history",
                    "--reuse-calibrations", "--probe-budget-seconds", "0")
        reuse = self.cli.AutoDevices.call_args
        self.assertTrue(reuse.kwargs["reuse_calibrations"])
        self.assertFalse(reuse.kwargs["require_calibration_agreement"])
        self.assertEqual(reuse.kwargs["probe_budget_seconds"], 0.)
        self.assertEqual(reuse.kwargs["steps"], 64)
        self.assertEqual(reuse.kwargs["workload"], capture.kwargs["workload"])
        self.assertEqual(self.cli.TrainingJob.call_args.args, recipe.args)
        self.assertEqual(self.cli.TrainingJob.call_args.kwargs, dict(recipe.kwargs, steps=64))
        for policy, launch in zip(self.cli.AutoDevices.call_args_list, self.cli.launch.call_args_list, strict=True):
            self.assertIs(policy.args[0], launch.kwargs["args"][0].probe)
            self.assertEqual(launch.args, (self.cli.worker,))
            self.assertIs(launch.kwargs["device_selection"], self.cli.AutoDevices.return_value)

    def test_require_agreement_allows_profiles_alone_or_with_cache_and_reuse(self):
        base = ["--cluster", "--history-dir", "history", "--require-calibration-agreement",
                "--probe-budget-seconds", "0"]
        self.invoke(*base)
        profiles = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(profiles["require_calibration_agreement"])
        self.assertFalse(profiles["reuse_calibrations"])
        self.assertIsNone(profiles["cache_dir"])
        self.assertEqual(profiles["history_dir"], "history")
        self.assertEqual(profiles["probe_budget_seconds"], 0.)
        self.invoke(*base, "--reuse-calibrations", "--cache-dir", "cache")
        combined = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual(combined, dict(profiles, cache_dir="cache", reuse_calibrations=True))
        self.assertIs(self.cli.launch.call_args.kwargs["device_selection"], self.cli.AutoDevices.return_value)

    def test_cache_defaults_and_checkpoint_identity_preserved(self):
        self.invoke("--cluster", "--cache-dir", "cache")
        defaults = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual(defaults, dict(cache_dir="cache", steps=3, workload="copy-v1-fp32-sgd-b7-m2-dynamic-True",
                                        max_probe_fraction=.25, history_dir=None, reuse_calibrations=False, check_cpu_load=False,
                                        probe_budget_seconds=None, require_calibration_agreement=False))
        self.invoke("--cluster", "--checkpoint-dir", "snap", "--resume", "--history-dir", "history",
                    "--cache-dir", "cache", "--probe-budget-seconds", "2.5")
        self.cli.Checkpoints.assert_called_once_with("snap", "transformer-copy-v1", interval=2, resume=True)
        self.assertFalse(self.cli.TrainingJob.call_args.kwargs["dynamic"])
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual(policy["workload"], "copy-v1-fp32-sgd-b7-m2-dynamic-False")
        self.assertEqual(policy["probe_budget_seconds"], 2.5)

    def test_probe_groups_report_actual_steps_and_respect_zero_budget(self):
        plan = dict(accelerator_primary=True, candidate_count=2, pruned_candidates=1,
                    completed_candidates=0, probe_window_steps=3, probe_steps=32, budget_seconds=0.,
                    skip_reason="seconds_budget_exceeded")
        self.selection = dict(source="budget", plan=plan)
        out = json.loads(self.invoke("--cluster", "--accelerator-primary", "--probe-repeats", "15",
                                    "--probe-window-steps", "3", "--history-dir", "history",
                                    "--probe-budget-seconds", "0"))
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertEqual((policy["accelerator_primary"], policy["repeats"], policy["probe_window_steps"]),
                         (True, 15, 3))
        self.assertEqual(out["selection"], "budget")
        for field in plan.keys() - {"budget_seconds"}:
            self.assertEqual(out[field], plan[field])
        for invalid in (["--accelerator-primary"], ["--probe-repeats", "3"], ["--probe-window-steps", "1"],
                        ["--cluster", "--probe-repeats", "101"], ["--cluster", "--probe-window-steps", "0"],
                        ["--cluster", "--probe-repeats", "6", "--probe-window-steps", "3"],
                        ["--cluster", "--probe-repeats", "14", "--probe-window-steps", "3"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid)

    def test_load_check_is_independent_of_history_and_allows_zero_budget(self):
        self.invoke("--cluster", "--check-cpu-load", "--probe-budget-seconds", "0")
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(policy["check_cpu_load"])
        self.assertIsNone(policy["history_dir"])
        self.assertIsNone(policy["cache_dir"])
        self.assertEqual(policy["probe_budget_seconds"], 0.)

    def test_guard_accepts_zero_and_positive_calibration_budgets(self):
        base = ["--cluster", "--guard-probe-budget", "--probe-budget-seconds"]
        self.invoke(*base, "0")
        zero = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(zero["guard_probe_budget"])
        self.assertEqual(zero["probe_budget_seconds"], 0.)
        self.invoke(*base, "2.5", "--calibrate")
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs,
                         dict(zero, max_probe_fraction=None, probe_budget_seconds=2.5))

    def test_forecast_tolerance_rejects_unusable_values_before_building_job(self):
        flag = "--probe-forecast-tolerance-seconds"
        guarded = ["--cluster", "--guard-probe-budget", "--probe-budget-seconds"]
        for invalid in ([flag, "0"], ["--cluster", "--probe-budget-seconds", "2", flag, ".1"],
                        [*guarded, "0", flag, ".1"],
                        *([*guarded, "2", flag, value] for value in ("-1", "inf", "nan", "2.1"))):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*invalid)
        self.cli.TrainingJob.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_forecast_tolerance_keeps_deadline_and_appears_in_worker_and_launcher_reports(self):
        flag = "--probe-forecast-tolerance-seconds"
        base = ["--cluster", "--guard-probe-budget", "--probe-budget-seconds", "2.5"]
        self.invoke(*base)
        policy = self.cli.AutoDevices.call_args.kwargs
        self.assertNotIn("probe_forecast_tolerance_seconds", policy)
        self.invoke(*base, flag, "0")
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs, policy)
        self.selection = dict(source="budget", plan=dict(budget_seconds=2.5, probe_forecast_tolerance_seconds=.5))
        self.result.report["device_selection"] = self.selection
        direct = json.loads(self.invoke(*base, flag, ".5"))
        self.assertEqual(self.cli.AutoDevices.call_args.kwargs, dict(policy, probe_forecast_tolerance_seconds=.5))
        self.assertEqual(direct["probe_forecast_tolerance_seconds"], .5)
        self.assertEqual(json.loads(self.invoke(*base, flag, ".5", "--history-dir", "history")), direct)

    def test_trial_costs_and_budget_decision_visible_in_worker_and_launcher_outputs(self):
        notes = dict(probe_timing=[dict(ranks=[0], wall_seconds=1.5)], budget_guard=dict(remaining_seconds=1.),
                     probe_history=dict(runs=1, decision="run"), skip_reason="seconds_budget_exhausted")
        self.selection = dict(source="budget", plan=dict(notes, budget_seconds=2.5))
        self.result.report.update(device_selection=self.selection)
        base = ["--cluster", "--guard-probe-budget", "--probe-budget-seconds", "2.5"]
        direct = json.loads(self.invoke(*base))
        for key, value in notes.items():
            self.assertEqual(direct[key], value)
        self.assertEqual(json.loads(self.invoke(*base, "--history-dir", "history")), direct)
        for seconds in (None, 0.):
            self.selection["plan"] = dict(budget_seconds=seconds, skip_reason="seconds_budget_exceeded")
            result = json.loads(self.invoke("--cluster"))
            self.assertTrue(set(notes).isdisjoint(result))

    def test_history_output_waits_for_final_load_and_write_outcome(self):
        profile = dict(reason="accepted", runs=2)
        before = dict(status="clear", logical_cpus=8)
        initial = dict(source="profiles", reason="consistent_calibrations",
                       plan=dict(profile_reuse=profile), cpu_load=before)
        self.result.report.update(device_selection=initial, resumed_from_step=2)
        final_load = dict(before, after_training=dict(status="busy"))
        outcome = dict(status="skipped", reason="cpu_busy")
        self.selection = dict(initial, cpu_load=final_load, history_write=outcome)

        def launch(worker, *, args, **kwargs):
            job, path = args
            worker(SimpleNamespace(rank=1), *args)
            self.assertFalse(path.exists())
            worker(SimpleNamespace(rank=0), *args)
            self.assertEqual(job.run.call_count, 2)
            self.assertEqual(self.stdout.getvalue(), "")
            self.assertEqual(set(json.loads(path.read_text(encoding="utf-8"))),
                             {"devices", "steps", "resumed_from_step", "loss", "validation"})
            return SimpleNamespace(selection=self.selection)

        self.cli.launch.side_effect = launch
        output = self.invoke("--cluster", "--history-dir", "history", "--check-cpu-load")
        self.assertEqual(json.loads(output), dict(devices=["cpu"], steps=3, resumed_from_step=2, loss=1.2,
                                                  validation=1.3, selection="profiles", profile_reuse=profile,
                                                  selection_reason="consistent_calibrations", cpu_load=final_load,
                                                  history_write=outcome))
        self.assertFalse(self.cli.launch.call_args.kwargs["args"][1].parent.exists())

    def test_history_metrics_cross_process_and_single_device(self):
        def launch(worker, *, args, **kwargs):
            child = multiprocessing.get_context("spawn").Process(target=_spawned_worker, args=(self.result, args[1]))
            child.start()
            try:
                child.join(15)
                self.assertEqual(child.exitcode, 0)
            finally:
                if child.is_alive():
                    child.kill()
                    child.join()
                child.close()
            return SimpleNamespace(selection=dict(source="single", history_write=dict(status="written")))

        self.cli.launch.side_effect = launch
        output = json.loads(self.invoke("--cluster", "--history-dir", "history"))
        self.assertEqual(output, dict(devices=["cpu"], steps=3, resumed_from_step=None, loss=1.2,
                                      validation=1.3, selection="single", history_write=dict(status="written")))
        self.assertFalse(self.cli.launch.call_args.kwargs["args"][1].parent.exists())

    def test_history_failure_after_worker_emits_nothing_and_removes_metrics(self):
        def fail(worker, *, args, **kwargs):
            worker(SimpleNamespace(rank=0), *args)
            self.assertTrue(args[1].is_file())
            raise RuntimeError("launcher failed")

        self.cli.launch.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "launcher failed"):
            self.invoke("--cluster", "--history-dir", "history")
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertFalse(self.cli.launch.call_args.kwargs["args"][1].parent.exists())

    def test_no_history_keeps_direct_output_and_original_worker_arguments(self):
        baseline = self.invoke("--device", "cpu")
        self.cli.launch.assert_not_called()
        self.selection = dict(source="unused", history_write=dict(status="unused"))
        self.assertEqual(self.invoke("--cluster"), baseline)
        self.assertEqual(len(self.cli.launch.call_args.kwargs["args"]), 1)

    def test_single_output_and_profile_decisions(self):
        result = SimpleNamespace(report=dict(devices=["cpu"], optimizer_steps=3, history=[dict(loss=1.2)]),
                                 validation=1.3)

        def output():
            with redirect_stdout(StringIO()) as stdout:
                self.cli.show(result)
            return json.loads(stdout.getvalue())

        original = dict(devices=["cpu"], steps=3, resumed_from_step=None, selection=None, loss=1.2, validation=1.3)
        self.assertEqual(output(), original)
        for source, reason, profile_reason in (("budget", "seconds_budget_exceeded", "profile_disagreement"),
                                               ("profiles", "consistent_calibrations", "accepted")):
            profile = dict(reason=profile_reason, runs=2)
            result.report["device_selection"] = dict(source=source, reason=reason, plan=dict(profile_reuse=profile))
            self.assertEqual(output(), dict(original, selection=source, selection_reason=reason, profile_reuse=profile))
        load = {"status": "busy", "logical_cpus": 8}
        result.report["device_selection"] = dict(source="budget", reason="cpu_busy", cpu_load=load)
        self.assertEqual(output(), dict(original, selection="budget", selection_reason="cpu_busy", cpu_load=load))


if __name__ == "__main__":
    unittest.main()
