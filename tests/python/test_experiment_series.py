"""Exercise the series CLI and local history with deterministic training doubles."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from examples import experiment_series as example
from forest_p import _experiment_execution, _series_execution


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class SeriesExampleTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "history"
        self.train = Mock(return_value=dict(quality_ok=True))
        self.script = Mock(BATCH_SIZE=7)
        self.script.torch.get_num_threads.return_value = 4
        self.script.TrainingJob.side_effect = self.job
        self.load = Mock(return_value=self.script)
        self.now = 0.
        self.validation = 2.
        for hook in (patch.object(example, "_training_script", self.load),
                     patch.object(example.fresh, "train", self.train),
                     patch("subprocess.run", side_effect=AssertionError("unexpected launch"))):
            hook.start()
            self.addCleanup(hook.stop)

    def job(self, *args, steps, **options):
        def run(device):
            self.now += steps
            report = dict(devices=[device], optimizer_steps=steps, history=[dict(loss=1.25)])
            return SimpleNamespace(report=report, validation=self.validation)
        return SimpleNamespace(run=run)

    def invoke(self, *args, main=example.main):
        self.out, self.errors = StringIO(), StringIO()
        with redirect_stdout(self.out), redirect_stderr(self.errors):
            main(["--history-dir", str(self.path), *args])
        return [json.loads(line) for line in self.out.getvalue().splitlines()]

    def test_default_is_read_only_and_auto_does_not_train_for_evidence(self):
        cold, = self.invoke()
        self.assertEqual((cold["selected"], cold["predicted_s"]), (None, None))
        self.assertEqual(cold["series"]["spec"]["resource"], "cpu")
        self.assertEqual(cold["series"]["needed"], 2)
        self.assertEqual(len(cold["coverage"]), 2)
        with self.assertRaises(SystemExit) as exc:
            self.invoke("--mode", "auto")
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(cold, json.loads(self.out.getvalue()))
        self.assertFalse(self.path.exists())
        self.train.assert_not_called()
        self.load.assert_not_called()

    def test_series_rebuilds_each_job_and_auto_uses_only_complete_series_evidence(self):
        flags = ("--device", "mps", "--max-concurrent", "1")
        with patch.object(_series_execution, "perf_counter", lambda: self.now), \
                patch.object(_experiment_execution, "perf_counter", lambda: self.now):
            first, = self.invoke("--mode", "series", *flags)
            self.assertEqual(first["selected"], "series")
            self.assertEqual(first["makespan_seconds"], 8.)
            partial, = self.invoke(*flags)
            self.assertIsNone(partial["selected"])
            self.assertEqual(partial["series"]["needed"], 1)
            self.assertEqual(partial["observations"], [])
            self.invoke("--mode", "series", *flags)
            decision, report = self.invoke("--mode", "auto", *flags)
        self.assertEqual(decision["predicted_s"], 8.)
        self.assertEqual(decision["series"]["samples"], 2)
        self.assertEqual(decision["selected"], "series")
        self.assertEqual(report["selected"], "series")
        self.assertTrue(report["quality_ok"])
        self.assertEqual(self.load.call_count, 3)
        self.assertEqual(self.script.torch.set_num_threads.call_args_list, [call(1), call(4)] * 3)
        script = self.script
        expected = [call(script.build_model, script.build_optimizer, script.batch, script.loss,
                         validate=script.validate, steps=n, batch_size=7, microbatch_size=2, seed=120)
                    for n in (3, 5)]
        self.assertEqual(script.TrainingJob.call_args_list, expected * 3)
        for n, task in zip((3, 5), report["tasks"], strict=True):
            metrics = task["attempts"][0]["result"]["metrics"]
            self.assertEqual(metrics, dict(devices=["mps"], steps=n, loss=1.25, validation=2.,
                                           resumed_from_step=None, selection=None))
        self.train.assert_not_called()
        for changed in (("--device", "cuda:0"), (*flags, "--environment", "new")):
            other, = self.invoke(*changed)
            self.assertEqual(other["series"]["samples"], 0)

    def test_load_profile_and_series_guidance_require_no_training(self):
        for state in ("clear", "busy", "uncertain", "unavailable"):
            with patch("forest_p._cpu_load.observe", return_value={"status": state}) as sample:
                result, = self.invoke("--device", "mps", "--separate-cpu-load", "--max-age-seconds", "75")
            sample.assert_called_once()
            diagnostics = result["diagnostics"]
            self.assertEqual(diagnostics["max_age_seconds"], 75.)
            if state in ("clear", "busy"):
                series, = [m for m in diagnostics["measurements"] if m["example_mode"] == "series"]
                self.assertEqual(series["needed"], 2)
            else:
                self.assertEqual(diagnostics["state"], "cpu_load_" + state)
                self.assertEqual(diagnostics["measurements"], [])
        self.load.assert_not_called()
        self.train.assert_not_called()

    def test_invalid_metrics_stop_at_first_task_and_restore_threads(self):
        for validation in (2.01, -1., float("nan")):
            with self.subTest(value=validation), self.assertRaises(SystemExit):
                self.validation = validation
                self.invoke("--mode", "series")
            report = json.loads(self.out.getvalue())
            self.assertFalse(report["quality_ok"])
            self.assertEqual(report["tasks"][1]["failure"], "not_started")
            self.script.torch.set_num_threads.assert_called_with(4)
        self.assertEqual(self.script.TrainingJob.call_count, 3)
        self.train.assert_not_called()

    def test_fresh_modes_and_old_example_histories_are_distinct(self):
        flags = ("--device", "cuda:0")
        self.invoke("--mode", "primary", *flags, main=example.fresh.main)
        cold, = self.invoke(*flags)
        self.assertIsNone(cold["selected"])
        self.assertEqual(cold["history_status"], "miss")
        self.train.reset_mock()
        self.invoke("--mode", "primary", *flags)
        self.assertEqual(self.train.call_args_list,
                         [call("short", ("cuda:0",), 1), call("standard", ("cuda:0",), 1)])
        choice, done = self.invoke("--mode", "auto", *flags)
        self.assertEqual(choice["selected"], "single")
        self.assertTrue(done["quality_ok"])
        self.train.reset_mock()
        self.invoke("--mode", "helper", *flags)
        self.train.assert_called_once_with("short", ("cpu",), 1)
        self.train.reset_mock()
        self.invoke("--mode", "pair", *flags)
        self.train.assert_has_calls([call("short", ("cpu",), 1), call("standard", ("cuda:0",), 1)], any_order=True)
        limited, = self.invoke(*flags, "--max-concurrent", "1")
        self.assertEqual(limited["max_concurrent"], 1)
        self.assertEqual(limited["coverage"][-1]["reason"], "concurrency_limit")
        self.load.assert_not_called()

    def test_invalid_choices_stop_before_open_or_launch(self):
        confirm = ("--mode", "confirm", "--device", "mps", "--reuse-pair")
        for args in (("--mode", "pair"), ("--mode", "helper"), ("--max-concurrent", "0"),
                     ("--max-concurrent", "-1"), ("--max-concurrent", "1.5"),
                     ("--mode", "pair", "--device", "mps", "--max-concurrent", "1"),
                     ("--mode", "confirm", "--device", "mps"), ("--mode", "confirm", "--reuse-pair"),
                     (*confirm, "--max-concurrent", "1"),
                     (*confirm, "--repetitions", "10", "--acquisition-seconds", "0")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                self.invoke(*args)
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.path.exists())
        self.train.assert_not_called()
        self.load.assert_not_called()

    def test_projection_does_not_collect_or_repeat_work(self):
        flags = ("--repetitions", "50", "--acquisition-seconds", "6", "--overhead-seconds", ".1")
        empty, = self.invoke(*flags)
        self.assertEqual(empty["payback"]["status"], "no_selection")
        self.assertFalse(self.path.exists())
        self.assertNotIn("payback", self.invoke()[0])
        self.train.side_effect = lambda *_: self.advance(6.)
        with patch.object(_series_execution, "perf_counter", lambda: self.now), \
                patch.object(_experiment_execution, "perf_counter", lambda: self.now):
            for _ in range(2):
                self.invoke("--mode", "primary")
                self.invoke("--mode", "series")
            same, = self.invoke(*flags, "--baseline", "series")
            self.assertEqual(same["payback"]["status"], "same_schedule")
            decision, result = self.invoke(*flags, "--mode", "auto")
        self.assertEqual(decision["payback"]["status"], "measured")
        self.assertAlmostEqual(decision["payback"]["point"]["net_seconds"], 189.)
        self.assertEqual(result["selected"], "series")
        self.assertEqual(self.script.TrainingJob.call_count, 6)
        self.assertEqual(self.train.call_count, 4)

    def pair_timer(self):
        def train(*_):
            barrier.wait()
            return dict(quality_ok=True)

        barrier = Barrier(2, action=lambda: self.advance(5.), timeout=3)
        self.train.side_effect = train
        return patch.object(_experiment_execution, "perf_counter", lambda: self.now)

    def test_explicit_pair_can_compete_against_series_and_preserves_worker_limit(self):
        device = ("--device", "mps")
        request = (*device, "--reuse-pair", "--repetitions", "10", "--acquisition-seconds", "0",
                   "--baseline", "series")
        with patch.object(_series_execution, "perf_counter", lambda: self.now), self.pair_timer():
            for _ in range(2):
                self.invoke("--mode", "series", *device)
                self.invoke("--mode", "pair", *device)
            ordinary, = self.invoke(*device)
            self.assertEqual(ordinary["selected"], "series")
            blocked, = self.invoke(*request, "--max-concurrent", "1")
            self.assertEqual(blocked["selected"], "series")
            self.assertEqual(blocked["coverage"][-1]["reason"], "concurrency_limit")
            choice, executed = self.invoke("--mode", "auto", *request)
        self.assertEqual(choice["payback"]["conservative"]["net_seconds"], 30.)
        self.assertEqual(len(choice["diagnostics"]["placements"]), 2)
        self.assertEqual(executed["selected"], "independent")
        self.assertEqual(self.train.call_count, 6)
        self.assertEqual(self.script.TrainingJob.call_count, 4)

    def test_confirm_uses_only_the_pending_pair_even_with_a_qualified_series(self):
        device = ("--device", "mps")
        opts = (*device, "--reuse-pair", "--max-concurrent", "2")
        with patch.object(_series_execution, "perf_counter", lambda: self.now), self.pair_timer():
            for _ in range(2):
                self.invoke("--mode", "series", *device)
            self.invoke("--mode", "pair", *device)
            blocked, = self.invoke(*device, "--reuse-pair", "--max-concurrent", "1")
            self.assertIsNone(blocked["confirmation"])
            pending, = self.invoke(*opts)
            advice = pending["confirmation"]
            self.assertEqual(advice["assignments"], {"short": ["cpu"], "standard": ["mps"]})
            self.assertEqual((advice["selected"], advice["selected_seconds"]), ("series", 8.))
            self.assertEqual(advice["sample_seconds"], 5.)
            self.assertTrue(advice["can_beat_selected"])
            decision, auto = self.invoke("--mode", "auto", *opts)
            self.assertEqual(decision["confirmation"], advice)
            self.assertEqual(auto["selected"], "series")
            self.assertNotIn("confirmation", auto)
            self.assertEqual(self.train.call_count, 2)
            choice, confirmed = self.invoke("--mode", "confirm", *opts)
            self.assertEqual(choice["confirmation"], advice)
            self.assertEqual(confirmed["confirmation"], advice)
            self.assertEqual([t["resources"] for t in confirmed["tasks"]], [["cpu"], ["mps"]])
            next_plan, = self.invoke(*opts)
            self.assertIsNone(next_plan["confirmation"])
            self.assertEqual(next_plan["selected"], "independent")
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--mode", "confirm", *opts)
            self.assertEqual(exc.exception.code, 2)
        self.assertEqual(self.train.call_count, 4)
        self.assertEqual(self.load.call_count, 3)

    def advance(self, elapsed):
        self.now += elapsed
        return dict(quality_ok=True)

    def test_incomplete_or_invalid_budgets_stop_even_for_explicit_assignments(self):
        for args in (("--repetitions", "20"), ("--acquisition-seconds", "0"), ("--baseline", "single"),
                     ("--repetitions", "-1", "--acquisition-seconds", "0"),
                     ("--repetitions", "3", "--acquisition-seconds", "nan"),
                     ("--repetitions", "3", "--acquisition-seconds", "0", "--mode", "primary")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.invoke(*args)
        self.assertFalse(self.path.exists())
        self.train.assert_not_called()
        self.load.assert_not_called()
