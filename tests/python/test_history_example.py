"""Exercise the experiment history example without importing the training script."""
from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from threading import Barrier
from unittest.mock import patch

from examples import experiment_history as demo


def load(status):
    fractions = {"clear": [.1] * 3, "busy": [.8] * 3, "uncertain": [.45] * 3, "unavailable": []}[status]
    return dict(status=status, logical_cpus=8 if fractions else 0, busy_fractions=fractions, seconds=.12)


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class ExampleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "cache"
        stub = patch.object(demo, "train", return_value=dict(quality_ok=True))
        self.train = stub.start()
        self.addCleanup(stub.stop)

    def invoke(self, mode, *flags):
        output = StringIO()
        self.errors = StringIO()
        with redirect_stdout(output), redirect_stderr(self.errors):
            demo.main(["--mode", mode, "--history-dir", str(self.root), *flags])
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def pair_timer(self):
        now = 0.

        def advance():
            nonlocal now
            now += 7.

        barrier = Barrier(2, action=advance, timeout=3)

        def train(*args):
            barrier.wait()
            return dict(quality_ok=True)

        self.train.side_effect = train
        return patch("forest_p._experiment_execution.perf_counter", lambda: now)

    def test_reuse_pair_needs_no_extra_jobs_and_fallback_is_explicit(self):
        opts = ("--device", "mps", "--reuse-pair")
        with self.assertRaises(SystemExit):
            self.invoke("auto", *opts)
        self.assertIn("--reuse-pair", self.errors.getvalue())
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()
        with self.pair_timer():
            for needed in (2, 1):
                choice, report = self.invoke("auto", *opts, "--fallback", "pair")
                self.assertIsNone(choice["selected"])
                self.assertEqual(choice["coverage"][-1]["needed"], needed)
                self.assertEqual(choice["confirmation"] is None, needed == 2)
                self.assertEqual(report["fallback"]["name"], "pair")
                self.assertNotIn("confirmation", report)
            ordinary, = self.invoke("inspect", "--device", "mps")
            self.assertIsNone(ordinary["selected"])
            plan, report = self.invoke("auto", *opts, "--fallback", "pair")
        self.assertEqual((plan["selected"], plan["predicted_s"]), ("independent", 7.))
        self.assertEqual(len(plan["diagnostics"]["placements"]), 1)
        self.assertTrue(plan["coverage"][-1]["whole_batch"])
        self.assertNotIn("fallback", report)
        self.assertEqual(self.train.call_count, 6)

    def test_only_confirm_submits_the_pending_pair_when_there_is_no_selected_plan(self):
        device = ("--device", "cuda:0")
        opts = (*device, "--reuse-pair")
        empty, = self.invoke("inspect", *opts)
        self.assertIsNone(empty["confirmation"])
        with self.assertRaises(SystemExit):
            self.invoke("confirm", *opts)
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()
        with self.pair_timer():
            self.invoke("pair", *device)
            ordinary, = self.invoke("inspect", *device)
            self.assertNotIn("confirmation", ordinary)
            pending, = self.invoke("inspect", *opts)
            advice = pending["confirmation"]
            self.assertEqual(advice["assignments"], {"short": ["cpu"], "standard": ["cuda:0"]})
            self.assertEqual(advice["sample_seconds"], 7.)
            self.assertIsNone(advice["selected"])
            self.assertIsNone(advice["can_beat_selected"])
            with self.assertRaises(SystemExit):
                self.invoke("auto", *opts)
            self.assertEqual(self.train.call_count, 2)
            choice, report = self.invoke("confirm", *opts)
            self.assertEqual(choice["confirmation"], advice)
            self.assertEqual(report["confirmation"], advice)
            self.assertEqual([row["resources"] for row in report["tasks"]], [["cpu"], ["cuda:0"]])
            ready, = self.invoke("inspect", *opts)
            self.assertEqual(ready["selected"], "independent")
            self.assertIsNone(ready["confirmation"])
            with self.assertRaises(SystemExit):
                self.invoke("confirm", *opts)
            self.assertIn("--mode inspect", self.errors.getvalue())
        self.assertEqual(self.train.call_count, 4)

    def test_confirm_requires_explicit_accelerator_pair_and_disallows_fallback(self):
        for flags in (("--device", "mps"), ("--reuse-pair",),
                      ("--device", "mps", "--reuse-pair", "--fallback", "pair")):
            with self.subTest(flags=flags), patch.object(demo, "ExperimentHistory") as history:
                with self.assertRaises(SystemExit) as exc:
                    self.invoke("confirm", *flags)
                self.assertEqual(exc.exception.code, 2)
                history.assert_not_called()
        self.train.assert_not_called()

    def test_reuse_is_an_explicit_planning_option(self):
        for mode, flags in (("pair", ["--device", "mps"]), ("auto", []), ("inspect", [])):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.invoke(mode, "--reuse-pair", *flags)
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()

    def test_cold_auto_needs_evidence_and_changed_identity_does_not_launch(self):
        with self.assertRaises(SystemExit):
            self.invoke("auto")
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()
        report, = self.invoke("primary")
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["history"]["batches"], 2)
        decision, executed = self.invoke("auto")
        self.assertEqual(decision["selected"], "single")
        self.assertNotIn("forecast", decision)
        self.assertNotIn("fallback", decision)
        self.assertTrue(executed["quality_ok"])
        self.train.reset_mock()
        for flags in (("--device", "mps"), ("--environment", "changed")):
            with self.assertRaises(SystemExit):
                self.invoke("auto", *flags)
        self.train.assert_not_called()

    def test_inspect_maps_missing_options_without_dispatch_or_cache_creation(self):
        flags = ("--device", "mps", "--separate-cpu-load")
        with patch("forest_p._cpu_load.observe", return_value=load("clear")) as observe:
            cold, = self.invoke("inspect", *flags)
            self.assertIsNone(cold["selected"])
            self.assertIsNone(cold["predicted_s"])
            self.assertEqual(cold["history_status"], "miss")
            self.assertEqual([(r["example_mode"], r["needed"]) for r in cold["coverage"]],
                             [("helper", 1), ("primary", 1), ("primary", 1), ("pair", 2)])
            self.assertEqual(cold["coverage"][-1]["blocked_by"], ["short", "standard"])
            observe.assert_called_once_with()
            self.assertFalse(self.root.exists())
            self.train.assert_not_called()
            self.invoke("primary", *flags)
            self.train.reset_mock()
            ready, = self.invoke("inspect", *flags)
            self.assertEqual(ready["selected"], "single")
            self.assertEqual(ready["coverage"][-1]["blocked_by"], ["short"])
            self.assertEqual(ready["forecast"]["status"], "limited")
            self.train.assert_not_called()

    def test_cpu_only_inspect_and_unknown_load_return_without_training(self):
        cpu, = self.invoke("inspect")
        self.assertEqual([r["example_mode"] for r in cpu["coverage"]], ["primary", "primary"])
        with patch("forest_p._cpu_load.observe", return_value=load("uncertain")):
            row, = self.invoke("inspect", "--device", "cuda:0", "--separate-cpu-load")
        self.assertEqual(row["history_status"], "cpu_load_uncertain")
        self.assertTrue(all(r["needed"] is None for r in row["coverage"]))
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()

    def test_inspect_reports_partial_and_expired_records_without_replacing_them(self):
        with patch("time.time", return_value=100.) as clock:
            self.invoke("primary", "--device", "mps")
            clock.return_value = 105.
            self.invoke("helper", "--device", "mps")
            self.train.reset_mock()
            clock.return_value = 111.
            part, = self.invoke("inspect", "--device", "mps", "--max-age-seconds", "10")
            self.assertEqual(part["diagnostics"]["state"], "partially_expired")
            self.assertEqual({m["example_mode"] for m in part["diagnostics"]["measurements"]}, {"primary"})
            full, = self.invoke("inspect", "--device", "mps", "--max-age-seconds", "4")
            self.assertEqual(full["diagnostics"]["state"], "expired")
            ready, = self.invoke("inspect", "--device", "mps")
            self.assertIsNotNone(ready["selected"])
            self.train.assert_not_called()
        for value in ("-1", "0", "nan", "inf"):
            with self.assertRaises(SystemExit):
                self.invoke("primary", "--max-age-seconds", value)
        self.train.assert_not_called()

    def test_invalid_fallback_options_do_not_open_history_or_train(self):
        for mode, flags, hint in (
                ("primary", ("--fallback", "primary"), "--mode inspect or --mode auto"),
                ("helper", ("--device", "mps", "--fallback", "pair"), "--mode inspect or --mode auto"),
                ("pair", ("--device", "mps", "--fallback", "primary"), "--mode inspect or --mode auto"),
                ("inspect", ("--fallback", "pair"), "CPU helper"),
                ("auto", ("--fallback", "adaptive", "--separate-cpu-load"), "CPU helper"),
                ("inspect", ("--device", "mps", "--fallback", "adaptive"), "--separate-cpu-load"),
                ("auto", ("--device", "cuda:0", "--fallback", "adaptive", "--check-cpu-load"),
                 "--sample-between-batches")):
            with self.subTest(mode=mode, flags=flags), patch.object(demo, "ExperimentHistory") as history:
                with self.assertRaises(SystemExit) as error:
                    self.invoke(mode, *flags)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(hint, self.errors.getvalue())
                history.assert_not_called()
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()

    @patch("forest_p._cpu_load.observe")
    def test_inspect_returns_only_allowed_fallbacks_without_starting_work(self, observe):
        options = {"primary": {"short": ["cuda:0"], "standard": ["cuda:0"]},
                   "pair": {"short": ["cpu"], "standard": ["cuda:0"]}}
        for choice, status, expected in (("primary", "clear", "primary"), ("pair", "clear", "pair"),
                                         ("adaptive", "clear", "pair"), ("adaptive", "busy", "primary"),
                                         ("adaptive", "uncertain", None)):
            with self.subTest(choice=choice, status=status):
                observe.return_value = load(status)
                row, = self.invoke("inspect", "--device", "cuda:0", "--sample-between-batches", "--fallback", choice)
                self.assertIsNone(row["selected"])
                self.assertIsNone(row["predicted_s"])
                fallback = row["fallback"]
                self.assertEqual(fallback["suggested"], expected)
                self.assertEqual({name: entry["assignments"] for name, entry in fallback["candidates"].items()},
                                 options if choice == "adaptive" else {choice: options[choice]})
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()

    @patch("forest_p._cpu_load.observe")
    def test_no_suggestion_or_changed_load_never_forces_the_assignment(self, observe):
        flags = ("--device", "mps", "--separate-cpu-load", "--fallback", "adaptive")
        observe.return_value = load("unavailable")
        with self.assertRaises(SystemExit):
            self.invoke("auto", *flags)
        self.assertIn("--mode inspect --separate-cpu-load --fallback adaptive", self.errors.getvalue())
        observe.assert_called_once_with()
        observe.side_effect = [load("clear"), load("busy")]
        with self.assertRaises(SystemExit):
            self.invoke("auto", *flags)
        self.assertIn("--mode auto --separate-cpu-load --fallback adaptive", self.errors.getvalue())
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()

    def test_primary_fallback_records_once_and_a_qualified_plan_takes_precedence(self):
        cold, first = self.invoke("auto", "--fallback", "primary")
        self.assertIsNone(cold["selected"])
        self.assertIsNone(cold["predicted_s"])
        self.assertEqual(cold["fallback"]["suggested"], "primary")
        self.assertEqual(first["selected"], "assigned")
        self.assertEqual(first["fallback"], dict(name="primary", reason=cold["fallback"]["reason"]))
        self.assertEqual(first["history"]["batches"], 2)
        self.assertEqual(self.train.call_count, 2)
        ready, second = self.invoke("auto", "--fallback", "primary")
        self.assertEqual(ready["selected"], "single")
        self.assertIsNone(ready["fallback"]["suggested"])
        self.assertEqual(second["selected"], "single")
        self.assertNotIn("fallback", second)
        self.assertEqual(self.train.call_count, 4)

    def test_explicit_pair_fallback_runs_the_requested_jobs_and_propagates_quality_failure(self):
        flags = ("--device", "mps", "--fallback", "pair")
        cold, report = self.invoke("auto", *flags)
        self.assertIsNone(cold["selected"])
        self.assertEqual(cold["fallback"]["suggested"], "pair")
        self.assertEqual(report["fallback"], dict(name="pair", reason=cold["fallback"]["reason"]))
        self.assertEqual([r["resources"] for r in report["tasks"]], [["cpu"], ["mps"]])
        self.assertEqual(self.train.call_count, 2)
        self.train.return_value = dict(quality_ok=False)
        with self.assertRaisesRegex(SystemExit, "One or more experiments failed"):
            self.invoke("auto", *flags, "--environment", "changed")
        self.assertEqual(self.train.call_count, 4)

    @patch("forest_p._experiment_execution.perf_counter")
    @patch("forest_p._cpu_load.observe")
    def test_separate_load_implies_check_and_reports_observed_range(self, observe, clock):
        clock.return_value = 0.
        durations = iter((10., 20., 11., 21., 10., 20.))

        def complete(*args):
            clock.return_value += next(durations)
            return dict(quality_ok=True)

        self.train.side_effect = complete
        flags = ("--separate-cpu-load",)
        observe.return_value = load("busy")
        with self.assertRaises(SystemExit):
            self.invoke("auto", *flags)
        self.assertIn("--mode primary --separate-cpu-load", self.errors.getvalue())
        self.assertIn("busy CPU load", self.errors.getvalue())
        self.train.assert_not_called()
        report, = self.invoke("primary", *flags)
        self.assertEqual(report["history"]["status"], "recorded")
        plan, executed = self.invoke("auto", "--check-cpu-load", *flags)
        self.assertTrue(executed["quality_ok"])
        self.assertEqual(plan["cpu_load"]["status"], "busy")
        forecast = plan["forecast"]
        self.assertEqual(forecast["status"], "limited")
        self.assertEqual(forecast["min_samples"], 1)
        self.assertEqual(forecast["seconds"], plan["predicted_s"])
        self.assertIsNone(forecast["low_seconds"])
        self.assertIsNone(forecast["high_seconds"])
        measured, _ = self.invoke("auto", *flags)
        self.assertEqual(measured["forecast"], dict(status="measured", min_samples=2, seconds=31.,
                                                     low_seconds=30., high_seconds=32.))
        self.train.reset_mock()
        observe.return_value = load("clear")
        for option in (flags, ("--check-cpu-load",), ()):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                self.invoke("auto", *option)
        self.train.assert_not_called()

    @patch("forest_p._cpu_load.observe")
    def test_between_batches_inspection_shows_only_written_timings(self, observe):
        flags = ("--device", "mps", "--sample-between-batches")
        observe.return_value = load("clear")
        cold, = self.invoke("inspect", *flags)
        self.assertEqual(cold["cpu_load"]["status"], "clear")
        observe.assert_called_once_with()
        self.assertFalse(self.root.exists())
        self.train.assert_not_called()
        observe.side_effect = [load("clear"), load("clear"), load("busy")]
        report, = self.invoke("primary", *flags)
        self.assertTrue(report["quality_ok"])
        history = report["history"]
        self.assertEqual(history["status"], "partial")
        self.assertEqual(history["batches"], 1)
        self.assertEqual([o["profile"] for o in history["outcomes"]], ["clear", None])
        self.assertEqual(history["outcomes"][1]["reason"], "cpu_load_changed")
        observe.side_effect = None
        self.train.reset_mock()
        partial, = self.invoke("inspect", *flags)
        self.assertIsNone(partial["selected"])
        self.assertEqual([o["assignments"] for o in partial["observations"]], [{"short": ["mps"]}])
        other, = self.invoke("inspect", "--device", "mps", "--separate-cpu-load")
        self.assertEqual(other["observations"], [])
        self.train.assert_not_called()

    @patch("forest_p._cpu_load.observe")
    def test_between_batches_auto_preserves_flag_and_rechecks_busy_load(self, observe):
        flag = "--sample-between-batches"
        observe.return_value = load("busy")
        with self.assertRaises(SystemExit):
            self.invoke("auto", flag)
        self.assertIn("--mode primary " + flag, self.errors.getvalue())
        self.assertIn("busy CPU load", self.errors.getvalue())
        self.invoke("primary", flag)
        plan, executed = self.invoke("auto", flag, "--separate-cpu-load", "--check-cpu-load")
        self.assertEqual(plan["forecast"]["min_samples"], 1)
        self.assertEqual(executed["history"]["cpu_load"]["between"][0]["reading"], load("busy"))
        self.train.reset_mock()
        observe.side_effect = [load("busy"), load("clear")]
        with self.assertRaises(SystemExit):
            self.invoke("auto", flag)
        self.assertIn("--mode auto " + flag, self.errors.getvalue())
        self.train.assert_not_called()

    @patch("forest_p._cpu_load.observe")
    def test_separate_load_guidance_for_unknown_or_changed_conditions(self, observe):
        flags = ("--device", "mps", "--separate-cpu-load")
        observe.return_value = load("clear")
        self.invoke("primary", *flags)
        self.train.reset_mock()
        for status in ("uncertain", "unavailable"):
            observe.return_value = load(status)
            with self.subTest(status=status), self.assertRaises(SystemExit):
                self.invoke("auto", *flags)
            self.assertIn(status, self.errors.getvalue())
            self.assertIn("--mode primary --separate-cpu-load", self.errors.getvalue())
        observe.side_effect = [load("clear"), load("busy")]
        with self.assertRaises(SystemExit):
            self.invoke("auto", *flags)
        self.assertIn("--mode auto --separate-cpu-load", self.errors.getvalue())
        self.assertIn("replan", self.errors.getvalue())
        self.train.assert_not_called()

    def test_device_assignment_is_explicit_and_failed_tasks_stop_the_cli(self):
        for mode in ("helper", "pair"):
            with self.assertRaises(SystemExit):
                self.invoke(mode)
        self.train.assert_not_called()
        helper, = self.invoke("helper", "--device", "cuda:0")
        self.assertEqual(helper["tasks"][0]["resources"], ["cpu"])
        pair, = self.invoke("pair", "--device", "mps")
        self.assertEqual([r["resources"] for r in pair["tasks"]], [["cpu"], ["mps"]])
        self.train.return_value = {"quality_ok": False}
        with self.assertRaises(SystemExit):
            self.invoke("primary")
        with self.assertRaises(SystemExit):
            self.invoke("auto")


class TrainingCallbackTests(unittest.TestCase):
    def test_process_contract_and_validation_threshold(self):
        good = dict(devices=["cpu"], steps=3, loss=1., validation=2.)
        with patch.object(demo.subprocess, "run") as run:
            for changes in ({}, dict(devices=["mps"]), dict(steps=5), dict(validation=2.1)):
                run.return_value.stdout = json.dumps(dict(good, **changes))
                self.assertEqual(demo.train("short", ("cpu",), 1)["quality_ok"], not changes)
            self.assertEqual(run.call_args.args[0][-4:], ["--device", "cpu", "--steps", "3"])
            self.assertTrue(run.call_args.kwargs["check"])
