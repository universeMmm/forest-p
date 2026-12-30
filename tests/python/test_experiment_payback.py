"""The optional cost estimate must use the final, executable schedule."""
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _experiment_execution, _experiment_store, _series_execution
from forest_p.experiments import ExperimentHistory, Payback, RunEstimate, SeriesSpec


SINGLE = dict(a=("x",), b=("x",))
PAIR = dict(a=("y",), b=("x",))
JOBS = dict(a=[RunEstimate(("x",)), RunEstimate(("y",))], b=[RunEstimate(("x",))])
SPEC = SeriesSpec(("a", "b"), "x", "base-v1")


class PaybackInputs(unittest.TestCase):
    def test_decimal_tie_and_large_horizons_keep_the_integer_boundary(self):
        from forest_p._experiment_payback import _projection

        tied = _projection(Payback(3, .3, overhead_seconds=.1), .4, .2)
        self.assertEqual((tied["net_seconds"], tied["break_even_repetitions"], tied["positive"]), (0., 3, False))
        large = _projection(Payback(10**12+1, 10**12+.4), 2., 1.)
        self.assertEqual((large["net_seconds"], large["break_even_repetitions"]), (.6, 10**12+1))
        equal = _projection(Payback(50, 0.), .1+.2, .3)
        self.assertIsNone(equal["break_even_repetitions"])

    def test_require_explicit_real_cost_and_integer_count(self):
        for bad in (True, 0, -1, 1., "2", 2**53):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Payback(bad, 1.)
        for bad in (False, -1, None, "0", float("inf"), float("nan"), 10**500):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Payback(1, bad)
            with self.assertRaises(ValueError):
                Payback(1, 0., overhead_seconds=bad)
        with self.assertRaises(ValueError):
            Payback(1, 0., baseline="fastest")

    def test_invalid_request_fails_before_sampling(self):
        history = ExperimentHistory(".", "work", "host")
        with patch.object(ExperimentHistory, "_load", side_effect=AssertionError):
            with self.assertRaises(TypeError):
                history.plan(JOBS, payback={})
            with self.assertRaises(ValueError):
                history.plan(JOBS, strategy="single", payback=Payback(1, 0.))


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class PaybackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = ExperimentHistory(Path(folder.name) / "local", "workload", "host")
        self.time, self.now = 0., 1000.
        for hook in (patch("time.time", lambda: self.now),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.time),
                     patch.object(_series_execution, "perf_counter", lambda: self.time)):
            hook.start()
            self.addCleanup(hook.stop)

    def tick(self, seconds, ok=True):
        self.time += seconds
        return dict(quality_ok=ok)

    def solo(self, seconds=10.):
        self.engine.run(SINGLE, lambda *_: self.tick(seconds))
        self.engine.run(dict(a=("y",)), lambda *_: self.tick(16.))

    def series(self, seconds, ok=True):
        self.engine.run_series(SPEC, lambda _: nullcontext(lambda *_: self.tick(seconds/2, ok)))

    def overlap(self, seconds):
        barrier = Barrier(2, action=lambda: self.tick(seconds), timeout=5)

        def run(*_):
            barrier.wait()
            return dict(quality_ok=True)
        self.engine.run(PAIR, run)

    def plan(self, n=5, cost=20., *, base="single", overhead=0., jobs=JOBS, **kwargs):
        return self.engine.plan(jobs, series=SPEC, diagnose=True,
                                payback=Payback(n, cost, base, overhead), **kwargs)

    def estimate(self, *args, **kwargs):
        return self.plan(*args, **kwargs)["history"]["payback"]

    def test_no_selection_and_expiry_no_disk_writes_or_synthetic_forecast(self):
        cold = self.plan()
        self.assertFalse(self.engine.directory.exists())
        self.assertEqual(cold["history"]["diagnostics"]["placements"], [])
        self.assertEqual(cold["history"]["payback"]["status"], "no_selection")
        self.series(13.)
        self.series(13.)
        report = self.estimate()
        self.assertEqual((report["status"], report["point"]), ("missing_baseline", None))
        self.solo()
        self.now += 3601.
        self.assertEqual(self.estimate()["status"], "no_selection")

    def test_projection_uses_whole_series_and_charges_costs_exactly_once(self):
        self.solo()
        self.series(14.)
        self.series(16.)
        limited = self.estimate()
        self.assertEqual((limited["status"], limited["conservative"]), ("limited", None))
        self.assertEqual(limited["point"]["net_seconds"], 5.)
        self.solo(11.)
        report = self.estimate(overhead=1.)
        self.assertEqual((report["selected"], report["status"]), ("series", "measured"))
        self.assertEqual(report["baseline_forecast"]["seconds"], 21.)
        self.assertEqual(report["selected_forecast"]["seconds"], 15.)
        self.assertEqual(report["point"], dict(saved_per_submission_seconds=5., net_seconds=5.,
                                                break_even_repetitions=4, positive=True))
        self.assertEqual(report["conservative"], dict(saved_per_submission_seconds=3., net_seconds=-5.,
                                                       break_even_repetitions=7, positive=False))
        self.assertFalse(self.estimate(4, overhead=1.)["point"]["positive"])
        self.assertEqual(self.estimate(4, overhead=1.)["point"]["net_seconds"], 0.)
        self.assertEqual(self.estimate(1, 0.)["point"]["break_even_repetitions"], 1)
        self.assertIsNone(self.estimate(overhead=7.)["point"]["break_even_repetitions"])

    def test_selected_can_differ_from_fastest_and_series_can_be_manual_reference(self):
        for _ in range(2):
            self.solo()
            self.series(19.)
        plan = self.plan()
        self.assertEqual((plan["fastest"], plan["selected"]), ("series", "single"))
        report = plan["history"]["payback"]
        self.assertEqual((report["status"], report["point"]), ("same_schedule", None))
        slower = self.estimate(base="series")
        self.assertEqual(slower["point"]["net_seconds"], -25.)
        self.assertIsNone(slower["point"]["break_even_repetitions"])
        self.series(1., ok=False)
        self.assertEqual(self.estimate(base="series")["status"], "missing_baseline")

    def test_repeated_overlap_is_one_batch_even_when_members_were_measured_once(self):
        self.solo()
        for duration in (15., 14.):
            self.series(17.)
            self.overlap(duration)
        plan = self.plan(base="series")
        report = plan["history"]["payback"]
        self.assertEqual((plan["selected"], report["status"]), ("independent", "measured"))
        self.assertEqual(report["point"]["saved_per_submission_seconds"], 2.5)
        self.assertEqual(report["conservative"]["saved_per_submission_seconds"], 2.)
        placements = plan["history"]["diagnostics"]["placements"]
        self.assertEqual(len(placements), 3)
        concurrent, = [r for r in placements if len(r["batches"]) == 1]
        self.assertEqual(concurrent["strategies"], ["independent", "mixed"])
        self.assertEqual(concurrent["seconds"], 14.5)
        limited = self.plan(max_concurrent=1)
        self.assertEqual(limited["selected"], "series")
        self.assertEqual(len(limited["history"]["diagnostics"]["placements"]), 2)

    def test_diagnostic_aliases_and_slower_overlaps_exclude_ineligible_ones(self):
        self.solo()
        self.overlap(25.)
        placements = self.plan()["history"]["diagnostics"]["placements"]
        self.assertEqual([p["strategies"] for p in placements], [["single", "independent", "mixed"], []])
        self.assertEqual(placements[1]["batches"], [{"a": ["y"], "b": ["x"]}])
        restricted = self.plan(overrides={"a": ["x"]})
        self.assertEqual(len(restricted["history"]["diagnostics"]["placements"]), 1)

    def test_no_assumption_of_repeated_evidence_for_user_estimates_or_load_changes(self):
        self.solo()
        self.series(12.)
        self.series(12.)
        jobs = dict(JOBS, b=[RunEstimate(("x",), 10., True)])
        result = self.estimate(jobs=jobs)
        self.assertEqual((result["status"], result["point"]), ("provided", None))
        self.engine = replace(self.engine, cpu_resources=("y",), separate_cpu_load=True)
        with patch("forest_p._cpu_load.observe", return_value={"status": "uncertain"}):
            self.assertEqual(self.estimate()["status"], "no_selection")

    def test_diagnostic_is_optional_sealed_and_does_not_read_twice_or_resubmit(self):
        self.solo()
        ordinary = self.engine.plan(JOBS, series=SPEC)
        self.assertNotIn("payback", ordinary["history"])
        with patch.object(_experiment_store, "recent", wraps=_experiment_store.recent) as read:
            plan = self.plan(5000, 1.)
            read.assert_called_once()
        self.assertEqual(plan["selected"], ordinary["selected"])
        self.assertEqual(plan["plans"], ordinary["plans"])
        run = Mock(side_effect=lambda *_: self.tick(10.))
        copied = json.loads(json.dumps(plan, allow_nan=False))
        copied["history"]["payback"]["acquisition_seconds"] = 0.
        with self.assertRaisesRegex(ValueError, "modified"):
            self.engine.execute(copied, run)
        run.assert_not_called()
        self.engine.execute(plan, run)
        self.assertEqual(run.call_count, 2)
