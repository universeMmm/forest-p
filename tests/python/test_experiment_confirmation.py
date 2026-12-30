"""Use one required submission to corroborate an explicitly named whole batch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, call, patch

from forest_p import _cpu_load, _experiment_execution, _experiment_store, _series_execution
from forest_p.experiments import ExperimentHistory, RunEstimate, SeriesSpec, batch_confirmation


PAIR = dict(a=("cpu",), b=("mps",))
SINGLE = dict(a=("mps",), b=("mps",))
JOBS = dict(a=[RunEstimate(("cpu",)), RunEstimate(("mps",))], b=[RunEstimate(("mps",))])


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.history = ExperimentHistory(Path(temp.name) / "history", "work", "host", max_age_seconds=10.)
        self.elapsed, self.now = 0., 100.
        for hook in (patch("time.time", lambda: self.now),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
                     patch.object(_series_execution, "perf_counter", lambda: self.elapsed)):
            hook.start()
            self.addCleanup(hook.stop)

    def tick(self, seconds):
        self.elapsed += seconds
        return dict(quality_ok=True)

    def concurrent(self, seconds, *, size=2, fail=None):
        barrier = Barrier(size, action=lambda: self.tick(seconds), timeout=5)

        def run(task, resources, attempt):
            barrier.wait()
            return dict(quality_ok=task != fail)
        return run

    def record(self, *times):
        for seconds in times:
            result = self.history.run(PAIR, self.concurrent(seconds), explain=True)
            self.assertTrue(result["history"]["outcomes"][0]["accepted"])

    def plan(self, jobs=JOBS, **kwargs):
        return self.history.plan(jobs, reuse_batches=[PAIR], **kwargs)

    def reject(self, plan, mapping=PAIR):
        callback = Mock()
        with self.assertRaises(ValueError):
            self.history.confirm_batch(plan, mapping, callback)
        callback.assert_not_called()

    def test_pure_report_from_a_serialized_plan_without_a_selected_schedule(self):
        self.record(20.)
        plan = self.plan(diagnose=True)
        before = json.dumps(plan)
        mapping = dict(b=["mps"], a=["cpu"])
        with patch.object(_experiment_store, "recent", side_effect=AssertionError), \
                patch.object(_cpu_load, "observe", side_effect=AssertionError):
            report = batch_confirmation(plan, mapping)
            self.assertEqual(report, dict(assignments=mapping, reason="insufficient_samples",
                                          sample_seconds=20., compatible_seconds=[17., 23.],
                                          median_seconds=[18.5, 21.5], selected=None,
                                          selected_seconds=None, can_beat_selected=None))
            self.assertEqual(report, batch_confirmation(json.loads(before), PAIR))
        report["assignments"]["a"].append("gpu")
        self.assertEqual(mapping["a"], ["cpu"])
        self.assertEqual(json.dumps(plan), before)

    def test_confirm_only_the_named_batch_once_then_require_a_fresh_plan(self):
        self.record(10.)
        plan = self.plan()
        expected = batch_confirmation(plan, PAIR)
        run = Mock(side_effect=self.concurrent(11.5))
        result = self.history.confirm_batch(json.loads(json.dumps(plan)), PAIR, run)
        self.assertEqual(result["confirmation"], expected)
        self.assertEqual(result["selected"], "assigned")
        self.assertCountEqual(run.call_args_list, [call(t, g, 1) for t, g in PAIR.items()])
        self.assertTrue(result["history"]["outcomes"][0]["accepted"])
        self.assertEqual(result["history"]["batches"], 1)
        self.reject(plan)
        current = self.plan()
        self.assertEqual(current["selected"], "independent")
        self.assertEqual(current["plans"]["independent"]["makespan_seconds"], 10.75)
        self.assertEqual(len(current["history"]["observations"]), 1)
        self.assertIsNone(batch_confirmation(current, PAIR))
        self.assertIsNone(self.history.plan(JOBS)["selected"])
        self.reject(current)

    def test_drift_can_recur_before_the_new_speed_is_corroborated(self):
        self.record(10., 10., 15.)
        for sample in (15., 10.):
            pending = self.plan()
            self.assertIsNone(pending["selected"])
            advice = batch_confirmation(pending, PAIR)
            self.assertEqual((advice["reason"], advice["sample_seconds"]), ("timing_changed", sample))
            self.history.confirm_batch(pending, PAIR, self.concurrent(10.))
        current = self.plan()
        self.assertEqual(current["selected"], "independent")
        self.assertEqual(current["history"]["observations"][0]["samples"], 2)
        self.assertEqual(current["plans"]["independent"]["makespan_seconds"], 10.)

    def test_strict_comparison_and_switching_margin_are_distinct(self):
        self.record(20.)
        for total, expected in ((18.5, False), (19., True)):
            self.history.run(SINGLE, lambda *_: self.tick(total / 2))
            plan = self.plan()
            advice = batch_confirmation(plan, PAIR)
            self.assertEqual(advice["selected"], "single")
            self.assertEqual(advice["selected_seconds"], plan["plans"]["single"]["makespan_seconds"])
            self.assertIs(advice["can_beat_selected"], expected)
        # A lower point estimate still has to clear the normal gain threshold.
        self.history.confirm_batch(plan, PAIR, self.concurrent(17.))
        current = self.plan()
        self.assertEqual((current["fastest"], current["selected"]), ("independent", "single"))

    def test_confirm_does_not_dispatch_an_already_selected_series(self):
        spec = SeriesSpec(("a", "b"), "mps", "base")
        for _ in range(2):
            self.history.run_series(spec, lambda _: nullcontext(lambda *_: self.tick(5.)))
        self.record(10., 10., 15.)
        plan = self.plan(series=spec)
        advice = batch_confirmation(plan, PAIR)
        self.assertEqual((advice["selected"], advice["selected_seconds"]), ("series", 10.))
        self.assertIs(advice["can_beat_selected"], False)
        result = self.history.confirm_batch(plan, PAIR, self.concurrent(15.))
        self.assertEqual(result["confirmation"], advice)
        self.assertEqual(result["selected"], "assigned")
        after = self.plan(series=spec)
        self.assertEqual(after["selected"], "series")
        self.assertEqual(after["history"]["series"]["samples"], 2)
        self.assertEqual(after["plans"]["independent"]["makespan_seconds"], 15.)

    def test_only_exact_explicit_reuse_is_authorized(self):
        cold = self.plan()
        self.assertIsNone(batch_confirmation(cold, PAIR))
        self.reject(cold)
        self.record(10.)
        self.history.run(SINGLE, lambda *_: self.tick(6.))
        for plan in (self.history.plan(JOBS), self.history.plan(JOBS, inspect_batches=[PAIR]),
                     self.history.plan(JOBS, fallbacks={"pair": PAIR}),
                     self.plan(max_concurrent=1), self.plan(overrides={"a": ("mps",)}),
                     self.plan(strategy="independent"), self.plan(strategy="single")):
            self.assertIsNone(batch_confirmation(plan, PAIR))
            self.reject(plan)
        plan = self.plan()
        for other in (dict(a=("mps",), b=("cpu",)), dict(a=("cpu",), b=("cuda",))):
            self.assertIsNone(batch_confirmation(plan, other))
            self.reject(plan, other)

    def test_bad_mapping_or_edited_plan_cannot_submit(self):
        self.record(10.)
        plan = self.plan()
        for mapping in (None, [], {}, dict(a=("cpu",)), dict(a=("cpu",), c=("mps",)),
                        SINGLE, dict(PAIR, a="cpu"), dict(PAIR, a=())):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                batch_confirmation(plan, mapping)
            self.reject(plan, mapping)
        for key in ("observations", "coverage", "seal"):
            changed = json.loads(json.dumps(plan))
            del changed["history"][key]
            with self.assertRaises(ValueError):
                batch_confirmation(changed, PAIR)
            self.reject(changed)

    def test_failed_unavailable_and_unverified_members_are_excluded(self):
        self.record(10.)
        for flags in (dict(available=False), dict(quality_ok=False), dict(failure="error"), dict(seconds=3.)):
            plan = self.plan(dict(JOBS, a=[RunEstimate(("cpu",), **flags)]))
            self.assertIsNone(batch_confirmation(plan, PAIR))
            self.reject(plan)

    def test_quality_failure_is_not_retried_or_counted_as_confirmation(self):
        self.record(10.)
        run = Mock(side_effect=self.concurrent(10., fail="a"))
        result = self.history.confirm_batch(self.plan(), PAIR, run)
        self.assertEqual((result["failed_tasks"], result["retries"], run.call_count), (["a"], 0, 2))
        self.assertEqual(result["history"]["outcomes"][0]["reason"], "failed")
        failed = self.plan()
        self.assertIsNone(batch_confirmation(failed, PAIR))
        self.reject(failed)
        self.record(10.)
        self.assertIsNone(self.plan()["selected"])

    def test_sequential_callbacks_cannot_confirm_an_overlap(self):
        self.record(10.)
        with patch.object(_experiment_execution, "ThreadPoolExecutor", lambda **_: ThreadPoolExecutor(max_workers=1)):
            result = self.history.confirm_batch(self.plan(), PAIR, lambda *_: self.tick(5.))
        self.assertTrue(result["quality_ok"])
        self.assertEqual(result["history"]["outcomes"][0]["reason"], "no_overlap")
        current = self.plan()
        self.assertIsNone(current["selected"])
        self.assertIsNone(batch_confirmation(current, PAIR))
        self.reject(current)

    def test_latest_snapshot_required_even_if_original_advice_is_still_readable(self):
        self.record(10.)
        self.now += 3.
        pending = self.plan()
        self.now -= 1.
        self.reject(pending)
        self.now += 2.
        self.history.run({"a": ("mps",)}, lambda *_: self.tick(5.))
        self.reject(pending)
        newer = self.plan()
        self.now += 7.  # The pair expired, but the most recent singleton is still in date.
        self.reject(newer)
        self.assertIsNotNone(batch_confirmation(newer, PAIR))
        self.assertIsNone(batch_confirmation(self.plan(), PAIR))

    def test_cpu_profile_changes_before_or_after_dispatch(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "busy"}):
            self.record(10.)
            pending = self.plan()
        for status in ("clear", "uncertain", "unavailable"):
            with patch.object(_cpu_load, "observe", return_value={"status": status}):
                self.reject(pending)
                self.assertIsNone(batch_confirmation(self.plan(), PAIR))
        with patch.object(_cpu_load, "observe", side_effect=[{"status": "busy"}, {"status": "clear"}]):
            result = self.history.confirm_batch(pending, PAIR, self.concurrent(10.))
        self.assertTrue(result["quality_ok"])
        self.assertEqual(result["history"]["status"], "cpu_load_changed")
        with patch.object(_cpu_load, "observe", return_value={"status": "busy"}):
            after = self.plan()
            self.assertIsNone(after["selected"])
            self.assertEqual(batch_confirmation(after, PAIR), batch_confirmation(pending, PAIR))

    def test_batched_sampling_and_grouped_resources(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True,
                               sample_between_batches=True)
        mapping = dict(a=("gpu1", "gpu0"), b=("cpu",), c=("mps",))
        options = {t: [RunEstimate(resources)] for t, resources in mapping.items()}
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            self.history.run(mapping, self.concurrent(20., size=3))
            pending = self.history.plan(options, reuse_batches=[mapping])
            advice = batch_confirmation(pending, mapping)
            self.assertEqual(advice["assignments"]["a"], ["gpu0", "gpu1"])
            result = self.history.confirm_batch(pending, advice["assignments"], self.concurrent(20., size=3))
            self.assertEqual(result["history"]["outcomes"][0]["profile"], "clear")
            current = self.history.plan(options, reuse_batches=[mapping])
            self.assertEqual(current["selected"], "mixed")
