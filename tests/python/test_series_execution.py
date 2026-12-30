"""A process series has one lifetime and no implicit retries or fallback."""

from contextlib import contextmanager, nullcontext
import json
from threading import get_ident
import unittest
from unittest.mock import patch

from forest_p import _experiment_execution, _series_execution
from forest_p._experiment_series import SeriesSpec
from forest_p._series_execution import dispatch


SPEC = SeriesSpec(("z", "a", "b"), "gpu", "revision")


class SeriesExecutionTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        for module in (_experiment_execution, _series_execution):
            clock = patch.object(module, "perf_counter", lambda: self.now)
            clock.start()
            self.addCleanup(clock.stop)

    def test_order_and_entire_lifetime_on_calling_thread(self):
        events = []

        def open_series(spec):
            events.append(("open", spec, get_ident()))
            self.now += 2

            @contextmanager
            def session():
                def run(task, resources, attempt):
                    events.append((task, resources, attempt, get_ident()))
                    self.now += 1
                    return dict(quality_ok=True, label=task)

                self.now += 3
                yield run
                events.append(("close", get_ident()))
                self.now += 4

            return session()

        report = dispatch(SPEC, open_series)
        thread = get_ident()
        self.assertEqual(events, [("open", SPEC, thread), ("z", ("gpu",), 1, thread),
                                  ("a", ("gpu",), 1, thread), ("b", ("gpu",), 1, thread),
                                  ("close", thread)])
        self.assertTrue(report["quality_ok"])
        self.assertEqual(report["selected"], "series")
        self.assertEqual(report["series"], dict(startup_seconds=5., cleanup_seconds=4.,
                                                 failure=None, error_type=None))
        self.assertEqual(report["makespan_seconds"], 12.)
        self.assertEqual(report["failed_tasks"], [])
        self.assertEqual((report["retries"], report["failed_attempts"]), (0, 0))
        for i, row in enumerate(report["tasks"]):
            self.assertEqual((row["start_seconds"], row["end_seconds"]), (5. + i, 6. + i))
            self.assertEqual(row["resources"], ["gpu"])
            attempt, = row["attempts"]
            self.assertEqual(attempt["result"]["label"], SPEC.tasks[i])
            self.assertEqual(attempt["elapsed_seconds"], 1.)

    def test_startup_failure_charges_only_the_open_time(self):
        def broken(_):
            self.now += 10
            raise OSError("private diagnostic")

        with self.assertRaises(TypeError):
            dispatch(SPEC, None)
        report = dispatch(SPEC, broken)
        self.assertEqual(report["series"], dict(startup_seconds=10., cleanup_seconds=0.,
                                                 failure="startup_failed", error_type="OSError"))
        self.assertFalse(report["quality_ok"])
        self.assertEqual(report["failed_tasks"], list(SPEC.tasks))
        self.assertEqual(report["failed_attempts"], 0)
        self.assertTrue(all(t["attempts"] == [] and t["failure"] == "not_started" for t in report["tasks"]))
        self.assertNotIn("private diagnostic", json.dumps(report))

    def test_invalid_session_callback_cannot_be_suppressed(self):
        @contextmanager
        def broken(_):
            self.now += 4
            try:
                yield None
            except Exception:
                self.now += 3

        report = dispatch(SPEC, broken)
        self.assertFalse(report["quality_ok"])
        self.assertEqual(report["series"], dict(startup_seconds=4., cleanup_seconds=3.,
                                                 failure="startup_failed", error_type="TypeError"))
        self.assertEqual(report["failed_attempts"], 0)

    def test_failed_task_stops_series_even_if_exit_suppresses_the_error(self):
        def run(task, *_):
            events.append(task)
            self.now += 1
            if task == "z":
                return dict(quality_ok=True, published=task)
            if isinstance(output, Exception):
                raise output
            return output

        @contextmanager
        def transaction(_):
            try:
                yield run
                events.append("commit")
            except Exception:
                events.append("rollback")
                self.now += 3

        for output, reason, error in ((RuntimeError("private diagnostic"), "exception", "RuntimeError"),
                                      (dict(quality_ok=False), "quality_failed", None),
                                      (dict(quality_ok=1), "invalid_result", None),
                                      (None, "invalid_result", None)):
            with self.subTest(reason=reason):
                events = []
                report = dispatch(SPEC, transaction)
                self.assertEqual(events, ["z", "a", "rollback"])
                self.assertEqual(report["series"], dict(startup_seconds=0., cleanup_seconds=3.,
                                                         failure=reason, error_type=error))
                self.assertFalse(report["quality_ok"])
                self.assertEqual(report["makespan_seconds"], 5.)
                self.assertEqual(report["failed_tasks"], ["a", "b"])
                self.assertEqual((report["failed_attempts"], report["retries"]), (1, 0))
                first, second, third = report["tasks"]
                self.assertEqual(first["attempts"][0]["result"]["published"], "z")
                self.assertEqual(second["attempts"][0]["failure"], reason)
                self.assertEqual(third["failure"], "not_started")
                self.assertEqual(third["attempts"], [])
                self.assertIsNone(third["start_seconds"])
                self.assertIsNone(third["end_seconds"])
                self.assertNotIn("private diagnostic", json.dumps(report))

    def test_cleanup_failure_preserves_completed_and_failed_attempts(self):
        @contextmanager
        def session(_):
            try:
                yield lambda name, *_: dict(quality_ok=name != failed)
            finally:
                self.now += 6
                raise OSError("private diagnostic")

        for failed in (None, "a"):
            with self.subTest(failed=failed):
                report = dispatch(SPEC, session)
                self.assertFalse(report["quality_ok"])
                self.assertEqual(report["series"], dict(startup_seconds=0., cleanup_seconds=6.,
                                                         failure="cleanup_failed", error_type="OSError"))
                self.assertTrue(report["tasks"][0]["quality_ok"])
                self.assertEqual(report["failed_attempts"], int(bool(failed)))
                self.assertEqual(report["failed_tasks"], ["a", "b"] if failed else [])
                if failed:
                    self.assertEqual(report["tasks"][1]["attempts"][0]["failure"], "quality_failed")
                self.assertNotIn("private diagnostic", json.dumps(report))

    def test_external_interruption_survives_session_suppression(self):
        def interrupt(*_):
            raise KeyboardInterrupt()

        @contextmanager
        def suppress(_):
            try:
                yield interrupt
            except KeyboardInterrupt:
                pass

        for factory in (suppress, lambda _: nullcontext(interrupt)):
            with self.assertRaises(KeyboardInterrupt):
                dispatch(SPEC, factory)
