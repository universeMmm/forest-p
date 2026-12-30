"""Exercise one short-lived hashing thread at a time, without training."""

import threading
import time
import unittest
from unittest.mock import patch

from benchmarks._background_cpu import cpu_competition


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        # Keep the tests deterministic on small CI hosts.
        count = patch("benchmarks._background_cpu.os.cpu_count", return_value=10)
        self.count = count.start()
        self.addCleanup(count.stop)
        self.threads = []
        self.fail_on_start = None

        def track(**kwargs):
            thread = threading.Thread(**kwargs)
            if len(self.threads) == self.fail_on_start:
                thread.start = self._fail_start
            self.threads.append(thread)
            return thread

        factory = patch("benchmarks._background_cpu.Thread", side_effect=track)
        factory.start()
        self.addCleanup(factory.stop)

    @staticmethod
    def _fail_start():
        raise RuntimeError("cannot start")

    def test_explicit_limits_fail_before_thread_creation(self):
        for count, workers in ((64, 7), (9, 6), (3, 2), (1, 1), (None, 1), (10, 0), (10, -1),
                               (10, True), (10, 1.), (10, "1")):
            with self.subTest(count=count, workers=workers), self.assertRaises(ValueError):
                self.count.return_value = count
                with cpu_competition(workers=workers):
                    self.fail("Invalid worker count accepted")
        for limit in (0, -1, 180.01, True, float("inf"), float("nan"), "1"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                with cpu_competition(workers=1, limit_seconds=limit):
                    self.fail("Invalid timeout accepted")
        self.assertEqual(self.threads, [])

    def test_ready_snapshot_is_independent_and_reports_work(self):
        with cpu_competition(workers=1, limit_seconds=1.) as load:
            before = load.snapshot()
            self.assertEqual(set(before), {"workers", "elapsed_s", "cpu_s", "completed", "expired"})
            self.assertEqual(before["workers"], 1)
            self.assertEqual(len(before["completed"]), 1)
            self.assertGreater(before["completed"][0], 0)
            original = before["completed"][0]
            before["completed"][0] = -1
            # Allow for platforms with a coarse per-thread CPU clock.
            until = time.perf_counter() + .2
            while True:
                time.sleep(.002)
                after = load.snapshot()
                if after["cpu_s"] > before["cpu_s"] or time.perf_counter() >= until:
                    break
            self.assertGreater(after["completed"][0], original)
            self.assertGreater(after["elapsed_s"], before["elapsed_s"])
            self.assertGreater(after["cpu_s"], before["cpu_s"])
            self.assertFalse(after["expired"])
        self.assertFalse(self.threads[0].is_alive())
        self.assertFalse(load.snapshot()["expired"])

    def test_stops_without_polling_or_leaving_context(self):
        with cpu_competition(1, .04) as load:
            thread, = self.threads
            thread.join(timeout=1.)
            self.assertFalse(thread.is_alive())
            snapshot = load.snapshot()
            self.assertTrue(snapshot["expired"])
            self.assertGreaterEqual(snapshot["elapsed_s"], .04)
        self.assertEqual(snapshot["completed"], load.snapshot()["completed"])
        self.assertEqual(snapshot["cpu_s"], load.snapshot()["cpu_s"])

    def test_caller_exception_stops_worker_and_propagates(self):
        with self.assertRaisesRegex(RuntimeError, "caller failed"):
            with cpu_competition(1, 1):
                raise RuntimeError("caller failed")
        self.assertFalse(self.threads[0].is_alive())

    def test_expiry_during_startup_never_yields_an_idle_load(self):
        with self.assertRaises(TimeoutError):
            with cpu_competition(1, 1.e-12):
                self.fail("Deadline passed before startup")
        self.assertFalse(self.threads[0].is_alive())

    def test_hash_failure_is_visible_and_leaves_no_workers(self):
        with patch("benchmarks._background_cpu.hashlib.sha256", side_effect=ValueError("hash error")):
            with self.assertRaisesRegex(RuntimeError, "worker failed") as error:
                with cpu_competition(1, 1):
                    self.fail("No worker succeeded")
        self.assertIsInstance(error.exception.__cause__, ValueError)
        self.assertFalse(self.threads[0].is_alive())

    def test_partial_thread_start_failure_joins_the_running_worker(self):
        # Use a real first worker and fail before starting the second one.
        self.fail_on_start = 1
        with self.assertRaisesRegex(RuntimeError, "cannot start"):
            with cpu_competition(2, .5):
                self.fail("Expected startup failure")
        self.assertFalse(any(thread.is_alive() for thread in self.threads))
