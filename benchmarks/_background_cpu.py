"""Bounded in-process CPU competition for single-host benchmarks."""

from contextlib import contextmanager
import hashlib
import os
from threading import Condition, Thread
import time


# A single update above 2047 bytes lets hashlib release the GIL. Reuse the
# same buffer and check the deadline between hashes, including during startup.
_PAYLOAD = bytes(128 * 1024)


class _Load:
    def __init__(self, workers, limit):
        self._gate = Condition()
        self._counts = [0] * workers
        self._cpu = [0.] * workers
        self._expired = self._stopped = False
        self._error = None
        self._start = time.perf_counter()
        self._deadline = self._start + limit

    def _running(self):
        # Called under the condition lock. Workers enforce the limit even
        # when the benchmark never requests a snapshot.
        if not self._stopped and time.perf_counter() >= self._deadline:
            self._expired = self._stopped = True
            self._gate.notify_all()
        return not self._stopped

    def _worker(self, index):
        try:
            start = time.thread_time()
            completed = 0
            while True:
                with self._gate:
                    self._counts[index] = completed
                    self._cpu[index] = time.thread_time() - start
                    if completed == 1:
                        self._gate.notify_all()
                    if not self._running():
                        return
                hashlib.sha256(_PAYLOAD).digest()
                completed += 1
        except BaseException as exc:
            with self._gate:
                self._error = exc
                self._stopped = True
                self._gate.notify_all()

    def _check_error(self):
        if self._error is not None:
            raise RuntimeError("Background CPU worker failed") from self._error

    def _ready(self):
        with self._gate:
            while self._running():
                if all(self._counts):
                    return
                self._gate.wait(self._deadline - time.perf_counter())
            self._check_error()
            raise TimeoutError("CPU competition expired before all workers were ready")

    def _stop(self):
        with self._gate:
            self._running()
            self._stopped = True
            self._gate.notify_all()

    def snapshot(self):
        """Cumulative completed hashes and thread CPU seconds as of the last block."""
        with self._gate:
            self._check_error()
            self._running()
            return dict(workers=len(self._counts), elapsed_s=time.perf_counter() - self._start,
                        cpu_s=sum(self._cpu), completed=self._counts.copy(), expired=self._expired)


@contextmanager
def cpu_competition(workers=6, limit_seconds=180):
    """Start all workers, yield a load with snapshot(), then stop and join them.

    The wall-time limit includes startup. Stop is cooperative at hash boundaries.
    An expired snapshot means the load did not cover the entire measurement.
    """
    cap = min(6, (os.cpu_count() or 0) * 3 // 5)
    if type(workers) is not int or not 1 <= workers <= cap:
        raise ValueError("Use at least one worker, at most six and at most 60% of logical CPUs")
    if type(limit_seconds) not in (int, float) or not 0 < limit_seconds <= 180:
        raise ValueError("limit_seconds must be positive and at most 180")
    load = _Load(workers, limit_seconds)
    threads = [Thread(target=load._worker, args=(i,), name=f"cpu-competition-{i}")
               for i in range(workers)]
    try:
        for thread in threads:
            thread.start()
        load._ready()
        yield load
    finally:
        load._stop()
        for thread in threads:
            if thread.ident is not None:
                thread.join()
    load._check_error()
