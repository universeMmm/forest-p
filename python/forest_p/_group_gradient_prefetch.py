"""A single bounded grouped-gradient read on a distinct Store connection."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from math import isfinite


SLOW_SECONDS = .012
FAST_SECONDS = .007
CONFIRMATIONS = 2


class GroupGradientPrefetch:
    def __init__(self, store, rank, chunk_limit):
        self.store = store
        self.rank = rank
        self.chunk_limit = chunk_limit
        self.enabled = False
        self.failed = False
        self.slow = self.fast = 0
        self.reader = self.executor = None

    def observe(self, seconds):
        """Update readiness only after the caller committed the collective."""
        if self.failed:
            return
        valid = seconds is not None and isfinite(seconds)
        if self.enabled:
            self.fast = self.fast + 1 if not valid or seconds <= FAST_SECONDS else 0
            if self.fast >= CONFIRMATIONS:
                self.enabled = False
                self.slow = self.fast = 0
                self.close()
        else:
            self.slow = self.slow + 1 if valid and seconds >= SLOW_SECONDS else 0
            if self.slow >= CONFIRMATIONS:
                self.enabled = True
                self.slow = self.fast = 0

    def start(self, receive, key, clock):
        if not self.enabled or self.failed:
            return None
        try:
            if self.executor is None:
                timeout = min(self.store.timeout, timedelta(seconds=1))
                if timeout <= timedelta():
                    self.failed = True
                    return None
                self.reader = self.store.clone()
                self.reader.set_timeout(timeout)
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forest-group-gradient")
            return self.executor.submit(
                receive, self.reader, key, batch_gradient_chunks=self.chunk_limit, gradient_clock=clock,
                strict_gradient_bound=True)
        except (AttributeError, MemoryError, NotImplementedError, OSError, RuntimeError, TypeError):
            self.fail()
            return None

    def finish(self, future, clock):
        try:
            frame = future.result()
        except Exception:
            clock.clear()
            self.fail()
            return None
        return frame

    def fail(self):
        self.failed = True
        self.enabled = False
        self.close()

    def close(self):
        executor = self.executor
        self.reader = self.executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
