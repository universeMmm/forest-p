"""Read one block-weight window while the caller decodes the current one."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter


MAX_WINDOW_CHUNKS = 8
_NO_WORKER = (MemoryError, OSError, RuntimeError)


class GroupWeightPrefetch:
    def __init__(self, store):
        self.store = store
        self.executor = self.pending = None
        self.failed = False

    def _read(self, keys):
        started = perf_counter()
        values = self.store.multi_get(keys) if len(keys) > 1 else [self.store.get(keys[0])]
        return values, perf_counter() - started

    def start(self, keys):
        if self.failed:
            return
        if self.pending is not None or not 1 <= len(keys) <= MAX_WINDOW_CHUNKS:
            raise ValueError("Invalid grouped weight prefetch window")
        try:
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forest-group-weight")
            self.pending = self.executor.submit(self._read, keys)
        except _NO_WORKER:
            self.failed = True
            self.close()

    def take(self):
        future, self.pending = self.pending, None
        if future is not None:
            try:
                return future.result()
            except NotImplementedError:
                self.failed = True
                self.close()
        return None

    def drain(self):
        future, self.pending = self.pending, None
        if future is not None and not future.cancel():
            with suppress(Exception):
                future.result()

    def close(self):
        self.drain()
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.executor = None
