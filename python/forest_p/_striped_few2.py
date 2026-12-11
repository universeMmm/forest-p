"""Receive two authorized FEW2 frames with one queued stripe per peer."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from queue import Empty, Queue
from threading import Event

from . import _wide_gradient as wide


class _Inbox:
    def __init__(self, lane, stopped):
        self.buffer, stripe = lane
        self.stopped = stopped
        self.free, self.ready = Queue(maxsize=1), Queue()
        self.free.put_nowait(stripe)

    def push(self, offset, block):
        while not self.stopped.is_set():
            try:
                stripe = self.free.get(timeout=.02)
            except Empty:
                continue
            stripe[:len(block)] = block
            self.ready.put_nowait((offset, stripe, len(block)))
            return


class StripedPair:
    """Reuse two connections and keep each FP32 addition on the caller's thread."""

    def __init__(self, store):
        first, second = store.clone(), store.clone()
        if first is store or second is store or first is second:
            raise ValueError("Striped FEW2 requires independent Store connections")
        self._stores = first, second
        self._lanes = tuple((memoryview(bytearray(wide.BLOCK_BYTES)), bytearray(wide.BLOCK_BYTES))
                            for _ in self._stores)
        with ExitStack() as cleanup:
            self._digests = tuple(wide.DigestLookahead() for _ in self._stores)
            for digest in self._digests:
                cleanup.callback(digest.close)
            self._workers = cleanup.enter_context(ThreadPoolExecutor(max_workers=2, thread_name_prefix="forest-p-few2-read"))
            self._cleanup = cleanup.pop_all()

    def close(self):
        self._cleanup.close()

    def receive(self, keys, descriptors, accumulator, codec, **options):
        stopped = Event()
        inboxes = tuple(_Inbox(lane, stopped) for lane in self._lanes)
        futures = []

        def read(store, key, descriptor, inbox, digest):
            try:
                return wide.receive(store, key, descriptor, accumulator, codec, version=2, authorized=True,
                                    lookahead=digest, block_sink=inbox, **options)
            finally:
                inbox.ready.put_nowait(None)

        try:
            for args in zip(self._stores, keys, descriptors, inboxes, self._digests, strict=True):
                futures.append(self._workers.submit(read, *args))
            failure = self._accumulate(inboxes, accumulator, options["raw_bytes"])
        finally:
            stopped.set()
            if futures:
                wait(futures)

        results = [future.result() for future in futures]
        if failure is not None:
            rank, cause = failure
            header, _, count, _ = results[rank]
            if "error" not in header:
                results[rank] = {"error": f"rank 0 could not read early wide gradient: {cause}"}, 0, count, None
        return results

    @staticmethod
    def _accumulate(inboxes, accumulator, raw_bytes):
        for offset in range(0, raw_bytes, wide.BLOCK_BYTES):
            expected = min(wide.BLOCK_BYTES, raw_bytes - offset)
            for index, inbox in enumerate(inboxes):
                stripe = inbox.ready.get()
                if stripe is None:
                    return index, ValueError("A verified FEW2 frame ended before its next stripe")
                start, storage, size = stripe
                try:
                    if start != offset or size != expected:
                        raise ValueError("FEW2 stripe does not match the paired FP32 range")
                    accumulator.add_wide_block(start // 4, size // 4, buffer=memoryview(storage)[:size])
                except (MemoryError, OSError, OverflowError, RecursionError, RuntimeError, ValueError) as exc:
                    return index, exc
                finally:
                    inbox.free.put_nowait(storage)
        return None
