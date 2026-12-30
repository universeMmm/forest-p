"""Count gradient and weight Store values without importing a specific model."""
from collections import Counter
import re
import time


class PayloadMeter:
    """Count actual Store gradient uploads and weight downloads per sender, including value framing."""
    gradients = re.compile(r"/(?:rank|host)\d+(?:/\d+)?$")
    weights = re.compile(r"/result(?:/(\d+))?$")

    def __init__(self, store, *, time_values=False):
        self.store = store
        self.bytes = Counter()
        self.time_values = time_values
        self.seconds = Counter()
        self.result_key = None
        self.weight_read = None

    def begin_step(self, result_key):
        self.bytes.clear()
        self.seconds.clear()
        self.result_key = result_key
        self.weight_read = None

    def __getattr__(self, name):
        return getattr(self.store, name)

    def set(self, key, data):
        if self.gradients.search(key):
            self.bytes["gradient_upload"] += len(data)
            if self.time_values:
                started = time.perf_counter()
                result = self.store.set(key, data)
                self.seconds["gradient_upload"] += time.perf_counter() - started
                return result
        return self.store.set(key, data)

    def _published_chunk(self, key):
        match = self.weights.search(key)
        if (match and match[1] is not None and self.weight_read is not None
                and self.weight_read["framing"] == "chunked" and key.rsplit("/", 1)[0] == self.result_key):
            return int(match[1])
        return None

    def _record_read(self, key, data, index, get_seconds=None):
        if index is not None:
            self.weight_read["chunks"].append(dict(index=index, value_bytes=len(data), get_seconds=get_seconds))
        elif key == self.result_key:
            # _put publishes every chunk before this manifest. Waiting for this key can include model computation.
            if data[:1] == b"C" and len(data) == 9:
                self.weight_read = dict(framing="chunked", manifest_or_inline_bytes=len(data),
                                        expected_chunks=int.from_bytes(data[1:], "little"), chunks=[], requests=[])
            elif data[:1] == b"I" and len(data) > 5 + int.from_bytes(data[1:5], "little"):
                # The cold allocator may use this result key for a metadata-only inline control message.
                self.weight_read = dict(framing="inline", manifest_or_inline_bytes=len(data), expected_chunks=0,
                                        chunks=[], requests=[])
        if self.weights.search(key):
            self.bytes["weights_download"] += len(data)

    def get(self, key):
        index = self._published_chunk(key)
        timed = self.time_values and self.weights.search(key)
        started = time.perf_counter() if index is not None or timed else None
        data = self.store.get(key)
        elapsed = time.perf_counter() - started if started is not None else None
        if timed:
            self.seconds["weights_download"] += elapsed
        self._record_read(key, data, index, elapsed)
        if index is not None:
            self.weight_read["requests"].append(dict(kind="get", indices=[index], seconds=elapsed))
        return data

    def multi_get(self, keys):
        keys = list(keys)
        indices = [self._published_chunk(key) for key in keys]
        measured = [index for index in indices if index is not None]
        timed = self.time_values and keys and all(self.weights.search(key) for key in keys)
        started = time.perf_counter() if measured or timed else None
        values = self.store.multi_get(keys)
        elapsed = time.perf_counter() - started if started is not None else None
        if timed:
            self.seconds["weights_download"] += elapsed
        # Preserve the Store reply even for unexpected cardinality. The transport owns validation.
        for key, data, index in zip(keys, values, indices):
            self._record_read(key, data, index)
        if measured and len(values) == len(keys):
            self.weight_read["requests"].append(dict(kind="multi_get", indices=measured, seconds=elapsed))
        return values
