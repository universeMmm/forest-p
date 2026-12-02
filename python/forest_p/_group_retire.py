"""Retirement of one generation of grouped numeric Store frames."""


def delete_frames(store, frames):
    """Try every key and retry failures once, then report the first failure."""
    error = None
    retry = []
    for key, count in frames:
        for index in range(count + 1):
            value_key = key if index == count else f"{key}/{index}"
            try:
                store.delete_key(value_key)
            except Exception as exc:
                if error is None:
                    error = exc
                retry.append(value_key)
    for key in retry:
        try:
            store.delete_key(key)
        except Exception:
            pass
    if error is not None:
        raise error


class BodyRetirement:
    def __init__(self, store, max_gradient_chunks):
        self.store = store
        self.max_gradient_chunks = max_gradient_chunks
        self.pending = None

    def accepts(self, ranks, counts):
        return (isinstance(counts, (list, tuple)) and len(ranks) == len(counts)
                and all(type(count) is int and 0 <= count <= self.max_gradient_chunks for count in counts))

    def remember(self, phase, base, ranks, counts, result_count):
        if self.pending is not None:
            raise RuntimeError("Previous hybrid numeric frames have not been retired")
        if not self.accepts(ranks, counts) or type(result_count) is not int or result_count < 0:
            raise ValueError("Invalid hybrid numeric frame counts")
        frames = tuple((f"{base}/host{rank}", count) for rank, count in zip(ranks, counts))
        self.pending = (phase, (*frames, (f"{base}/result", result_count)))

    def acknowledge(self, phase):
        expected = self.pending[0] if self.pending is not None else None
        if phase != expected:
            raise ValueError("Unexpected hybrid numeric frame retirement receipt")
        self.pending = None

    def retire(self):
        if self.pending is None:
            return None
        phase, frames = self.pending
        delete_frames(self.store, frames)
        self.pending = None
        return phase
