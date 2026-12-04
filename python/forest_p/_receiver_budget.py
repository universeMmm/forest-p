"""Private two-group estimator for overlapped exact-gradient reads."""

from dataclasses import dataclass
from math import inf


MIN_BODY_S = .012
MIN_EXPOSED_S = .002
MIN_OVERLAP_S = .001
MAX_DISAGREEMENT = 2.
MAX_HANDOFF_S = .010


@dataclass(frozen=True)
class Read:
    phase: int
    payload_bytes: int
    chunks: int
    caps: tuple[int, ...]
    rank_compute_s: tuple[float, ...]
    body_started_s: float
    body_ended_s: float
    root_group_ready_s: float
    mode: str = "raw-fp32"
    complete: bool = True
    early_posted: bool = True
    used_prefetch: bool = True
    sender_slow: bool = False
    manifest_requested_s: float | None = None
    wire_bytes: int | None = None


@dataclass(frozen=True)
class _Sample:
    phase: int
    caps: tuple[int, ...]
    chunks: int
    mode: str
    wire_bytes: int
    body_s: float
    after_ready_s: float
    exposed_s: float
    overlap_possible: bool
    delay_s: float

    @property
    def exposed(self):
        return self.exposed_s >= MIN_EXPOSED_S and self.delay_s >= MIN_EXPOSED_S


def _stamp(value):
    return type(value) in (int, float) and 0 <= value < inf


def _compatible(before, after):
    return max(before, after) <= MAX_DISAGREEMENT * min(before, after)


class ReceiverBudget:
    """Learn from committed receiver observations for one fixed raw payload."""

    def __init__(self, groups, payload_bytes):
        self.groups = tuple(tuple(group) for group in groups)
        ranks = [rank for group in self.groups for rank in group]
        if (len(self.groups) != 2 or not all(self.groups) or ranks[0] != 0
                or any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(len(ranks)))
                or type(payload_bytes) is not int or not 0 < payload_bytes or payload_bytes % 4):
            raise ValueError("Expected two groups, a root in group zero, and an aligned raw payload")
        self.payload_bytes = payload_bytes
        self._phase = -1
        self._sample = None
        self._delay_s = self._qualified_body_s = 0.

    def _sample_read(self, read):
        n = sum(map(len, self.groups))
        expected_wire = read.payload_bytes if read.wire_bytes is None else read.wire_bytes
        raw = read.mode == "raw-fp32" and expected_wire == self.payload_bytes
        exact = (read.mode == "exact-exponent-zstd" and type(expected_wire) is int
                 and 0 < expected_wire < self.payload_bytes)
        if (not (raw or exact) or read.complete is not True or read.early_posted is not True
                or read.used_prefetch is not True or read.sender_slow is not False
                or type(read.payload_bytes) is not int or read.payload_bytes != self.payload_bytes
                or type(read.chunks) is not int or read.chunks < 2
                or type(read.caps) is not tuple or len(read.caps) != n
                or any(type(cap) is not int or cap < 1 for cap in read.caps)
                or type(read.rank_compute_s) is not tuple or len(read.rank_compute_s) != n
                or any(not _stamp(value) or not 0 < value <= 86_400 for value in read.rank_compute_s)
                or not all(_stamp(value) for value in (read.body_started_s, read.body_ended_s, read.root_group_ready_s))):
            return None
        start, end, ready = read.body_started_s, read.body_ended_s, read.root_group_ready_s
        body_s = end - start
        if not MIN_BODY_S <= body_s <= 86_400:
            return None
        local_s, remote_s = (max(read.rank_compute_s[rank] for rank in group) for group in self.groups)
        after_ready = end - ready
        exposed = max(0., end - max(start, ready))
        overlap = max(0., min(ready, end) - start)
        request = read.manifest_requested_s
        # A real background request already waiting on the manifest can
        # advance if remote preparation ends earlier. A synchronous read
        # issued after the local group was ready does not supply this proof.
        at_boundary = (_stamp(request) and request <= ready - MIN_OVERLAP_S
                       and 0 <= start - ready <= min(MAX_HANDOFF_S, .2 * body_s))
        delay = min(body_s, max(0., after_ready + local_s - remote_s))
        return _Sample(read.phase, read.caps, read.chunks, read.mode, expected_wire, body_s, after_ready, exposed,
                       overlap >= MIN_OVERLAP_S or at_boundary, delay)

    def _reset(self, sample=None):
        self._sample = sample if sample is not None and sample.exposed else None
        self._delay_s = self._qualified_body_s = 0.

    @property
    def has_sample(self):
        return self._sample is not None

    def observe(self, read, *, committed):
        """Call at exchange completion, including failed exchanges to drop the estimate."""
        if type(read) is not Read or type(read.phase) is not int or read.phase <= self._phase:
            self._reset()
            return 0.
        self._phase = read.phase
        sample = self._sample_read(read) if committed is True else None
        previous = self._sample
        if (sample is None or previous is None or sample.phase != previous.phase + 1
                or sample.caps != previous.caps or sample.chunks != previous.chunks
                or sample.mode != previous.mode or max(sample.wire_bytes, previous.wire_bytes) > 1.05 * min(
                    sample.wire_bytes, previous.wire_bytes)
                or not _compatible(previous.body_s, sample.body_s)):
            self._reset(sample)
            return 0.

        if self._delay_s and _compatible(self._qualified_body_s, sample.body_s):
            if sample.after_ready_s <= 0.:
                self._delay_s = min(self._delay_s, sample.body_s)
                self._sample = sample
                return self._delay_s
            if sample.exposed and _compatible(self._delay_s, sample.delay_s):
                self._delay_s = min(self._delay_s, sample.delay_s)
                self._sample = sample
                return self._delay_s
        elif (not self._delay_s and previous.exposed and sample.exposed
              and (previous.overlap_possible or sample.overlap_possible)
              and _compatible(previous.delay_s, sample.delay_s)):
            self._delay_s = min(previous.delay_s, sample.delay_s)
            self._qualified_body_s = min(previous.body_s, sample.body_s)
            self._sample = sample
            return self._delay_s

        self._reset(sample)
        return 0.
