"""Choose a joint RAW or FEW2 grant using acknowledged two-peer observations."""

from dataclasses import dataclass, replace


RAW = "raw"
FEW2 = "few2"
_COOLDOWN_STEPS = 4
_LEASE_STEPS = 3
_MAX_REFERENCE_AGE = 10
_MAX_SECONDS = 86_400
_MIN_BODY_SAVING = .05
_SLOW_RAW_RATE = 256 << 20
_FAST_LINK_RATIO = .72
_BOTH_LANES = 3


@dataclass(frozen=True, slots=True)
class Sample:
    """Both validated gradient frames and the root's clocks for the same update.

    The caller verifies sender and receiver identity and ordinary application
    ACKs before constructing this observation. Publication includes encoding.
    The receive and ACK clocks use the same start on the root.
    """

    phase: int
    mode: str
    wire_bytes: tuple[int, int]
    publish_s: tuple[float, float]
    encode_s: tuple[float, float]
    decode_s: tuple[float, float]
    root_s: float
    ack_s: float
    context: tuple | str | None = None
    max_compute_s: float | None = None
    local_ready_s: float | None = None
    mask: int | None = None


def _seconds(value):
    return type(value) in (int, float) and 0 <= value <= _MAX_SECONDS


def _valid(sample, phase, mask, raw_bytes):
    mode = FEW2 if mask else RAW
    if (type(sample) is not Sample or type(sample.phase) is not int or sample.phase != phase
            or sample.mode != mode or type(sample.context) not in (tuple, str, type(None))
            or not _seconds(sample.root_s) or not _seconds(sample.ack_s)
            or not 0 < sample.root_s <= sample.ack_s):
        return False
    observed_mask = (_BOTH_LANES if sample.mode == FEW2 else 0) if sample.mask is None else sample.mask
    if type(observed_mask) is not int or observed_mask != mask:
        return False
    for optional in (sample.max_compute_s, sample.local_ready_s):
        if optional is not None and (not _seconds(optional) or not 0 < optional <= sample.root_s):
            return False
    vectors = sample.wire_bytes, sample.publish_s, sample.encode_s, sample.decode_s
    if any(type(vector) is not tuple or len(vector) != 2 for vector in vectors):
        return False
    for index, (wire, publish, encode, decode) in enumerate(zip(*vectors, strict=True)):
        if (type(wire) is not int or not _seconds(publish) or publish <= 0
                or not _seconds(encode) or not _seconds(decode)):
            return False
        if not mask & (1 << index):
            if wire != raw_bytes or encode or decode:
                return False
        elif not (raw_bytes * 3 // 4 <= wire <= raw_bytes + 1024 and 0 < encode <= publish and decode > 0):
            return False
    return True


def _comparable(a, b):
    if a.context != b.context:
        return False
    for x, y in ((a.max_compute_s, b.max_compute_s), (a.local_ready_s, b.local_ready_s)):
        if (x is None) != (y is None):
            return False
        if x is not None and abs(x - y) > max(.025, .25 * max(x, y)):
            return False
    return True


def _stable_raw_receive(a, b):
    return _comparable(a, b) and max(a.root_s, b.root_s) <= 1.25 * min(a.root_s, b.root_s)


def _stable_raw(a, b):
    return _stable_raw_receive(a, b) and max(a.ack_s, b.ack_s) <= 1.30 * min(a.ack_s, b.ack_s)


def _slow_raw(sample, mask=_BOTH_LANES):
    # The sender clocks include shared queue waits. Do not add those clocks
    # together or infer a solo link rate from either one.
    floor = mask.bit_count() * sample.wire_bytes[0] / _SLOW_RAW_RATE
    compute = max(sample.max_compute_s or 0., sample.local_ready_s or 0.)
    return sample.root_s - compute >= floor and max(sample.publish_s) >= floor / 2


def _stable_raw_publish(before, after, floor=0.):
    return all(min(earlier, current) >= floor and max(earlier, current) <= 1.25 * min(earlier, current)
               for earlier, current in zip(before.publish_s, after.publish_s, strict=True))


def _shared_slow_raw(sample):
    return _slow_raw(sample) and min(sample.publish_s) >= sample.wire_bytes[0] / _SLOW_RAW_RATE


def _faster_raw_ack_tail(before, raw):
    """Recognize a faster application tail with independently stable RAW senders."""
    ack_gain = before.ack_s - raw.ack_s
    receive_gain = max(0., before.root_s - raw.root_s)
    if (before.ack_s <= 1.30 * raw.ack_s or receive_gain > .25 * ack_gain
            or not _stable_raw_receive(before, raw) or not _slow_raw(raw)):
        return False
    lane_floor = raw.wire_bytes[0] / _SLOW_RAW_RATE
    return _stable_raw_publish(before, raw, lane_floor)


def _isolated_slow_lane(sample):
    # A long sender clock alone could be shared queueing. Require a genuinely
    # cheap peer and a root wait beyond what the compute clocks can explain.
    left, right = sample.publish_s
    slow = 0 if left >= right else 1
    fast_s, slow_s = sample.publish_s[1 - slow], sample.publish_s[slow]
    floor = sample.wire_bytes[slow] / _SLOW_RAW_RATE
    if fast_s <= .5 * floor and slow_s >= max(floor, 4 * fast_s) and _slow_raw(sample, 1 << slow):
        return 1 << slow
    return _BOTH_LANES


def _payoff(reference, wide, phase):
    if not reference or wide is None or phase - wide.phase > _MAX_REFERENCE_AGE:
        return "missing_reference"
    if any(phase - raw.phase > _MAX_REFERENCE_AGE for raw in reference):
        return "missing_reference"
    if sum(wide.wire_bytes) > (1 - _MIN_BODY_SAVING) * sum(reference[0].wire_bytes):
        return "insufficient_reduction"
    for raw in reference:
        if not _comparable(raw, wide):
            return "work_changed"
        # Avoid crediting a faster local preparation interval as a codec gain.
        local_gain = max(0., (raw.local_ready_s or 0.) - (wide.local_ready_s or 0.))
        if wide.root_s + local_gain > raw.root_s - max(.020, .03 * raw.root_s):
            return "no_receive_gain"
        if wide.ack_s + local_gain > raw.ack_s - max(.015, .02 * raw.ack_s):
            return "no_ack_gain"
    return "gain"


@dataclass(frozen=True, slots=True)
class OnlinePolicy:
    """Stage one group-wide mode for the next update without mutating history."""

    raw_bytes: int
    phase: int = -1
    reason: str = "initial_raw"
    _state: str = "search"
    _context: tuple | str | None = None
    _raw: Sample | None = None
    _reference: tuple[Sample, ...] = ()
    _wide: Sample | None = None
    _until: int = -1
    _retry_after: int = -1
    per_peer: bool = False
    _mask: int = _BOTH_LANES
    _previous_mask: int = 0

    def __post_init__(self):
        size = self.raw_bytes
        if type(size) is not int or not (64 << 20) < size <= (128 << 20) or size % 4:
            raise ValueError("Unsupported joint FEW2 frame size")

    @property
    def mode(self):
        return FEW2 if self._state in ("trial", "lease") else RAW

    @property
    def grant_mask(self):
        return self._mask if self.mode == FEW2 else 0

    def _reset(self, reason, *, raw=None, cooldown=_COOLDOWN_STEPS):
        return replace(self, _state="search", reason=reason, _raw=raw, _reference=(), _wide=None,
                       _until=-1, _retry_after=max(self._retry_after, self.phase + cooldown))

    def recheck_fast_receive(self, root_s, wire_bytes):
        """Request a new RAW sample when coded receive is much faster than the retained RAW baseline."""
        if self.mode == FEW2 and self._reference and wire_bytes > 0:
            equivalent_raw = root_s * (2 * self.raw_bytes / wire_bytes)
            if equivalent_raw < _FAST_LINK_RATIO * min(raw.root_s for raw in self._reference):
                return self._reset("fast_link_raw_recheck", cooldown=1)
        return self

    def recheck_fast_raw(self, root_s):
        """Cancel a staged grant when both complete RAW bodies already arrive quickly."""
        if self.mode == FEW2 and self._reference and _seconds(root_s) and root_s > 0:
            previous = min(raw.root_s for raw in self._reference)
            # Require the entire interval to be fast, including any compute wait.
            # Using a residual here could mistake a slower worker for a faster link.
            floor = self._mask.bit_count() * self.raw_bytes / _SLOW_RAW_RATE
            if root_s < min(floor, _FAST_LINK_RATIO * previous):
                return self._reset("fast_raw_grant_skipped", cooldown=1)
        return self

    def advance(self, phase, sample=None, *, eligible=True, context=None):
        """Use the observation from phase−1 to grant phase+1, after this phase ACKs."""
        if type(phase) is not int or phase != self.phase + 1:
            raise ValueError("Out of order joint FEW2 decision")
        if type(context) not in (tuple, str, type(None)):
            raise ValueError("Invalid joint FEW2 workload context")
        state = replace(self, phase=phase, _previous_mask=self.grant_mask, _context=context)
        if eligible is not True:
            return state._reset("ineligible", cooldown=1)
        if context is not None and self._context is not None and context != self._context:
            return state._reset("context_changed", cooldown=1)
        valid = (_valid(sample, phase - 1, self._previous_mask, self.raw_bytes)
                 and (context is None or sample.context == context))
        if not valid:
            if self._state == "search":
                return replace(state, _raw=None, reason="collect_raw")
            return state._reset("missing_receipt")
        raw = sample if sample.mode == RAW else None

        if self._state == "search":
            if raw is None:
                return replace(state, _raw=None, reason="collect_raw")
            before = self._raw
            vote = _isolated_slow_lane(raw) if self.per_peer else _BOTH_LANES
            if phase >= self._retry_after and before is not None and before.phase + 1 == raw.phase:
                mask = vote if vote != _BOTH_LANES and _isolated_slow_lane(before) == vote else _BOTH_LANES
                stable = (_stable_raw(before, raw)
                          or mask == _BOTH_LANES and _faster_raw_ack_tail(before, raw))
                if stable and _slow_raw(before, mask) and _slow_raw(raw, mask):
                    return replace(state, _state="trial", reason="trial_granted", _raw=None,
                                   _reference=(before, raw), _mask=mask)
            return replace(state, _raw=raw, reason="collect_raw" if _slow_raw(raw, vote) else "raw_fast")

        if raw is not None and self._mask != _BOTH_LANES and _isolated_slow_lane(raw) != self._mask:
            return state._reset("raw_lane_changed", raw=raw, cooldown=1)

        if self._state == "trial":
            # A compressed update must be followed by a RAW bridge. Its own
            # acknowledged receipt is not available to this decision yet.
            previous = self._reference[-1]
            if _stable_raw(previous, raw):
                return replace(state, _state="await_trial", reason="await_trial_receipt",
                               _reference=(previous, raw))
            if self._mask == _BOTH_LANES and _faster_raw_ack_tail(previous, raw):
                return replace(state, _state="await_trial", reason="await_trial_after_ack_tail_change",
                               _reference=(raw,))
            return state._reset("raw_baseline_shifted", raw=raw)

        if self._state in ("await_trial", "lease", "review"):
            candidate = sample if raw is None else self._wide
            reference = self._reference
            if raw is not None and not _stable_raw(reference[-1], raw):
                return state._reset("raw_baseline_shifted", raw=raw)
            outcome = _payoff((*reference, raw) if raw is not None else reference, candidate, phase)
            if outcome == "work_changed" and self._state == "await_trial":
                # Both RAW comparisons must come from the new placement. Do not
                # issue a grant from the probe or a single replacement receipt.
                if self._mask == _BOTH_LANES:
                    comparable = tuple(raw for raw in reference if _comparable(raw, candidate))
                    if comparable:
                        outcome = _payoff(comparable, candidate, phase)
                        if outcome != "gain":
                            return state._reset(outcome)
                return replace(state, _state="collect_post_trial_raw", reason="await_post_trial_raw_pair",
                               _reference=(), _wide=candidate)
            if outcome != "gain":
                return state._reset(outcome, raw=raw)
            if self._state == "await_trial":
                return replace(state, _state="confirm_trial", reason="await_raw_recheck", _wide=candidate)
            if self._state == "review":
                return replace(state, _state="confirm_trial", reason="await_renewal_recheck", _wide=candidate)
            if phase >= self._until:
                return replace(state, _state="review", reason="lease_raw_review", _wide=candidate,
                               _reference=(raw,) if raw is not None else reference)
            return replace(state, reason="lease_continued", _wide=candidate,
                           _reference=(raw,) if raw is not None else reference)

        if self._state == "collect_post_trial_raw":
            if self._mask == _BOTH_LANES and not _shared_slow_raw(raw):
                return state._reset("raw_recheck_rejected", raw=raw)
            outcome = _payoff((raw,), self._wide, phase)
            if outcome != "gain":
                return state._reset(outcome, raw=raw)
            return replace(state, _state="confirm_post_trial_raw", reason="await_second_post_trial_raw", _reference=(raw,))

        reference = self._reference
        if (self._state == "confirm_post_trial_raw" and self._mask == _BOTH_LANES
                and not (_shared_slow_raw(raw) and _stable_raw_publish(reference[-1], raw))):
            return state._reset("raw_recheck_rejected", raw=raw)
        if not _stable_raw(reference[-1], raw) or not _slow_raw(raw, self._mask):
            return state._reset("raw_recheck_rejected", raw=raw)
        outcome = _payoff((*reference, raw), self._wide, phase)
        if outcome != "gain":
            return state._reset(outcome, raw=raw)
        return replace(state, _state="lease", reason="lease_granted", _reference=(raw,),
                       _until=phase + _LEASE_STEPS)
