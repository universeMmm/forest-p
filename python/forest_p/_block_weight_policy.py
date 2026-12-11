"""Bounded admission for acknowledged blockwise weight downlink samples."""

from dataclasses import dataclass, replace
from math import ceil, inf, isfinite


RAW_REFRESH_STEPS = 8
_HARD_RAW_REFRESH_STEPS = 2 * RAW_REFRESH_STEPS
FRAME_ALLOWANCE = 256
_RETRY_STEPS = 4
_COST_MARGIN = 1.25
_MIN_GAIN_S = .010
_MIN_GAIN_RATIO = .03
_MAX_SECONDS = 86_400
_COLD_ENCODE_BPS = 1_200_000_000
_COLD_DECODE_BPS = 700_000_000
_HASH_BPS = 2_000_000_000
_RATE_CHANGE = 1.20


def supported_size(raw_bytes):
    return type(raw_bytes) is int and (64 << 20) < raw_bytes <= (128 << 20) and raw_bytes % 4 == 0


def _seconds(value):
    return type(value) in (int, float) and 0 < value <= _MAX_SECONDS


def _rate(size, elapsed):
    rate = size / elapsed
    return rate if isfinite(rate) else None


@dataclass(frozen=True, slots=True)
class RawReceipt:
    """A full RAW transfer already matched to the sender and application ACK."""

    phase: int
    raw_bytes: int
    read_bytes: int
    download_s: float


@dataclass(frozen=True, slots=True)
class DeltaReceipt:
    """A compressed transfer matched to the sender and application ACK."""

    phase: int
    raw_bytes: int
    wire_bytes: int
    download_s: float
    encode_s: float
    decode_s: float


@dataclass(frozen=True, slots=True)
class Pilot:
    """Measured encoding of one selected block, including its record header."""

    raw_bytes: int
    wire_bytes: int
    encode_s: float


@dataclass(frozen=True, slots=True)
class Decision:
    action: str
    reason: str
    raw_bytes: int
    rate_Bps: float | None = None
    decode_s: float | None = None


def _same_frame(sample, phase, size):
    return (type(sample.phase) is int and sample.phase == phase and phase >= 0
            and type(sample.raw_bytes) is int and sample.raw_bytes == size)


def _raw_rate(receipt, phase, size):
    if (type(receipt) is not RawReceipt or not _same_frame(receipt, phase, size)
            or type(receipt.read_bytes) is not int or not size <= receipt.read_bytes <= size + (1 << 20)
            or not _seconds(receipt.download_s)):
        return None
    return _rate(receipt.read_bytes, receipt.download_s)


def _delta_rate(receipt, phase, size):
    if (type(receipt) is not DeltaReceipt or not _same_frame(receipt, phase, size)
            or type(receipt.wire_bytes) is not int or not size // 4 < receipt.wire_bytes < size
            or not _seconds(receipt.download_s) or not _seconds(receipt.encode_s) or not _seconds(receipt.decode_s)):
        return None
    return _rate(receipt.wire_bytes, receipt.download_s)


def _profitable(size, rate, wire_bytes, encode_s, decode_s):
    raw_s = size / rate
    saved_s = (size - wire_bytes - FRAME_ALLOWANCE) / rate
    return saved_s > _COST_MARGIN * (encode_s + decode_s) + max(_MIN_GAIN_S, _MIN_GAIN_RATIO * raw_s)


def accept_pilot(decision, pilots, *, setup_s=0.):
    """Extrapolate two distinct blocks chosen by the caller before whole-frame encoding."""
    if decision.action != "pilot" or type(pilots) is not tuple or len(pilots) != 2:
        return False
    if any(type(probe) is not Pilot or type(probe.raw_bytes) is not int
           or not 0 < probe.raw_bytes <= (8 << 20) or probe.raw_bytes % 4
           or type(probe.wire_bytes) is not int or not probe.raw_bytes // 4 < probe.wire_bytes <= probe.raw_bytes + 4
           or not _seconds(probe.encode_s) for probe in pilots):
        return False
    size = decision.raw_bytes
    ratio = max(block.wire_bytes / block.raw_bytes for block in pilots)
    estimated_wire = ceil(ratio * size)
    # Charge the separately measured canonical digest once over the whole frame.
    estimated_encode = (max(block.encode_s / block.raw_bytes for block in pilots) + 1 / _HASH_BPS) * size + setup_s
    return _profitable(size, decision.rate_Bps, estimated_wire, estimated_encode, decision.decode_s)


def accept_actual(decision, wire_bytes, encode_s):
    """Gate final transmission using actual payload bytes and sender wall time."""
    size = decision.raw_bytes
    return (decision.action in ("pilot", "reuse")
            and type(wire_bytes) is int and size // 4 < wire_bytes < size
            and _seconds(encode_s)
            and _profitable(size, decision.rate_Bps, wire_bytes, encode_s, decision.decode_s))


@dataclass(frozen=True, slots=True)
class OnlinePolicy:
    """A RAW downlink receipt authorizes trials. Delta receipts price or veto them."""

    raw_bytes: int
    _raw: RawReceipt | None = None
    _delta: DeltaReceipt | None = None
    _rejected_phase: int = -1
    _rejected_rate: float | None = None
    _constructor_rate: float | None = None

    def __post_init__(self):
        if not supported_size(self.raw_bytes):
            raise ValueError("Unsupported large grouped weight size")

    def with_constructor_rate(self, rate):
        """Price the verified epoch -1 without treating it as a training RAW receipt."""
        if self._raw is not None or self._delta is not None or type(rate) not in (int, float) or not 0 < rate < inf:
            return self
        return replace(self, _constructor_rate=rate)

    def without_constructor_rate(self):
        return self if self._constructor_rate is None else replace(self, _constructor_rate=None)

    def observe(self, phase, *, raw=None, delta=None):
        """Record the immediately prior ACKed transfer; identity is matched by the caller."""
        self._check_phase(phase)
        previous = phase - 1
        size = self.raw_bytes
        last = max(self._raw.phase if self._raw else -1, self._delta.phase if self._delta else -1)
        if previous <= last:
            return self
        if delta is None and _raw_rate(raw, previous, size) is not None:
            return replace(self, _raw=raw, _constructor_rate=None)
        if raw is None and _delta_rate(delta, previous, size) is not None:
            return replace(self, _delta=delta)
        return self

    def decision(self, phase):
        self._check_phase(phase)
        size = self.raw_bytes
        raw, delta = self._raw, self._delta
        raw_phase = raw.phase if raw is not None else -1
        rate = _raw_rate(raw, raw_phase, size) if raw is not None else self._constructor_rate
        if rate is None or not 0 < phase - raw_phase < RAW_REFRESH_STEPS:
            return Decision("refresh_raw", "await_raw" if rate is None else "periodic_raw", size)
        rejected = self._rejected_phase
        if (phase <= rejected + _RETRY_STEPS and self._rejected_rate is not None
                and (raw_phase < rejected or rate * _RATE_CHANGE >= self._rejected_rate)):
            return Decision("skip", "cooldown", size, rate)

        recent_delta = delta is not None and 0 < phase - delta.phase < RAW_REFRESH_STEPS
        decode_s = delta.decode_s if recent_delta else size / _COLD_DECODE_BPS
        if recent_delta and delta.phase > rejected:
            if delta.phase == phase - 1 and delta.phase > raw_phase:
                observed = _delta_rate(delta, delta.phase, size)
                if (observed > rate * _RATE_CHANGE
                        and not _profitable(size, observed, delta.wire_bytes, delta.encode_s, decode_s)):
                    return Decision("refresh_raw", "faster_delta_download", size, rate, decode_s)
                if raw is None:
                    rate = max(rate, observed)
            if _profitable(size, rate, delta.wire_bytes, delta.encode_s, decode_s):
                return Decision("reuse", "confirmed_cost", size, rate, decode_s)
            return Decision("skip", "previous_cost", size, rate, decode_s)

        # One quarter of each block is literal and cannot contribute any savings.
        encode_s = size / _COLD_ENCODE_BPS
        if not _profitable(size, rate, size // 4, encode_s, decode_s):
            return Decision("skip", "too_fast", size, rate, decode_s)
        return Decision("pilot", "optimistic_gain", size, rate, decode_s)

    def unretained_fast_raw(self, phase, deltas):
        """Confirm both readers recently saw a faster link and paid more for the codec than it saved."""
        raw, size = self._raw, self.raw_bytes
        if (raw is None or not 1 < phase - raw.phase <= _HARD_RAW_REFRESH_STEPS
                or len(deltas) != 2):
            return False
        raw_rate = _raw_rate(raw, raw.phase, size)
        if raw_rate is None:
            return False
        for delta in deltas:
            rate = _delta_rate(delta, phase - 1, size)
            if rate is None or rate <= _RATE_CHANGE * raw_rate:
                return False
            if (size - delta.wire_bytes) / rate >= delta.encode_s + delta.decode_s:
                return False
        return True

    def defer_periodic_raw(self, phase, prior_delta, decision):
        """Continue an acknowledged exact chain for at most one extra refresh interval."""
        raw, latest = self._raw, self._delta
        if (decision.reason != "periodic_raw" or raw is None
                or phase - raw.phase >= _HARD_RAW_REFRESH_STEPS):
            return decision
        rejected = self._rejected_phase
        if (phase - 2 <= max(raw.phase, rejected)
                or self._rejected_rate is not None and phase <= rejected + _RETRY_STEPS):
            return decision
        size = self.raw_bytes
        rates = (_raw_rate(raw, raw.phase, size),
                 _delta_rate(prior_delta, phase - 2, size),
                 _delta_rate(latest, phase - 1, size))
        if None in rates:
            return decision
        rate = max(rates)
        decode_s = max(prior_delta.decode_s, latest.decode_s)
        if not all(_profitable(size, rate, sample.wire_bytes, sample.encode_s, decode_s)
                   for sample in (prior_delta, latest)):
            return decision
        return Decision("reuse", "defer_periodic_raw", size, rate, decode_s)

    def reject(self, phase):
        """Cooldown after an attempted pilot or encode failed the cost comparison."""
        self._check_phase(phase)
        raw = self._raw
        raw_phase = raw.phase if raw is not None else -1
        rate = _raw_rate(raw, raw_phase, self.raw_bytes) if raw is not None else self._constructor_rate
        if rate is None or phase <= max(raw_phase, self._rejected_phase):
            return self
        return replace(self, _rejected_phase=phase, _rejected_rate=rate)

    @staticmethod
    def _check_phase(phase):
        if type(phase) is not int or phase < 0:
            raise ValueError("Expected a nonnegative grouped weight phase")
