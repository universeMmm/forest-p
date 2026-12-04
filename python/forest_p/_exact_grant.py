"""ACK-staged lease policy for normalized, exact grouped-gradient transport."""

from dataclasses import dataclass, replace


LEASE = 6
RECEIVER = "receiver"
SENDER = "sender"
_EXPECTED_SAVED_FRACTION = .14
_MARGIN = 1.15
_PROCESS_BYTES_PER_SECOND = 250_000_000
_MAX_SECONDS = 86_400
_RETRY_COOLDOWN = 4


def _seconds(value, *, positive=False):
    return type(value) in (int, float) and 0 <= value <= _MAX_SECONDS and (not positive or value > 0)


def _comparable(before, after):
    return max(before, after) <= 2 * min(before, after)


def _projected_win(raw_bytes, seconds):
    return (_seconds(seconds, positive=True)
            and _EXPECTED_SAVED_FRACTION * seconds >= _MARGIN * raw_bytes / _PROCESS_BYTES_PER_SECOND)


def _observed_win(raw_bytes, wire_bytes, transfer_s, codec_s):
    return (_seconds(transfer_s, positive=True) and _seconds(codec_s)
            and transfer_s * (raw_bytes - wire_bytes) / wire_bytes > _MARGIN * codec_s)


def _repays_codec(reference_s, transfer_s, codec_s):
    return reference_s - transfer_s > _MARGIN * codec_s


def _wire_size(value, raw_bytes):
    return type(value) is int and 0 < value < raw_bytes


def _wire_cost(wire, raw_bytes):
    if type(wire) is not dict:
        return None
    size, encode_s, decode_s = wire.get("bytes"), wire.get("encode_s"), wire.get("decode_s")
    if _wire_size(size, raw_bytes) and _seconds(encode_s) and _seconds(decode_s):
        return size, encode_s, decode_s
    return None


def _publish_cost(receipt, phase, raw_bytes, decode_s, reference_s):
    if type(receipt) is not tuple or len(receipt) != 4:
        return None
    source, size, confirmed_s, encode_s = receipt
    if (type(source) is int and source == phase - 1 and _wire_size(size, raw_bytes)
            and _seconds(encode_s) and _seconds(decode_s)
            and _observed_win(raw_bytes, size, confirmed_s, encode_s + decode_s)
            and _repays_codec(reference_s, confirmed_s, encode_s + decode_s)):
        return source, size, encode_s + confirmed_s
    return None


@dataclass(frozen=True, slots=True)
class ExactGrant:
    remaining: int = 0
    basis: str | None = None
    _phase: int = -1
    _raw: tuple[int, int, float | None] | None = None
    _sender: tuple[int, int, float] | None = None
    _decode_s: float | None = None
    _leased_bytes: int | None = None
    _raw_reference_s: float = 0.
    _retry_after: int = 0

    def advance(self, phase, raw_bytes, *, raw_sample_s=None, writer_raw_s=None, exact_wire=None,
                exact_publish=None, eligible=True):
        """Return the staged next lease and an optional exact-format sender budget in seconds."""
        if type(phase) is not int or phase != self._phase + 1:
            raise ValueError("Out of order exact gradient grant")
        empty = ExactGrant(_phase=phase, _retry_after=self._retry_after)
        if eligible is not True or type(raw_bytes) is not int or not 0 < raw_bytes <= 64 << 20 or raw_bytes % 4:
            return empty, None
        if self.remaining:
            wire = _wire_cost(exact_wire, raw_bytes)
            if wire is None or self.remaining == 1 or raw_bytes != self._leased_bytes:
                return empty, None
            size, encode_s, decode_s = wire
            renewed = replace(self, remaining=self.remaining - 1, _phase=phase)
            if self.basis == RECEIVER:
                body_s = exact_wire.get("body_s")
                if not _seconds(body_s, positive=True):
                    return replace(empty, _retry_after=phase + _RETRY_COOLDOWN), None
                if _observed_win(raw_bytes, size, body_s, encode_s + decode_s):
                    if _repays_codec(self._raw_reference_s, body_s, encode_s + decode_s):
                        return renewed, None
                    return replace(empty, _retry_after=phase + _RETRY_COOLDOWN), None
                return empty, None
            if self.basis == SENDER:
                if self.remaining == LEASE:
                    # The first exact publication cannot report its own subsequent Store confirmation.
                    return replace(renewed, _decode_s=decode_s), None
                sample = _publish_cost(exact_publish, phase, raw_bytes, self._decode_s, self._raw_reference_s)
                if sample is None:
                    return empty, None
                previous = self._sender
                delay = None
                if (previous is not None and previous[0] + 1 == sample[0]
                        and max(previous[1], sample[1]) <= 1.05 * min(previous[1], sample[1])
                        and _comparable(previous[2], sample[2])):
                    delay = min(previous[2], sample[2])
                return replace(renewed, _sender=sample, _decode_s=decode_s), delay
            return empty, None
        if exact_wire is not None:
            return empty, None
        seconds = raw_sample_s if _seconds(raw_sample_s, positive=True) else None
        previous = self._raw
        if phase >= self._retry_after and previous is not None and previous[:2] == (phase - 1, raw_bytes):
            if (_projected_win(raw_bytes, previous[2]) and _projected_win(raw_bytes, seconds)
                    and _comparable(previous[2], seconds)):
                return ExactGrant(LEASE, RECEIVER, phase, _leased_bytes=raw_bytes,
                                  _raw_reference_s=min(previous[2], seconds)), None
            if _projected_win(raw_bytes, writer_raw_s):
                return ExactGrant(LEASE, SENDER, phase, _leased_bytes=raw_bytes, _raw_reference_s=writer_raw_s), None
        return replace(empty, _raw=(phase, raw_bytes, seconds)), None
