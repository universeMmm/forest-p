"""Optional exact downlink codec for one measured slow remote host."""

import math
import sys
import time

from ._group_weight_cost import _number
from ._startup_link import StartupWeightLink
from ._weight_link import MIN_WEIGHT_BYTES, _DELTA, _REPROBE_STEPS, _check_frame, _digest, _serial_rate

try:
    from . import _exponent_rice as _native
except (ImportError, OSError):
    _native = None


CAPABILITY = "fp32_exponent_rice_v1"
MODE = "fp32-exponent-rice-v1"
_LIMIT = 64 * 1024 * 1024
_TABLE_BYTES = 256
_MAX_RATE = 3_500_000
_MAX_SAMPLE_SECONDS = 86_400
_DECODE_BYTES_PER_SECOND = 200_000_000
_MIN_SAVINGS = .02
_SAVINGS_MARGIN = 1.25
_SAMPLE_BLOCKS = 64
_WORDS_PER_BLOCK = 256


def supports(torch, state, size):
    return (_native is not None and sys.byteorder == "little" and MIN_WEIGHT_BYTES <= size <= _LIMIT
            and bool(state) and all(t.dtype == torch.float32 for t in state))


def negotiate(headers, layout_id):
    return (layout_id is not None and bool(headers)
            and all(header.get(CAPABILITY) == layout_id for header in headers))


def _fit(np, before, target):
    left, right = (np.frombuffer(data, "<u4") for data in (before, target))
    blocks = len(left) // _WORDS_PER_BLOCK
    indices = (np.linspace(0, blocks - 1, min(blocks, _SAMPLE_BLOCKS), dtype=np.int64)[:, None]
               * _WORDS_PER_BLOCK + np.arange(_WORDS_PER_BLOCK))
    left, right = left[indices].ravel(), right[indices].ravel()
    delta = right - left
    residual = (delta << 1) ^ (np.uint32(0) - (delta >> 31))
    exponent = (left >> 23) & 255
    table = bytearray(max(0, min(31, 143 - e)) for e in range(256))
    for e in np.unique(exponent):
        words = residual[exponent == e]
        best = None
        for shift in range(32):
            quotient = words >> shift
            cost = np.where(quotient < 31, np.minimum(quotient, 31) + shift + 1, 63).sum(dtype=np.uint64)
            if best is None or cost < best:
                best = cost
                table[e] = shift
    return bytes(table)


class RiceWeightLink(StartupWeightLink):
    def __init__(self):
        super().__init__()
        self._rice_baseline = None
        self._rice_retry_at = 0
        self._rice_rate = None
        self._rice_prepared = None
        self._rice_trial = None

    def close(self):
        self._rice_prepared = self._rice_baseline = self._rice_trial = None
        self._rice_rate = None
        super().close()

    def _qualified_rate(self, phase, size, offers, has_samples):
        if (not has_samples or len(offers) != 1 or self._np is None or not MIN_WEIGHT_BYTES <= size <= _LIMIT
                or size % 4 or self._previous is None):
            return None
        offer = offers[0]
        if not isinstance(offer, dict) or offer.get("available") is not True:
            return None
        previous, before, _ = self._previous
        sample = offer.get("sample_phase")
        rate = _number(offer.get("rate"), positive=True)
        latest = _number(offer.get("latest_rate"), positive=True)
        count, seconds = offer.get("sample_bytes"), offer.get("sample_s")
        if (previous != str(phase - 1) or offer.get("predecessor") != previous or len(before) != size
                or type(sample) is not int or sample < 0 or not 0 < phase - sample <= _REPROBE_STEPS
                or type(count) is not int or not 0 < count <= _LIMIT + 64 * 1024
                or type(seconds) not in (int, float) or not 0 < seconds <= _MAX_SAMPLE_SECONDS
                or rate is None or latest is None):
            return None
        if not math.isclose(count / seconds, latest, rel_tol=1e-9):
            return None
        return max(rate, latest)

    def prepare(self, phase, data, offers, has_samples):
        step = int(phase)
        rate = self._qualified_rate(step, len(data), offers, has_samples)
        if rate is not None:
            # Both legs carry the same weight payload. Only the parent's
            # corroborated publication rate can extend the reader-only budget.
            writer_rate = self._publication_rate(step, len(data))
            if writer_rate is not None:
                rate = _serial_rate(writer_rate, rate)
            if rate > _MAX_RATE:
                rate = None
        self._rice_rate = rate
        self._rice_trial = None
        self._rice_prepared = None
        try:
            frame, payload, info = super().prepare(phase, data, offers, has_samples)
        finally:
            self._rice_rate = None
        if self._rice_trial is not None:
            info["rice"] = self._rice_trial
        if frame["mode"] == _DELTA and rate is not None and step >= self._rice_retry_at:
            self._rice_prepared = phase, len(payload)
        return frame, payload, info

    def _compress(self, data):
        if self._rice_rate is None or self._rice_baseline is None:
            return super()._compress(data)
        previous, before, checksum = self._previous
        phase = int(previous) + 1
        fit_phase, size, baseline_bytes, table = self._rice_baseline
        if (phase < self._rice_retry_at or size != len(data) or not 0 < phase - fit_phase < _REPROBE_STEPS):
            return super()._compress(data)
        started = time.perf_counter()
        try:
            payload = _native.encode(before, data, table)
        except (MemoryError, RuntimeError, ValueError, OverflowError):
            payload = None
        elapsed = time.perf_counter() - started
        wire_bytes = len(payload) if payload is not None else size
        saved = baseline_bytes - wire_bytes
        # Charge all of Rice's estimated receiver work against its savings, even
        # though the observed XOR path also incurs processing on both sides.
        useful = (saved > baseline_bytes * _MIN_SAVINGS
                  and saved / self._rice_rate > _SAVINGS_MARGIN * (elapsed + size / _DECODE_BYTES_PER_SECOND))
        self._rice_trial = dict(fit_phase=fit_phase, baseline_bytes=baseline_bytes, trial_bytes=wire_bytes,
                               trial_s=elapsed, rate_Bps=self._rice_rate, qualified=useful)
        if not useful:
            self._rice_retry_at = phase + _REPROBE_STEPS
            return super()._compress(data)
        header = dict(mode=MODE, base_phase=previous, base=checksum or _digest(before), sha256=_digest(data))
        return header, payload

    def _rice_reference(self, phase, frame, size):
        try:
            _check_frame(phase, frame, size)
            checksum = frame.get("sha256")
            if (_native is None or not MIN_WEIGHT_BYTES <= size <= _LIMIT or size % 4
                    or frame["keep"] is not True or type(checksum) is not str or len(checksum) != 64):
                raise ValueError("Invalid exponent Rice weight frame")
            before = self._delta_base(phase, dict(frame, mode=_DELTA), size)
        except KeyError as exc:
            raise ValueError("Incomplete exponent Rice weight frame") from exc
        return before, checksum

    @staticmethod
    def _payload_bounds(size):
        # Each of the size / 4 words costs at least one bit after the table.
        return _TABLE_BYTES + (size // 4 + 7) // 8, size - 1

    def multipart_bounds(self, phase, frame, size):
        """Validate the first chunk's header before requesting the rest of a Rice frame."""
        self._rice_reference(phase, frame, size)
        return self._payload_bounds(size)

    def receive(self, phase, frame, payload, size):
        if not isinstance(frame, dict) or frame.get("mode") != MODE:
            return super().receive(phase, frame, payload, size)
        minimum, maximum = self._payload_bounds(size)
        if type(payload) is not bytes or not minimum <= len(payload) <= maximum:
            raise ValueError("Invalid exponent Rice payload length")
        started = time.perf_counter()
        before, checksum = self._rice_reference(phase, frame, size)
        data = _native.decode(before, payload)
        if _digest(data) != checksum:
            raise ValueError("Reconstructed weight digest mismatch")
        self._decode_s = time.perf_counter() - started
        return data

    def commit(self, frame, data):
        previous = self._previous
        prepared, self._rice_prepared = self._rice_prepared, None
        self._rice_trial = None
        super().commit(frame, data)
        if prepared is None or previous is None or (frame["phase"], frame["mode"]) != (prepared[0], _DELTA):
            return
        step = int(prepared[0])
        recent = self._rice_baseline
        if recent is not None and len(data) == recent[1] and 0 < step - recent[0] < _REPROBE_STEPS:
            return
        try:
            table = _fit(self._np, previous[1], data)
        except (MemoryError, RuntimeError, TypeError, ValueError, OverflowError, AttributeError):
            self._rice_retry_at = step + _REPROBE_STEPS
            return
        self._rice_baseline = step, len(data), prepared[1], table
