"""Lossless phase-zero weights built from an acknowledged constructor snapshot."""

import math
import time
import zlib

from ._weight_link import (
    MIN_WEIGHT_BYTES,
    WeightLink,
    _COST_MARGIN,
    _MAX_BYTES_PER_SECOND,
    _REPROBE_STEPS,
    _SAMPLE_FIELDS,
    _digest,
)


CAPABILITY = "cold_constructor_v1"
MODE = "cold-fixed-three-ulp-zrle-v1"
LIMIT = 64 * 1024 * 1024
MAX_RECEIVER_BPS = _MAX_BYTES_PER_SECOND
_MAX_CONSTRUCTOR_HEADER = 64 * 1024
_COLD_HEADER_ALLOWANCE = 512
_COLD_DECODER_BYTES_PER_SECOND = 100_000_000


class ConstructorSample:
    """Capture the one post-manifest constructor download separately from training rates."""

    def __init__(self, limit=LIMIT):
        self.limit = limit
        self.bytes = 0
        self.seconds = 0.0

    def observed_download(self, count, elapsed, phase):
        if (phase == "init" and type(count) is int and 0 < count <= self.limit + _MAX_CONSTRUCTOR_HEADER
                and type(elapsed) in (int, float) and 0 < elapsed < 86_400):
            self.bytes, self.seconds = count, elapsed

    def grouped_rate(self, size, readers):
        # Constructor replicas share the connection's capacity. Price the subsequent
        # single-receiver transfer using the aggregate rate implied by this sample.
        if self.limit == size and size <= self.bytes and self.seconds > 0:
            return readers * self.bytes / self.seconds


class StartupWeightLink(WeightLink):
    """Use the constructor for p0 only. Warm references and costs belong to WeightLink."""

    def __init__(self):
        super().__init__()
        self._constructor = None
        self._constructor_offer = None

    def arm(self, data, sample):
        """Retain the exact immutable bytes installed by the successful init collective."""
        if (type(data) is not bytes or not MIN_WEIGHT_BYTES <= len(data) <= LIMIT
                or len(data) % 4 or self._np is None):
            return
        try:
            from . import _cold_constructor_codec

            identity = _digest(data)
        except (MemoryError, ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
            return
        self._constructor = data
        self._constructor_offer = dict(protocol=1, base=identity, size=len(data), bytes=sample.bytes,
                                       seconds=sample.seconds)

    def offer(self):
        result = super().offer()
        if self._constructor_offer is not None:
            result["cold_constructor"] = self._constructor_offer.copy()
        return result

    def _release_constructor(self):
        self._constructor = self._constructor_offer = None

    def close(self):
        self._release_constructor()
        self._first_raw_deadline = None
        super().close()

    def commit(self, frame, data):
        super().commit(frame, data)
        if frame["mode"] == "raw":
            self._first_raw_deadline = None
        elif frame["mode"] == MODE and frame["phase"] == "0":
            # The first encoded result supplied no ordinary raw link observation.
            self._first_raw_deadline = _REPROBE_STEPS
        if frame["phase"] == "0":
            self._release_constructor()

    @staticmethod
    def _constructor_rate(offer, size, identity):
        item = offer.get("cold_constructor")
        if (not isinstance(item, dict) or offer.get("available") is not True
                or type(item.get("protocol")) is not int or item["protocol"] != 1
                or item.get("base") != identity or type(item.get("size")) is not int or item["size"] != size
                or type(item.get("bytes")) is not int or not size <= item["bytes"] <= size + _MAX_CONSTRUCTOR_HEADER
                or type(item.get("seconds")) not in (int, float) or not 0 < item["seconds"] < 86_400):
            return None
        rate = item["bytes"] / item["seconds"]
        return rate if math.isfinite(rate) else None

    def prepare(self, phase, data, offers, has_samples):
        if phase != "0" or self._constructor is None:
            return super().prepare(phase, data, offers, has_samples)
        size = len(data)
        base = self._constructor_offer["base"]
        offers = [offer if isinstance(offer, dict) else {} for offer in offers]
        rates = [self._constructor_rate(offer, size, base) for offer in offers]
        slow = bool(rates) and all(rate is not None and rate <= MAX_RECEIVER_BPS for rate in rates)
        reason = "fast_or_unknown" if has_samples else "empty_update"
        elapsed = 0.0
        if has_samples and size == len(self._constructor) and slow:
            from . import _cold_constructor_codec as codec

            started = time.perf_counter()
            try:
                frame, payload = codec.encode(self._constructor, data, base)
            except (MemoryError, OSError, ValueError, OverflowError, zlib.error):
                reason = "encoder_fallback"
            else:
                elapsed = time.perf_counter() - started
                saved = size - len(payload) - _COLD_HEADER_ALLOWANCE
                # Require modeled savings even at the faster receiver's download rate.
                service = elapsed + size / _COLD_DECODER_BYTES_PER_SECOND
                if saved > 0 and saved / max(rates) > _COST_MARGIN * service:
                    info = dict(mode=MODE, reason="constructor_predicted", raw_bytes=size, encoded_bytes=len(payload),
                                encode_s=elapsed, recipient_hosts=len(offers),
                                remote_download_Bps=[offer.get("rate") for offer in offers],
                                remote_samples=[{key: offer.get(key) for key in _SAMPLE_FIELDS} for offer in offers],
                                cold_constructor=dict(reason="encoded", rates_Bps=rates, base=base, size=size))
                    return frame, payload, info
                reason = "insufficient_saving"
            elapsed = time.perf_counter() - started
        frame, payload, info = super().prepare(phase, data, offers, has_samples)
        info["cold_constructor"] = dict(reason=reason, rates_Bps=rates, base=base, size=size, attempted_encode_s=elapsed)
        return frame, payload, info

    def receive(self, phase, frame, payload, size):
        if not isinstance(frame, dict) or frame.get("mode") != MODE:
            return super().receive(phase, frame, payload, size)
        if phase != "0" or self._constructor is None:
            raise ValueError("Missing confirmed constructor for cold result")
        from . import _cold_constructor_codec as codec

        return codec.decode(self._constructor, frame, payload, expected_size=size,
                            base_sha256=self._constructor_offer["base"])
