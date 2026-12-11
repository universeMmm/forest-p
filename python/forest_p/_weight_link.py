"""Adaptive, lossless weight transfer between representatives of different hosts."""
from functools import cache
import hashlib
import math
import time
import zlib

from . import _block_weight, _block_weight_link, _block_weight_policy, _group_weight_cost, _sparse_weight_codec


MIN_WEIGHT_BYTES = 4 * 1024 * 1024
ROOT_PAIR_MAX_WEIGHT_BYTES = 128 << 20
_MAX_BYTES_PER_SECOND = 24_000_000
_REPROBE_STEPS = 8
_COST_MARGIN = 1.25
_DECODER_BYTES_PER_SECOND = 600_000_000
_DELTA = "xor4-planes-zlib1-v1"
_SPARSE = "xor-block4k-planes-zlib1-v1"
_SPARSE_RATE_LIMIT = 250_000_000
_SPARSE_PAYLOAD_LIMIT = 256 * 1024
_SPARSE_SCAN_RATE = 1_500_000_000
_SPARSE_DECODE_RATE = 1_000_000_000
_PUBLICATION_RTT_MARGIN = 1.25
_PUBLICATION_RTT_SLACK = .0002
_PUBLICATION_MAX_DISAGREEMENT = 2.0
_STREAM_LIMIT = 64 * 1024 * 1024
_INFLATE_BLOCK = 64 * 1024
_SAMPLE_FIELDS = ("sample_phase", "sample_bytes", "sample_s", "latest_rate", "decode_s")


def _serial_rate(first, second):
    slower, faster = sorted((first, second))
    return slower / (1.0 + slower / faster)


def _optional_numpy():
    try:
        import numpy
        if not all(hasattr(numpy, name) for name in ("bitwise_xor", "frombuffer", "uint8")):
            return None
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
        return None
    return numpy


@cache
def _optional_weight_scatter():
    try:
        from ._exact_gradient_planes import xor_plane_into
    except (ImportError, OSError):
        return None
    return xor_plane_into


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _check_frame(phase, frame, size):
    if (frame["phase"] != phase or type(frame["size"]) is not int or frame["size"] != size
            or type(frame["keep"]) is not bool):
        raise ValueError("Weight frame phase, size or retention flag mismatch")


class _RawDecoder:
    """Fill a single owned weight buffer without retaining unread chunks."""

    def __init__(self, size, checksum):
        self._output = memoryview(_block_weight._OwnedWeights(size))
        self._checksum = checksum
        self._offset = 0

    def feed(self, piece):
        end = self._offset + len(piece)
        if end > len(self._output):
            raise ValueError("Invalid full weight frame")
        self._output[self._offset:end] = piece
        self._offset = end

    def finish(self):
        output = self._output
        if self._offset != len(output) or (self._checksum is not None and _digest(output) != self._checksum):
            raise ValueError("Invalid full weight frame")
        weights = output.obj
        output.release()
        return weights


class _DeltaDecoder:
    """Restore byte planes into one bounded destination as Store chunks arrive."""

    def __init__(self, np, before, size, checksum):
        self.np = np
        self.scatter = _optional_weight_scatter() if np is None else None
        self.base = np.frombuffer(before, np.uint8) if np is not None else before
        self.output = bytearray(size)
        self.view = np.frombuffer(self.output, np.uint8) if np is not None else None
        self.checksum = checksum
        self.plane_size = size // 4
        self.position = 0
        self.inflate = zlib.decompressobj()
        self.encoded_bytes = 0

    def feed(self, encoded):
        if self.np is not None:
            self._feed_block(encoded)
            return
        self.encoded_bytes += len(encoded)
        if self.encoded_bytes > len(self.output):
            raise ValueError("Encoded weight delta exceeds the raw frame size")
        view = memoryview(encoded)
        # Bound both the expanded chunk and zlib's copied unconsumed tail.
        for start in range(0, len(view), _INFLATE_BLOCK):
            self._feed_block(view[start:start + _INFLATE_BLOCK])

    def _feed_block(self, encoded):
        while encoded:
            limit = min(_INFLATE_BLOCK, len(self.output) - self.position + 1)
            raw = self.inflate.decompress(encoded, limit)
            if self.inflate.unused_data or self.position + len(raw) > len(self.output):
                raise ValueError("Invalid weight delta length or trailing data")
            encoded = self.inflate.unconsumed_tail
            source = self.np.frombuffer(raw, self.np.uint8) if self.np is not None else raw
            used = 0
            while used < len(source):
                plane, index = divmod(self.position, self.plane_size)
                count = min(self.plane_size - index, len(source) - used)
                offset = plane + 4 * index
                target = slice(offset, offset + 4 * count, 4)
                portion = source[used:used + count]
                if self.np is not None:
                    self.np.bitwise_xor(portion, self.base[target], out=self.view[target])
                elif self.scatter is not None:
                    self.scatter(portion, self.base, self.output, offset)
                else:
                    # Python's big integer operations and strided byte copies
                    # process a bounded plane slice without a per-byte loop.
                    delta = int.from_bytes(portion, "little")
                    previous = int.from_bytes(self.base[target], "little")
                    self.output[target] = (delta ^ previous).to_bytes(count, "little")
                self.position += count
                used += count

    def finish(self):
        if (self.position != len(self.output) or not self.inflate.eof or self.inflate.unused_data
                or self.inflate.unconsumed_tail):
            raise ValueError("Invalid weight delta length or trailing data")
        if _digest(self.output) != self.checksum:
            raise ValueError("Reconstructed weight digest mismatch")
        return bytes(self.output)


class WeightLink:
    """Keep at most one acknowledged reference on each participating host representative."""

    def __init__(self, *, stdlib_weight_bytes=None, block_weight_bytes=None, block_weight_sender=None,
                 block_weight_readers=1, _defer_block_raw_refresh=False):
        if stdlib_weight_bytes is not None and (
                type(stdlib_weight_bytes) is not int or not 0 < stdlib_weight_bytes <= ROOT_PAIR_MAX_WEIGHT_BYTES
                or stdlib_weight_bytes % 4):
            raise ValueError("Invalid negotiated standard-library weight size")
        negotiated_block = block_weight_sender is not None
        if ((negotiated_block and (type(block_weight_sender) is not bool or block_weight_bytes is None
                                   or stdlib_weight_bytes is not None))
                or type(block_weight_readers) is not int or block_weight_readers not in (1, 2)
                or (block_weight_readers == 2 and not negotiated_block)):
            raise ValueError("Invalid negotiated block weight role or reader count")
        self._block_only = negotiated_block and block_weight_readers == 1
        self._np = None if self._block_only else _optional_numpy()
        self._stdlib_weight_bytes = stdlib_weight_bytes
        self._block = None
        if block_weight_bytes is not None:
            if not _block_weight_policy.supported_size(block_weight_bytes):
                raise ValueError("Invalid negotiated block weight size")
            backend = _block_weight.discover()
            if backend is not None:
                sender = block_weight_sender if negotiated_block else stdlib_weight_bytes is None
                self._block = _block_weight_link.Endpoint(
                    backend, block_weight_bytes, sender=sender, defer_periodic_raw=_defer_block_raw_refresh,
                    readers=block_weight_readers)
            elif negotiated_block:
                raise ValueError("Negotiated block weight codec is unavailable")
        self._previous = None
        self._rate = None
        self._smoothed_rate = None
        self._sample_phase = None
        self._sample_bytes = 0
        self._sample_s = 0.0
        self._decode_s = 0.0
        self._retry_at = 0
        self._critical_prediction = None
        self._last_raw = None
        self._first_raw_deadline = None
        self._previous_cost = None
        self._sparse_raw_sample = None
        self._sparse_rle_step = None
        self._sparse_rle_sample = None
        self._sparse_decode_s = 0.0
        self._sparse_retry_at = 0
        self._publication_attempt = None
        self._publication_samples = ()

    def close(self):
        self._previous = None
        if self._block is not None:
            self._block.release_initial()

    def arm_initial(self, data, *, rate_Bps=None):
        """Retain the exact constructor bytes only after the caller's application barrier."""
        if (not self._block_only or type(data) is not bytes or len(data) != self._block.size
                or self._previous is not None or self._last_raw is not None or self._block.sent is not None):
            return False
        self._previous = self._block.arm_initial(data, rate_Bps)
        return self._previous is not None

    def offer(self):
        """Piggyback capability, acknowledged predecessor and download observations on the next gradient."""
        offer = dict(
            available=self._np is not None or self._stdlib_weight_bytes is not None,
            predecessor=self._previous[0] if self._previous else None,
            rate=max(self._rate, self._smoothed_rate) if self._rate is not None else None,
            sample_phase=self._sample_phase, sample_bytes=self._sample_bytes, sample_s=self._sample_s,
            latest_rate=self._rate, decode_s=self._decode_s,
            sparse_weight=dict(mode=_SPARSE, raw=self._sparse_raw_sample, rle=self._sparse_rle_sample,
                               decode_s=self._sparse_decode_s) if self._np is not None else None,
        )
        if self._block is not None:
            offer[_block_weight_link.OFFER] = self._block.offer(self._previous[2] if self._previous else None)
        return offer

    def observed_download(self, count, elapsed, phase):
        """Measure only chunks that were already published when the receiver obtained the manifest."""
        if count > 0 and 0 < elapsed < math.inf:
            rate = count / elapsed
            if math.isfinite(rate) and rate > 0:
                self._rate = rate
                self._smoothed_rate = rate if self._smoothed_rate is None else (rate + self._smoothed_rate) / 2
                self._sample_phase = int(phase)
                self._sample_bytes = count
                self._sample_s = elapsed

    def observed_weight_read(self, phase, count, elapsed):
        if self._block is not None:
            self._block.observe_read(phase, count, elapsed)

    def observed_stream_decode(self, phase, frame, elapsed):
        if frame["mode"] == _block_weight.MODE:
            self._block.observe_decode(phase, elapsed)
        else:
            self._decode_s = elapsed

    def publication_probe_due(self, phase, payload_bytes):
        """Choose sparse raw-frame sampling without affecting normal reader observations."""
        step = int(phase)
        if step < 0 or type(payload_bytes) is not int or payload_bytes < MIN_WEIGHT_BYTES:
            return False
        attempt = self._publication_attempt
        if attempt is None or attempt["bytes"] != payload_bytes:
            return True
        age = step - attempt["phase"]
        samples = self._publication_samples
        if len(samples) == 1 and samples[0]["rate_Bps"] <= _SPARSE_RATE_LIMIT:
            return age > 0  # Confirm the first plausible slow observation on the next raw frame.
        return age >= (_REPROBE_STEPS - 1 if len(samples) == 2 else _REPROBE_STEPS)

    def observed_publication(self, phase, payload_bytes, confirmed_seconds, control_seconds):
        """Use only ACKed raw-frame samples from a synchronized writer connection."""
        step = int(phase)
        if not self.publication_probe_due(phase, payload_bytes):
            return
        confirmed = _group_weight_cost._number(confirmed_seconds, positive=True)
        control = _group_weight_cost._number(control_seconds, positive=True)
        adjusted = None if confirmed is None or control is None else (
            confirmed - _PUBLICATION_RTT_MARGIN * control - _PUBLICATION_RTT_SLACK)
        if adjusted is not None and not math.isfinite(adjusted):
            adjusted = None
        rate = payload_bytes / adjusted if adjusted is not None and adjusted > 0 else None
        if rate is not None and (not math.isfinite(rate) or rate <= 0):
            rate = None
        sample = dict(phase=step, bytes=payload_bytes, confirmed_s=confirmed, control_s=control,
                      payload_s=adjusted, rate_Bps=rate)
        self._publication_attempt = sample
        previous = self._publication_samples[-1] if self._publication_samples else None
        if rate is None:
            self._publication_samples = ()
        elif (previous is not None and previous["bytes"] == payload_bytes
              and 0 < step - previous["phase"] <= 2 * _REPROBE_STEPS
              and max(rate, previous["rate_Bps"]) <= _PUBLICATION_MAX_DISAGREEMENT * min(rate, previous["rate_Bps"])):
            self._publication_samples = (previous, sample)
        else:
            self._publication_samples = (sample,)

    @property
    def publication_sample(self):
        """Return a snapshot of the last attempt and its qualified writer rate."""
        attempt = self._publication_attempt
        if attempt is None:
            return None
        return dict(attempt, sample_phases=[sample["phase"] for sample in self._publication_samples],
                    corroborated_Bps=self._publication_rate(attempt["phase"] + 1, attempt["bytes"]))

    def _publication_rate(self, step, size):
        samples = self._publication_samples
        if len(samples) != 2 or any(s["bytes"] != size for s in samples):
            return None
        if not (0 < step - samples[-1]["phase"] <= _REPROBE_STEPS
                and step - samples[0]["phase"] <= 2 * _REPROBE_STEPS):
            return None
        # Budget compression against the faster supported publication rate.
        rate = max(sample["rate_Bps"] for sample in samples)
        return rate if rate <= _SPARSE_RATE_LIMIT else None

    @staticmethod
    def _with_publication(offers, writer_rate):
        if writer_rate is None:
            return offers
        # The Store sees the complete body before publishing its manifest. The
        # writer leg occurs once, then host readers download in parallel.
        return [dict(offer, rate=_serial_rate(writer_rate, offer["rate"])) for offer in offers]

    def _compress(self, data):
        np = self._np
        previous_phase, before, previous_hash = self._previous
        delta = np.bitwise_xor(np.frombuffer(data, np.uint8), np.frombuffer(before, np.uint8))
        planes = delta.reshape(-1, 4).T.copy(order="C")
        encoder = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS, zlib.DEF_MEM_LEVEL, zlib.Z_RLE)
        compressed = encoder.compress(planes) + encoder.flush()
        header = dict(mode=_DELTA, base_phase=previous_phase, base=previous_hash or _digest(before),
                      sha256=_digest(data))
        return header, compressed

    def _try_delta(self, step, data, fastest, decode_s, frame):
        if self._previous_cost is not None:
            saved_bytes, encode_s = self._previous_cost
            if saved_bytes / fastest <= _COST_MARGIN * (encode_s + decode_s):
                self._retry_at = step + _REPROBE_STEPS
                self._previous_cost = None
                return "previous_cost", data, 0.0

        started = time.perf_counter()
        try:
            header, compressed = self._compress(data)
        except (MemoryError, ValueError, OverflowError, zlib.error):
            elapsed = time.perf_counter() - started
            reason = "encoder_fallback"
        else:
            elapsed = time.perf_counter() - started
            saved = len(data) - len(compressed) - 256  # Allow for delta-specific JSON framing.
            # The decoder budget also covers the first observation. It uses prior measurements for this codec.
            decode_budget = max(decode_s, len(data) / _DECODER_BYTES_PER_SECOND)
            if saved > 0 and saved / fastest > _COST_MARGIN * (elapsed + decode_budget):
                frame.update(header)
                self._previous_cost = saved, elapsed
                return "saved_time", compressed, elapsed
            reason = "insufficient_saving"
        self._retry_at = step + _REPROBE_STEPS
        self._previous_cost = None
        return reason, data, elapsed

    def _sparse_offers(self, offers, step, size, fast, writer_rate=None):
        # The sparse frame usually fits inline. Forecast against an actual full raw
        # download, even if the public rate was more recently sampled from a delta.
        if size > _STREAM_LIMIT:
            return None
        observations = []
        for offer in offers:
            sparse = offer.get("sparse_weight") if isinstance(offer, dict) else None
            if not isinstance(sparse, dict) or sparse.get("mode") != _SPARSE:
                return None
            sample = sparse.get("raw")
            if not isinstance(sample, dict):
                return None
            count = sample.get("sample_bytes")
            if type(count) is not int or not size <= count <= size + 64 * 1024:
                return None
            observations.append(dict(sample, decode_s=sparse.get("decode_s")))
        raw, valid = _group_weight_cost.inputs(observations, step, _REPROBE_STEPS)
        if not valid:
            return None
        raw = self._with_publication(raw, writer_rate)
        if min(offer["rate"] for offer in raw) > _SPARSE_RATE_LIMIT:
            return None
        if fast:
            return raw, None
        rle = []
        for supplied, sample in zip(offers, raw):
            dense = supplied["sparse_weight"].get("rle")
            if (not isinstance(dense, dict) or type(dense.get("phase")) is not int
                    or dense["phase"] != self._sparse_rle_step
                    or not 0 < step - dense["phase"] <= _REPROBE_STEPS):
                return raw, None
            decode_s = _group_weight_cost._number(dense.get("decode_s"), positive=True)
            if decode_s is None:
                return raw, None
            rle.append(dict(sample, decode_s=decode_s))
        return raw, rle

    def _try_sparse(self, step, data, frame, samples, fast):
        raw, rle = samples
        size = len(data)
        if fast:
            compare = max(size / offer["rate"] for offer in raw)
        elif self._previous_cost is not None and rle is not None:
            cost = _group_weight_cost.prediction(size, *self._previous_cost, rle, 1.0, math.inf)
            if cost is None:
                return None, 0.0
            compare = min(cost["raw_s"], cost["delta_s"])
        else:
            return None, 0.0

        def wins(saved, elapsed):
            timing = _group_weight_cost.prediction(size, saved, elapsed, raw, _COST_MARGIN, _SPARSE_DECODE_RATE)
            return timing is not None and timing["guarded_delta_s"] < .95 * compare

        if not wins(size - 256, size / _SPARSE_SCAN_RATE):
            self._sparse_retry_at = step + _REPROBE_STEPS
            return None, 0.0
        base_phase, before, digest = self._previous
        started = time.perf_counter()
        try:
            encoded = _sparse_weight_codec.encode(self._np, before, data)
        except (MemoryError, ValueError, OverflowError, zlib.error):
            encoded = None
        if encoded is not None:
            checksum, payload = encoded
            if len(payload) <= _SPARSE_PAYLOAD_LIMIT:
                base_digest = digest or _digest(before)
                elapsed = time.perf_counter() - started
                if wins(size - len(payload) - 256, elapsed):
                    frame.update(mode=_SPARSE, base_phase=base_phase, base=base_digest, sha256=checksum)
                    return payload, elapsed
        self._sparse_retry_at = step + _REPROBE_STEPS
        return None, time.perf_counter() - started

    def prepare(self, phase, data, offers, has_samples):
        """Choose a wire payload; retain its reference only after the ordinary collective ACK."""
        step = int(phase)
        size = len(data)
        reported = offers
        shared = len(offers) > 1
        block, block_info = (self._block.choose(phase, data, offers, self._previous, has_samples)
                             if self._block is not None else (None, None))
        self._critical_prediction = None
        if shared:
            offers, shared_samples = _group_weight_cost.inputs(offers, step, _REPROBE_STEPS)
            evidence = dict(phase=phase, receiver_count=len(offers), previous=None, current=None)
            self._critical_prediction = evidence
        capable = bool(offers) and self._np is not None and all(o.get("available") is True for o in offers)
        eligible = capable and size >= MIN_WEIGHT_BYTES and size % 4 == 0
        rates = [o.get("rate") for o in offers]
        measured = bool(rates) and all(
            type(rate) in (int, float) and 0 < rate < math.inf
            and type(offer.get("sample_phase")) is int and 0 < step - offer["sample_phase"] <= _REPROBE_STEPS
            for rate, offer in zip(rates, offers)
        )
        if shared:
            measured = measured and shared_samples
        writer_rate = self._publication_rate(step, size) if measured else None
        cost_offers = self._with_publication(offers, writer_rate)
        cost_rates = [offer["rate"] for offer in cost_offers] if writer_rate is not None else rates
        fast = measured and (min(cost_rates) if shared else max(cost_rates)) > _MAX_BYTES_PER_SECOND
        sparse = (self._sparse_offers(reported, step, size, fast, writer_rate)
                  if eligible and measured and min(cost_rates) <= _SPARSE_RATE_LIMIT else None)
        reference = bool(self._previous and self._previous[0] == str(step - 1) and len(self._previous[1]) == size
                         and all(o.get("predecessor") == self._previous[0] for o in offers))
        periodic = ((self._first_raw_deadline is not None and step >= self._first_raw_deadline)
                    or (self._last_raw is not None and step - self._last_raw >= _REPROBE_STEPS)
                    or (writer_rate is not None and self.publication_probe_due(phase, size)))
        frame = dict(mode="raw", phase=phase, size=size, keep=eligible)
        payload = data
        encode_s = 0.0
        sparse_payload, sparse_s = None, 0.0
        if block is None and sparse is not None and has_samples and reference and not periodic and step >= self._sparse_retry_at:
            sparse_payload, sparse_s = self._try_sparse(step, data, frame, sparse, fast)
        if block is not None:
            frame, payload, reason, encode_s = block
        elif sparse_payload is not None:
            reason, payload = "sparse_saved_time", sparse_payload
        elif self._block_only and block_info is not None:
            reason = "block_" + block_info["reason"] if has_samples else "empty_update"
        elif not eligible:
            reason = "capability_or_size"
        elif fast:
            reason = "fast_link"
            frame["keep"] = False
            if sparse is not None and has_samples and step + 1 >= self._sparse_retry_at and (periodic or not reference):
                reason = "sparse_periodic_full" if periodic else "sparse_full_reference"
                frame.update(keep=True, sha256=_digest(data))
            elif has_samples and len(self._publication_samples) == 1:
                sample, = self._publication_samples
                if (sample["phase"] == step - 1 and sample["bytes"] == size
                        and sample["rate_Bps"] <= _MAX_BYTES_PER_SECOND):
                    # Hold the raw frame already selected for confirmation. The
                    # single sample does not authorize compressed transmission.
                    reason = "publication_confirming_reference"
                    frame.update(keep=True, sha256=_digest(data))
        elif not has_samples:
            reason = "empty_update"
        elif step < self._retry_at:
            reason = "cooldown"
            frame["keep"] = step + 1 >= self._retry_at
        elif not reference:
            reason = "full_reference"
        elif not measured:
            reason = "no_download_sample"
        elif periodic:
            reason = "periodic_full"
        elif shared:
            reason, payload, encode_s = _group_weight_cost.choose(
                self, step, data, cost_offers, frame, evidence, margin=_COST_MARGIN,
                decoder_rate=_DECODER_BYTES_PER_SECOND, cooldown=_REPROBE_STEPS, clock=time.perf_counter,
                errors=(MemoryError, ValueError, OverflowError, zlib.error))
        else:
            decode_s = max(float(o["decode_s"]) for o in offers)
            reason, payload, encode_s = self._try_delta(step, data, max(cost_rates), decode_s, frame)
        if frame["mode"] == _DELTA:
            self._sparse_rle_step = step
        if frame["mode"] == "raw":
            self._last_raw = step
            if frame["keep"] and "sha256" not in frame and (self._previous is None or reason == "full_reference"):
                frame["sha256"] = _digest(data)
        info = dict(mode=frame["mode"], reason=reason, raw_bytes=size, encoded_bytes=len(payload),
                    remote_download_Bps=rates, encode_s=encode_s + sparse_s, recipient_hosts=len(offers),
                    remote_samples=[{key: offer.get(key) for key in _SAMPLE_FIELDS} for offer in offers])
        if block_info is not None:
            self._block.stage(phase, frame["mode"], len(payload), encode_s)
            info[_block_weight_link.OFFER] = block_info
        if self._publication_attempt is not None:
            info["publication"] = dict(attempt=self.publication_sample, writer_Bps=writer_rate,
                                       effective_Bps=cost_rates if writer_rate is not None else None)
        if shared:
            evidence.update(reason=reason, mode=frame["mode"], measured=measured)
        return frame, payload, info

    def uses_stdlib_dense(self, size):
        return self._np is None and self._stdlib_weight_bytes is not None and size == self._stdlib_weight_bytes

    def uses_owned_raw(self, size):
        return self._block is not None and size == self._block.size

    def bounds_weight_stream(self, size):
        return self.uses_stdlib_dense(size) or self.uses_owned_raw(size)

    def _delta_base(self, phase, frame, size):
        builtin = frame["mode"] == _DELTA and self.uses_stdlib_dense(size)
        if (frame["mode"] not in (_DELTA, _SPARSE) or (self._np is None and not builtin) or not self._previous
                or not frame["keep"] or not size or size % 4):
            raise ValueError("Unsupported delta or missing predecessor")
        previous_phase, before, checksum = self._previous
        if (frame["base_phase"] != previous_phase or previous_phase != str(int(phase) - 1)
                or len(before) != size or frame["base"] != (checksum or _digest(before))):
            raise ValueError("Weight predecessor mismatch")
        return before

    def stream(self, phase, frame, size):
        if isinstance(frame, dict) and frame.get("mode") == _block_weight.MODE:
            _check_frame(phase, frame, size)
            if self._block is None or self._block.size != size:
                raise ValueError("Unsupported block weight frame")
            return self._block.decoder(frame, self._previous)
        if isinstance(frame, dict) and frame.get("mode") == "raw" and self.uses_owned_raw(size):
            _check_frame(phase, frame, size)
            return _RawDecoder(size, self._raw_checksum(frame))
        if (not isinstance(frame, dict) or frame.get("mode") != _DELTA
                or not self._previous or type(size) is not int or size <= 0 or size % 4):
            return None
        if not self.uses_stdlib_dense(size) and (self._np is None or size > _STREAM_LIMIT):
            return None
        _check_frame(phase, frame, size)
        before = self._delta_base(phase, frame, size)
        return _DeltaDecoder(self._np, before, size, frame["sha256"])

    def _raw_checksum(self, frame):
        needs_checksum = self._previous is None or self._previous[0] == _block_weight_link.INITIAL_PHASE
        if needs_checksum and frame["keep"] and "sha256" not in frame:
            raise ValueError("Missing initial weight checksum")
        if "sha256" in frame:
            checksum = frame["sha256"]
            if type(checksum) is not str or len(checksum) != 64:
                raise ValueError("Invalid full weight frame")
            return checksum
        return None

    def receive(self, phase, frame, payload, size):
        _check_frame(phase, frame, size)
        if frame["mode"] == _block_weight.MODE:
            started = time.perf_counter()
            decoder = self.stream(phase, frame, size)
            decoder.feed(payload)
            data = decoder.finish()
            self.observed_stream_decode(phase, frame, time.perf_counter() - started)
            return data
        if frame["mode"] == "raw":
            checksum = self._raw_checksum(frame)
            if len(payload) != size or (checksum is not None and _digest(payload) != checksum):
                raise ValueError("Invalid full weight frame")
            self._decode_s = 0.0
            return payload

        started = time.perf_counter()
        before = self._delta_base(phase, frame, size)
        if frame["mode"] == _SPARSE:
            if not 0 < len(payload) <= _SPARSE_PAYLOAD_LIMIT:
                raise ValueError("Invalid sparse encoded weight size")
            data = _sparse_weight_codec.decode(self._np, before, payload, frame["sha256"])
            self._sparse_decode_s = time.perf_counter() - started
            return data
        if self.uses_stdlib_dense(size):
            if not 0 < len(payload) <= size:
                raise ValueError("Invalid encoded weight size")
            decoder = _DeltaDecoder(None, before, size, frame["sha256"])
            decoder.feed(payload)
            data = decoder.finish()
            self._decode_s = time.perf_counter() - started
            return data
        decoder = zlib.decompressobj()
        planes = decoder.decompress(payload, size + 1)
        if len(planes) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid weight delta length or trailing data")
        np = self._np
        values = np.frombuffer(planes, np.uint8).reshape(4, -1).T.copy(order="C").reshape(-1)
        np.bitwise_xor(values, np.frombuffer(before, np.uint8), out=values)
        data = values.tobytes()
        if _digest(data) != frame["sha256"]:
            raise ValueError("Reconstructed weight digest mismatch")
        self._decode_s = time.perf_counter() - started
        return data

    def commit(self, frame, data):
        self._previous = (frame["phase"], data, frame.get("sha256")) if frame["keep"] else None
        if self._block is not None:
            self._block.commit(frame)
        mode = frame.get("mode")
        if mode == "raw" and self._sample_phase == int(frame["phase"]):
            step = self._sample_phase
            self._sparse_raw_sample = dict(sample_phase=step, sample_bytes=self._sample_bytes,
                                           sample_s=self._sample_s, latest_rate=self._rate, rate=self._rate)
        elif mode == _DELTA:
            self._sparse_rle_sample = dict(phase=int(frame["phase"]), decode_s=self._decode_s)
