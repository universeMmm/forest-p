"""Explicitly approximate FP32 training-state transfer on slow grouped links."""

import sys
import time

from . import _group_weight_cost
from ._startup_link import StartupWeightLink
from ._weight_link import (
    MIN_WEIGHT_BYTES, _COST_MARGIN, _MAX_BYTES_PER_SECOND, _REPROBE_STEPS, _SAMPLE_FIELDS,
    _check_frame, _digest,
)


CAPABILITY = "approximate_block8_v3"
STEP_ELIGIBLE = "block8_step_eligible"
MODE = "fp32-block8-ef-v1"
LAYOUT_ERROR = "Block8 parameter storage changed or aliases another parameter; start a new hybrid session"
_MAX_BYTES = 16 * 1024 * 1024
_DECODE_BYTES_PER_SECOND = 100_000_000


def parameters_safe_layout(torch, params):
    if not params:
        return False
    addresses = set()
    address_spans = []
    try:
        for p in params:
            if (type(p) is not torch.nn.Parameter or p.dtype != torch.float32 or p.layout != torch.strided
                    or not p.is_contiguous() or not p.numel() or p.storage_offset()
                    or p.is_neg() or p.is_conj()):
                return False
            address = p.untyped_storage().data_ptr()
            if not address or address in addresses:
                return False
            addresses.add(address)
            if p.device.type in ("cpu", "cuda"):
                # Separate storage wrappers can still overlap in an address space.
                address_spans.append((address, address + p.numel() * p.element_size()))
    except (RuntimeError, NotImplementedError, AttributeError, TypeError):
        return False
    address_spans.sort()
    return all(left[1] <= right[0] for left, right in zip(address_spans, address_spans[1:]))


def optimizer_eligible(torch, optimizer, params):
    if type(optimizer) is not torch.optim.AdamW:
        return False
    owned = []
    for group in optimizer.param_groups:
        rate = group.get("lr")
        flags = (group.get(name) for name in ("differentiable", "capturable", "maximize", "amsgrad", "fused", "foreach"))
        if (type(rate) not in (int, float) or not 0 < rate <= sys.float_info.max
                or any(flag is not None and flag is not False for flag in flags)):
            return False
        owned.extend(id(p) for p in group["params"])
    return sorted(owned) == sorted(map(id, params))


def supports(torch, model, optimizer, rank, size):
    if (sys.byteorder != "little" or not MIN_WEIGHT_BYTES <= size <= _MAX_BYTES or size % 4
            or next(model.buffers(), None) is not None):
        return False
    params = list(model.parameters())
    if (not parameters_safe_layout(torch, params) or not all(p.requires_grad for p in params)
            or rank == 0 and not optimizer_eligible(torch, optimizer, params)):
        return False
    try:
        from . import _block8_delta

        return _block8_delta.np is not None
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        return False


class QuantizedWeightLink(StartupWeightLink):
    """Send one canonical reconstruction to all ranks, carrying only acknowledged error."""

    def __init__(self):
        super().__init__()
        from . import _block8_delta

        self.codec = _block8_delta
        self.residual = self._pending_residual = None
        self._block8_retry = 0
        self._prior_download = None

    def close(self):
        self.residual = self._pending_residual = None
        self._prior_download = None
        super().close()

    def offer(self):
        offer = super().offer()
        offer["block8_base"] = self._previous[2] if self._previous is not None else None
        offer["block8_prior_download"] = self._prior_download
        return offer

    def observed_download(self, count, elapsed, phase):
        previous = self._sample_phase, self._rate
        super().observed_download(count, elapsed, phase)
        if previous[0] != self._sample_phase and self._sample_phase == int(phase):
            self._prior_download = previous if previous[0] is not None else None

    def _raw_update(self, phase, canonical, offers, reason, elapsed):
        self._last_raw = int(phase)
        frame = dict(mode="raw", phase=phase, size=len(canonical), keep=True, sha256=_digest(canonical))
        info = dict(mode="raw", reason=reason, raw_bytes=len(canonical), encoded_bytes=len(canonical),
                    encode_s=elapsed, recipient_hosts=len(offers),
                    remote_download_Bps=[offer["rate"] for offer in offers],
                    remote_samples=[{key: offer.get(key) for key in _SAMPLE_FIELDS} for offer in offers])
        return frame, canonical, info, canonical

    def prepare_update(self, phase, target, offers, has_samples, all_gradients):
        step = int(phase)
        previous_phase, before, digest = self._previous or (None, None, None)
        self._pending_residual = self.residual
        if step == 0:
            frame, payload, info = super().prepare(phase, target, offers, has_samples)
            return frame, payload, info, target

        safe, measured = _group_weight_cost.inputs(offers, step, _REPROBE_STEPS)
        if not has_samples:
            if self.residual is not None:
                return self._raw_update(phase, target, safe, "empty_update", 0.0)
            frame, payload, info = super().prepare(phase, target, offers, has_samples)
            return frame, payload, info, target
        available = bool(safe) and all(offer["available"] for offer in safe)
        matching = (before is not None and len(before) == len(target) and previous_phase == str(step - 1)
                    and digest is not None and all(isinstance(o, dict) and o.get("predecessor") == previous_phase
                    and o.get("block8_base") == digest for o in offers))
        periodic = ((self._first_raw_deadline is not None and step >= self._first_raw_deadline)
                    or (self._last_raw is not None and step - self._last_raw >= _REPROBE_STEPS))
        recent = []
        if measured:
            for supplied, sample in zip(offers, safe, strict=True):
                prior = supplied.get("block8_prior_download")
                if (not isinstance(prior, (list, tuple)) or len(prior) != 2 or type(prior[0]) is not int
                        or prior[0] != sample["sample_phase"] - 1 or type(prior[1]) not in (int, float)
                        or not 0 < prior[1] <= _MAX_BYTES_PER_SECOND
                        or sample["latest_rate"] > _MAX_BYTES_PER_SECOND):
                    break
                recent.append(dict(sample, rate=max(prior[1], sample["latest_rate"])))
        started = None
        reason = "stale_reference" if before is not None and available and not matching else None
        if reason is None and available and before is None and len(recent) == len(safe):
            reason = "block8_refresh_reference"
        if (reason is None and all_gradients and matching and available and not periodic
                and step >= self._block8_retry and len(recent) == len(safe)):
            started = time.perf_counter()
            try:
                debt = self.residual if self.residual is not None else self.codec.np.zeros(len(target) // 4, dtype="<f4")
                packet, canonical, error = self.codec.encode("block8", before, target, debt)
                mode = self.codec.HEADER.unpack_from(packet)[1]
            except (MemoryError, ValueError, OSError, OverflowError, ArithmeticError):
                reason = "block8_encoder_fallback"
            else:
                elapsed = time.perf_counter() - started
                saving = len(target) - len(packet) - 256
                budget = _group_weight_cost.prediction(len(target), saving, elapsed, recent, _COST_MARGIN,
                                                       _DECODE_BYTES_PER_SECOND)
                if mode == self.codec.MODES["block8"] and budget is not None and budget["wins"]:
                    state_sha = self.codec.HEADER.unpack_from(packet)[-1].hex()
                    self._pending_residual = error
                    frame = dict(mode=MODE, phase=phase, size=len(target), keep=True, base_phase=previous_phase,
                                 base=digest, sha256=state_sha)
                    info = dict(mode=MODE, reason="block8_saved_time", raw_bytes=len(target),
                                encoded_bytes=len(packet), encode_s=elapsed, recipient_hosts=len(safe),
                                remote_download_Bps=[o["rate"] for o in recent],
                                remote_samples=[{key: o.get(key) for key in _SAMPLE_FIELDS} for o in safe])
                    return frame, packet, info, canonical
                reason = "block8_insufficient_saving" if mode == self.codec.MODES["block8"] else "block8_arithmetic_full"
            self._block8_retry = step + _REPROBE_STEPS

        if self.residual is not None:
            # Do not alter any frozen or missing-gradient parameter while flushing debt.
            if all_gradients and before is not None and len(before) == len(target):
                if started is None:
                    started = time.perf_counter()
                try:
                    _, target, _ = self.codec.encode("raw", before, target, self.residual)
                except (MemoryError, ValueError, OSError, OverflowError, ArithmeticError):
                    reason = reason or "block8_feedback_fallback"
                else:
                    reason = reason or ("periodic_feedback_flush" if periodic else "block8_feedback_flush")
            else:
                reason = reason or "block8_eligibility_changed"
            self._pending_residual = None
        if reason is not None:
            return self._raw_update(phase, target, safe, reason, time.perf_counter() - started if started else 0.0)
        frame, payload, info = super().prepare(phase, target, offers, has_samples)
        return frame, payload, info, target

    def receive(self, phase, frame, payload, size):
        if not isinstance(frame, dict) or frame.get("mode") != MODE:
            return super().receive(phase, frame, payload, size)
        _check_frame(phase, frame, size)
        if (not frame["keep"] or not MIN_WEIGHT_BYTES <= size <= _MAX_BYTES or size % 4
                or self._previous is None):
            raise ValueError("Unsupported block8 result or missing predecessor")
        previous_phase, before, digest = self._previous
        if (previous_phase != str(int(phase) - 1) or frame.get("base_phase") != previous_phase
                or frame.get("base") != digest or len(before) != size or digest is None):
            raise ValueError("Block8 predecessor mismatch")
        kind = self.codec.MODES["block8"]
        if (len(payload) != self.codec.HEADER.size + self.codec.payload_size(kind, size // 4)
                or self.codec.HEADER.unpack_from(payload)[1] != kind):
            raise ValueError("Invalid block8 frame length or representation")
        started = time.perf_counter()
        canonical = self.codec.decode(before, payload)
        if len(canonical) != size or self.codec.HEADER.unpack_from(payload)[-1].hex() != frame.get("sha256"):
            raise ValueError("Block8 canonical state checksum mismatch")
        self._decode_s = time.perf_counter() - started
        return canonical

    def commit(self, frame, data):
        super().commit(frame, data)
        if self._previous is not None and self._previous[2] is None:
            self._previous = frame["phase"], data, _digest(data)
        self.residual, self._pending_residual = self._pending_residual, None
