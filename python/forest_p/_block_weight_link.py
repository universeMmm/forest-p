"""Acknowledged block weights on the existing grouped training channel."""

from hashlib import sha256
from itertools import chain
from time import perf_counter

from . import _block_weight as codec, _block_weight_policy as policy


OFFER = "block_weight"
_MAX_HEADER = 64 * 1024


class BlockPayload:
    """Keep encoded blocks until Store publication without joining the full frame."""

    def __init__(self, blocks):
        self._blocks = tuple(blocks)
        self._size = sum(map(len, self._blocks))

    def __len__(self):
        return self._size

    def chunks(self, prefix, width):
        pieces = []
        size = 0
        for source in chain((prefix,), self._blocks):
            view = memoryview(source)
            while view:
                count = min(len(view), width - size)
                pieces.append(view[:count])
                size += count
                view = view[count:]
                if size == width:
                    yield b"".join(pieces)
                    pieces.clear()
                    size = 0
        if pieces:
            yield b"".join(pieces)

    def close(self):
        self._blocks = ()


def _hash(data):
    return sha256(data).hexdigest()


def _seconds(value):
    return type(value) in (int, float) and 0 < value <= 86_400


class Endpoint:
    """Keep transport measurements private until the completed application barrier."""

    def __init__(self, backend, size, *, sender):
        self.backend, self.size = backend, size
        self.policy = policy.OnlinePolicy(size) if sender else None
        self.pending = self.sent = self.read = self.decode = self.receipt = None

    def offer(self):
        return dict(mode=codec.MODE, receipt=self.receipt)

    def observe_read(self, phase, count, elapsed):
        if self.policy is None:
            self.read = int(phase), count, elapsed

    def observe_decode(self, phase, elapsed):
        self.decode = int(phase), elapsed

    def decoder(self, frame, previous):
        size, phase = self.size, frame["phase"]
        count = frame.get("encoded_bytes")
        if (not frame["keep"] or type(count) is not int or not size // 4 < count < size
                or previous is None or previous[0] != str(int(phase) - 1)
                or previous[0] != frame.get("base_phase") or len(previous[1]) != size
                or (previous[2] or _hash(previous[1])) != frame.get("base")):
            raise ValueError("Block weight frame or acknowledged predecessor mismatch")
        return self.backend.decoder(previous[1], count, frame.get("sha256"), owned=True)

    def _match(self, step, offered):
        sent = self.sent
        if (sent is None or not isinstance(offered, dict) or type(offered.get("phase")) is not int
                or offered["phase"] != step - 1 or sent[0] != step - 1 or offered.get("mode") != sent[1]):
            return {}
        _, mode, wire_bytes, encode_s = sent
        read_bytes, elapsed = offered.get("read_bytes"), offered.get("download_s")
        if (type(read_bytes) is not int or not wire_bytes <= read_bytes <= wire_bytes + _MAX_HEADER
                or not _seconds(elapsed)):
            return {}
        if mode == "raw":
            return {"raw": policy.RawReceipt(step - 1, self.size, read_bytes, elapsed)}
        decoded = offered.get("decode_s")
        if mode == codec.MODE and _seconds(decoded) and _seconds(encode_s):
            return {"delta": policy.DeltaReceipt(step - 1, self.size, wire_bytes, elapsed, encode_s, decoded)}
        return {}

    def choose(self, phase, data, offers, previous, has_samples):
        self.pending = None
        if self.policy is None or len(data) != self.size or len(offers) != 1:
            return None, None
        peer = offers[0]
        offered = peer.get(OFFER)
        if (peer.get("available") is not True or not isinstance(offered, dict)
                or offered.get("mode") != codec.MODE):
            return None, None
        step = int(phase)
        state = self.policy.observe(step, **self._match(step, offered.get("receipt")))
        decision = state.decision(step)
        telemetry = dict(action=decision.action, reason=decision.reason,
                         rate_Bps=decision.rate_Bps, decode_s=decision.decode_s)
        self.pending = (step, state, None)
        if decision.action == "refresh_raw":
            return self._reference(phase, data, "block_" + decision.reason), telemetry
        if decision.action == "skip" or not has_samples:
            return None, telemetry
        if (previous is None or previous[0] != str(step - 1) or len(previous[1]) != self.size
                or peer.get("predecessor") != previous[0]):
            return self._reference(phase, data, "block_full_reference"), telemetry
        trial, elapsed = self._encode(data, previous, decision)
        if trial is None:
            self.pending = (step, state.reject(step), None)
            telemetry.update(action="skip", reason="trial_cost", trial_s=elapsed)
            return None, telemetry
        payload, target, predecessor = trial
        frame = dict(mode=codec.MODE, phase=phase, size=self.size, keep=True, base_phase=previous[0],
                     base=predecessor, sha256=target, encoded_bytes=len(payload))
        return (frame, payload, "block_saved_time", elapsed), telemetry

    def _reference(self, phase, data, reason):
        return dict(mode="raw", phase=phase, size=self.size, keep=True, sha256=_hash(data)), data, reason, 0.

    def _encode(self, data, previous, decision):
        start = perf_counter()
        blocks = {}
        stride = codec.BLOCK_BYTES
        try:
            encoder = self.backend.encoder(previous[1], data)
            if decision.action == "pilot":
                probes = []
                for offset in (0, (self.size // stride - 1) * stride):
                    began = perf_counter()
                    blocks[offset] = encoder.encode_block(offset)
                    probes.append(policy.Pilot(stride, len(blocks[offset]), perf_counter() - began))
                if not policy.accept_pilot(decision, tuple(probes)):
                    return None, perf_counter() - start
            payload = BlockPayload(blocks[offset] if offset in blocks else encoder.encode_block(offset)
                                   for offset in range(0, self.size, stride))
            target, predecessor = _hash(data), previous[2] or _hash(previous[1])
        except (MemoryError, ValueError, OverflowError):
            return None, perf_counter() - start
        elapsed = perf_counter() - start
        if not policy.accept_actual(decision, len(payload), elapsed):
            return None, elapsed
        return (payload, target, predecessor), elapsed

    def stage(self, phase, mode, wire_bytes, encode_s):
        step = int(phase)
        if self.pending is not None and self.pending[0] == step:
            self.pending = (step, self.pending[1], (step, mode, wire_bytes, encode_s))

    def commit(self, frame):
        phase, mode = int(frame["phase"]), frame.get("mode")
        if self.policy is not None:
            pending, self.pending = self.pending, None
            if pending is not None and pending[0] == phase and pending[2] is not None:
                self.policy, self.sent = pending[1:]
            else:
                self.sent = None
            return
        self.receipt = None
        read, self.read = self.read, None
        decoded, self.decode = self.decode, None
        if read is not None and read[0] == phase and (mode == "raw" or (mode == codec.MODE and decoded is not None
                                                                      and decoded[0] == phase)):
            self.receipt = dict(mode=mode, phase=phase, read_bytes=read[1], download_s=read[2])
            if mode == codec.MODE:
                self.receipt["decode_s"] = decoded[1]
