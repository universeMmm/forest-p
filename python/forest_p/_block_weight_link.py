"""Acknowledged block weights on the existing grouped training channel."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from itertools import chain
from math import inf
from time import perf_counter

from . import _block_weight as codec, _block_weight_policy as policy
from ._exact_portable_codec import _NativeZstd


OFFER = "block_weight"
INITIAL_OFFER = "initial"
INITIAL_PHASE = "-1"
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

    def __init__(self, backend, size, *, sender, defer_periodic_raw=False, readers=1):
        self.backend, self.size = backend, size
        self.readers = readers
        self.policy = policy.OnlinePolicy(size) if sender else None
        self._defer_periodic_raw = sender and defer_periodic_raw
        self.pending = self.sent = self.read = self.decode = self.receipt = None
        self._initial_offer = self._initial_digest = None

    def offer(self, predecessor_sha256=None):
        result = dict(mode=codec.MODE, receipt=self.receipt)
        if self._initial_offer is not None:
            result[INITIAL_OFFER] = self._initial_offer.copy()
        if self.readers > 1 and predecessor_sha256 is not None:
            result["predecessor_sha256"] = predecessor_sha256
        return result

    def arm_initial(self, data, rate):
        if self.policy is not None:
            return INITIAL_PHASE, data, None
        if type(rate) not in (int, float) or not 0 < rate < inf:
            return None
        try:
            digest = _hash(data)
        except MemoryError:
            return None
        self._initial_offer = dict(phase=-1, base=digest, size=self.size, rate_Bps=rate)
        return INITIAL_PHASE, data, digest

    def release_initial(self):
        self._initial_offer = self._initial_digest = None

    def _initial_state(self, peer, offered, previous):
        initial = offered.get(INITIAL_OFFER)
        if (peer.get("predecessor") != INITIAL_PHASE or not isinstance(initial, dict)
                or type(initial.get("phase")) is not int or initial["phase"] != -1
                or type(initial.get("size")) is not int or initial["size"] != self.size
                or type(initial.get("base")) is not str or len(initial["base"]) != 64):
            return None
        state = self.policy.with_constructor_rate(initial.get("rate_Bps"))
        if state is self.policy or state.decision(0).action != "pilot":
            return None
        started = perf_counter()
        try:
            if self._initial_digest is None:
                self._initial_digest = _hash(previous[1])
        except MemoryError:
            return None
        if initial["base"] != self._initial_digest:
            return None
        return state, (INITIAL_PHASE, previous[1], self._initial_digest), perf_counter() - started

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

    @staticmethod
    def _paired_observation(receipts):
        if all("raw" in receipt for receipt in receipts):
            return {"raw": max((receipt["raw"] for receipt in receipts),
                               key=lambda raw: raw.download_s / raw.read_bytes)}
        if all("delta" in receipt for receipt in receipts):
            return {"delta": max((receipt["delta"] for receipt in receipts),
                                 key=lambda delta: delta.download_s + delta.decode_s)}
        return {}

    def choose(self, phase, data, offers, previous, has_samples):
        self.pending = None
        if self.policy is None or len(data) != self.size:
            return None, None
        step = int(phase)
        initialized = self.readers == 1 and step == 0 and previous is not None and previous[0] == INITIAL_PHASE
        peers = offers if len(offers) == self.readers else ({},) * self.readers
        block_offers = [peer.get(OFFER) for peer in peers]
        block_offers = [o if isinstance(o, dict) and o.get("mode") == codec.MODE else {} for o in block_offers]
        if not all(block_offers) and not initialized:
            return None, None
        peer, offered = peers[0], block_offers[0]
        initial = (self._initial_state(peer, offered, previous)
                   if initialized and has_samples else None)
        observed, receipts = {}, ()
        if initial is None:
            if self.readers == 1:
                observed = self._match(step, offered.get("receipt"))
            else:
                receipts = tuple(self._match(step, offer.get("receipt")) for offer in block_offers)
                observed = self._paired_observation(receipts)
                if (self.sent is not None and self.sent[0] == step - 1
                        and self.sent[1] in ("raw", codec.MODE) and not observed):
                    self.pending = (step, self.policy, None)
                    return None, dict(action="skip", reason="await_reader_pair")
            state = self.policy.observe(step, **observed) if observed else self.policy.without_constructor_rate()
            setup_s = 0.
        else:
            state, previous, setup_s = initial
        reference = (previous is not None and previous[0] == str(step - 1) and len(previous[1]) == self.size
                     and all(source.get("predecessor") == previous[0] for source in peers)
                     and (self.readers == 1 or (previous[2] is not None and all(
                         source.get("predecessor_sha256") == previous[2] for source in block_offers))))
        decision = state.decision(step)
        if self._defer_periodic_raw and decision.reason == "periodic_raw" and has_samples and reference:
            fresh = observed.get("delta")
            if fresh is not None and state is not self.policy and state._delta is fresh:
                decision = state.defer_periodic_raw(step, self.policy._delta, decision)
        telemetry = dict(action=decision.action, reason=decision.reason,
                         rate_Bps=decision.rate_Bps, decode_s=decision.decode_s)
        self.pending = (step, state, None)
        if decision.action == "refresh_raw":
            self.pending = (step, state.without_constructor_rate(), None)
            if (self.readers == 2 and has_samples and reference and "delta" in observed
                    and decision.reason in ("periodic_raw", "faster_delta_download")
                    and state.unretained_fast_raw(step, tuple(receipt["delta"] for receipt in receipts))):
                return self._reference(phase, data, "block_fast_raw_probe", keep=False), telemetry
            return self._reference(phase, data, "block_" + decision.reason), telemetry
        if decision.action == "skip" or not has_samples:
            unseeded = state.without_constructor_rate()
            if unseeded is not state:
                self.pending = (step, unseeded, None)
                return self._reference(phase, data, "block_constructor_fallback"), telemetry
            return None, telemetry
        if not reference:
            self.pending = (step, state.without_constructor_rate(), None)
            return self._reference(phase, data, "block_full_reference"), telemetry
        trial, elapsed = self._encode(data, previous, decision, setup_s=setup_s)
        if trial is None:
            telemetry.update(action="skip", reason="trial_cost", trial_s=elapsed)
            if decision.reason == "defer_periodic_raw":
                self.pending = (step, state.reject(step), None)
                return self._reference(phase, data, "block_periodic_raw"), telemetry
            unseeded = state.without_constructor_rate()
            if unseeded is not state:
                self.pending = (step, unseeded, None)
                return self._reference(phase, data, "block_constructor_fallback"), telemetry
            self.pending = (step, state.reject(step), None)
            return None, telemetry
        payload, target, predecessor = trial
        frame = dict(mode=codec.MODE, phase=phase, size=self.size, keep=True, base_phase=previous[0],
                     base=predecessor, sha256=target, encoded_bytes=len(payload))
        reason = "block_constructor_saved_time" if initial is not None else "block_saved_time"
        return (frame, payload, reason, elapsed), telemetry

    def _reference(self, phase, data, reason, *, keep=True):
        frame = dict(mode="raw", phase=phase, size=self.size, keep=keep)
        if keep:
            frame["sha256"] = _hash(data)
        return frame, data, reason, 0.

    def _encode(self, data, previous, decision, *, setup_s=0.):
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
                if not policy.accept_pilot(decision, tuple(probes), setup_s=setup_s):
                    return None, (perf_counter() - start) + setup_s
            native = isinstance(getattr(self.backend, "_zstd", None), _NativeZstd)
            with (ThreadPoolExecutor(max_workers=1) if native else nullcontext()) as worker:
                target_digest = None
                if worker is not None:
                    try:
                        # Both the native encoder and SHA-256 can release the GIL over immutable input.
                        target_digest = worker.submit(_hash, data)
                    except (RuntimeError, OSError):
                        pass  # A denied thread start can use the synchronous digest.
                payload = BlockPayload(blocks[offset] if offset in blocks else encoder.encode_block(offset)
                                       for offset in range(0, self.size, stride))
                target = _hash(data) if target_digest is None else target_digest.result()
                predecessor = previous[2] or _hash(previous[1])
        except (MemoryError, ValueError, OverflowError):
            return None, (perf_counter() - start) + setup_s
        elapsed = (perf_counter() - start) + setup_s
        if not policy.accept_actual(decision, len(payload), elapsed):
            return None, elapsed
        return (payload, target, predecessor), elapsed

    def stage(self, phase, mode, wire_bytes, encode_s):
        step = int(phase)
        if self.pending is not None and self.pending[0] == step:
            self.pending = (step, self.pending[1], (step, mode, wire_bytes, encode_s))

    def commit(self, frame):
        phase, mode = int(frame["phase"]), frame.get("mode")
        if phase == 0:
            self.release_initial()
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
