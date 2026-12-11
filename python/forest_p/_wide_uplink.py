"""Acknowledged online selection for wide, lossless grouped uploads."""

from dataclasses import dataclass, replace

from . import _uplink_dispatch, _wide_gradient, _wide_handoff, _wide_uplink_policy


CAPABILITY = _wide_gradient.CAPABILITY
GRANT = "wide_gradient_grant_v1"
GRANT_V2 = "wide_gradient_grant_v2"
EVIDENCE = "wide_gradient_publication_v1"
EVIDENCE_V2 = "wide_gradient_publication_v2"
SHAPE = "wide_gradient_sequence_v1"
HANDOFF = "wide_raw_handoff_v1"
RAW_SAMPLE = "wide_raw_sample_v1"
RAW_SAMPLE_V2 = "wide_raw_sample_v2"
HANDOFF_SOURCE = "wide_raw_handoff"
OBSERVATION_SOURCE = "wide_raw_observed"
RAW, FEW1 = _wide_uplink_policy.RAW, _wide_uplink_policy.FEW1
FEW2 = "few2"


def context(headers):
    allocation = []
    for header in headers:
        for row, cap, length in zip(header["members"], header["probe_caps"], header[SHAPE], strict=True):
            allocation.append((row[1], cap, length))
    total = headers[0]["total"]
    if len(headers[-1]["members"]) > 1:
        # A changed tail can alter when either remote worker finishes.
        return (total, tuple(allocation)), None
    if len(headers) == 2 and allocation[-1][0] == allocation[-1][1]:
        # The remote has one complete microbatch. Compare root-side changes
        # by their measured preparation times and placement within this shape.
        shapes = tuple((cap, length) for _, cap, length in allocation)
        placement = tuple((count, cap) for count, cap, _ in allocation[:-1])
        return (total, shapes), placement
    buckets = tuple((cap, (count + cap - 1) // cap, min(count, cap), length)
                    for count, cap, length in allocation)
    return (total, buckets), None


@dataclass(frozen=True, slots=True)
class _Transfer:
    phase: int
    mode: str
    wire_bytes: int
    count: int
    seal: str | None = None
    elapsed: float = 0.
    encode: float = 0.
    decode: float = 0.
    ready: float = 0.
    ack: float = 0.
    context: tuple | None = None
    local_ready: float | None = None
    local_placement: tuple | None = None
    periodic_weight_refresh: bool = False


def _seconds(value):
    return type(value) in (int, float) and 0 < value <= 86_400


class WideUplink:
    """Stage protocol changes until the existing weight application ACK."""

    def __init__(self, rank, raw_bytes, codec, *, handoff=False, version=1):
        self.raw_bytes, self.codec = raw_bytes, codec
        self.transport_mode = _wide_gradient.mode_for_version(version)
        self.version = version
        if version == 2:
            self.grant_key, self.evidence_key, self.raw_sample_key = GRANT_V2, EVIDENCE_V2, RAW_SAMPLE_V2
            self._wire_compressed = FEW2
        else:
            self.grant_key, self.evidence_key, self.raw_sample_key = GRANT, EVIDENCE, RAW_SAMPLE
            self._wire_compressed = FEW1
        self.policy = _wide_uplink_policy.OnlinePolicy(raw_bytes) if rank == 0 else None
        self.phase = 0
        self.mode = RAW
        self.previous = self.current = None
        self.handoff_enabled = handoff
        self.handoff = None
        self.force_raw_sample = False

    def allows(self, phase):
        return self.phase == phase and self.mode == FEW1

    def wire_mode(self, mode):
        return self._wire_compressed if mode == FEW1 else mode

    def evidence(self, phase, header, raw_offer):
        previous = self.previous
        if previous is not None and previous.phase == phase - 1:
            header[self.evidence_key] = [
                previous.phase, self.wire_mode(previous.mode), previous.wire_bytes, previous.count, previous.seal,
                previous.elapsed, previous.encode, raw_offer if previous.mode == RAW else None,
            ]

    def sent(self, phase, mode, wire_bytes, count, elapsed, *, seal=None, encode=0., context=None):
        self.current = _Transfer(phase, mode, wire_bytes, count, seal, elapsed=elapsed,
                                 encode=encode, context=context)

    def comparable_sender(self, current):
        return self.previous is not None and self.previous.context == current

    def received(self, phase, count, decoded, ready, current, *, local_ready, local_placement):
        timing = dict(ready=ready, context=current, local_ready=local_ready, local_placement=local_placement)
        if decoded is None:
            self.current = _Transfer(phase, RAW, self.raw_bytes, count, **timing)
        else:
            self.current = _Transfer(phase, FEW1, decoded.wire_bytes, count, decoded.seal,
                                     decode=decoded.decode_s, **timing)

    def _sample(self, phase, evidence):
        previous = self.previous
        if previous is None or previous.phase != phase - 1 or type(evidence) is not list or len(evidence) != 8:
            return None
        identity = [previous.phase, self.wire_mode(previous.mode), previous.wire_bytes, previous.count, previous.seal]
        if evidence[:5] != identity or any(type(a) is not type(b) for a, b in zip(evidence[:5], identity)):
            return None
        elapsed, encode, raw_offer = evidence[5:]
        if not _seconds(elapsed) or type(encode) not in (float, int):
            return None
        raw_time = None
        if previous.mode == RAW:
            if encode != 0:
                return None
            receipt = _uplink_dispatch.decode_receipt(raw_offer, previous.phase, self.raw_bytes)
            if receipt is not None and receipt.elapsed_s <= elapsed:
                raw_time = receipt.elapsed_s
        elif not _seconds(encode) or encode > elapsed or raw_offer is not None:
            return None
        return _wide_uplink_policy.Sample(
            phase=previous.phase, mode=previous.mode, raw_bytes=self.raw_bytes, wire_bytes=previous.wire_bytes,
            publish_s=elapsed, encode_s=encode, decode_s=previous.decode, root_s=previous.ready,
            ack_s=previous.ack, context=previous.context, raw_transfer_s=raw_time,
            local_ready_s=previous.local_ready, local_placement=previous.local_placement,
            periodic_weight_refresh=previous.periodic_weight_refresh)

    def prepare(self, phase, evidence, current):
        return self.policy.advance(phase, self._sample(phase, evidence),
                                   eligible=current is not None, context=current)

    def prepare_handoff(self, phase, evidence, policy, raw_estimate, retained_delay, *, precedence):
        """Budget the first RAW observation and the short wait for native receipts."""
        if not self.handoff_enabled or precedence or retained_delay or self.current is None or policy.mode != RAW:
            return None, None, False
        if policy.reason in ("lease_raw_review", "link_recheck", "local_work_changed"):
            sample = self._sample(phase, evidence)
            basis = dict(next_mode=policy.mode, retired_raw_phase=raw_estimate.phase,
                         retired_raw_delay=raw_estimate.elapsed_s, retired_raw_slow=raw_estimate.slow,
                         retained_raw_delay=retained_delay)
            delay, recovered = 0., False
            if policy.reason == "lease_raw_review":
                delay = _wide_handoff.bridge_delay(phase, sample, self.current, **basis)
            if not delay:
                delay = _wide_handoff.recovered_bridge_delay(phase, sample, self.current, **basis)
                recovered = delay > 0
            if delay:
                record = dict(mode=self.transport_mode, source=HANDOFF_SOURCE, source_phase=phase,
                              handoff_phase=phase, seconds=delay)
                if recovered:
                    record["recovered"] = True
                return record, (phase, self.current.context), True
        if self.handoff is not None:
            bridge_phase, bridge_context = self.handoff
            delay = _wide_handoff.observation_delay(
                phase, self.current, bridge_phase=bridge_phase, bridge_context=bridge_context,
                raw_bytes=self.raw_bytes)
            if delay:
                follow_up = phase == bridge_phase + 1
                record = dict(mode="raw-fp32", source=OBSERVATION_SOURCE, source_phase=phase,
                              handoff_phase=bridge_phase, seconds=delay)
                return record, self.handoff if follow_up else None, follow_up
        return None, None, False

    def accept(self, phase, grant):
        if (self.phase != phase or type(grant) is not list or len(grant) != 2
                or type(grant[0]) is not int or grant[0] != phase + 1 or grant[1] not in (RAW, self._wire_compressed)):
            raise ValueError("Invalid wide grouped gradient grant")
        return RAW if grant[1] == RAW else FEW1

    def commit(self, mode, *, policy=None, ack=0., handoff=None, force_raw_sample=False,
               periodic_weight_refresh=False):
        if policy is not None:
            self.policy = policy
            if self.current is not None:
                self.current = replace(self.current, ack=ack, periodic_weight_refresh=periodic_weight_refresh)
        self.handoff = handoff
        self.force_raw_sample = force_raw_sample
        self.previous, self.current = self.current, None
        self.phase += 1
        self.mode = mode
