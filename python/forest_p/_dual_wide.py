"""Acknowledged joint FEW2 selection for two grouped uplinks."""

from dataclasses import dataclass, replace
from math import isfinite

from . import _dual_wide_policy as policy
from ._striped_few2 import StripedPair
from ._wide_gradient import DigestLookahead


CAPABILITY = "dual_wide_few2_v1"
GRANT = "dual_wide_few2_grant_v1"
EVIDENCE = "dual_wide_few2_evidence_v1"
LANE_CAPABILITY = "dual_wide_few2_lanes_v1"
LANE_GRANT = "dual_wide_few2_lane_grant_v1"


@dataclass(frozen=True, slots=True)
class Peer:
    mode: str
    wire_bytes: int
    chunks: int
    seal: str | None = None
    seconds: float = 0.

    def identity(self):
        return [self.mode, self.wire_bytes, self.chunks, self.seal]


@dataclass(frozen=True, slots=True)
class Observation:
    peers: tuple[Peer, Peer]
    context: tuple | None
    root_s: float
    max_compute_s: float
    local_ready_s: float
    ack_s: float = 0.


def _seconds(value):
    return type(value) in (int, float) and 0 <= value <= 86_400 and isfinite(value)


class DualWideUplink:
    def __init__(self, rank, raw_bytes, codec, *, lanes=None):
        if lanes is not None and (type(lanes) is not tuple or len(lanes) != 2
                                  or any(type(leader) is not int or leader <= 0 for leader in lanes)
                                  or lanes[0] == lanes[1]):
            raise ValueError("Expected two distinct remote FEW2 representatives")
        self.codec = codec
        self.lanes = lanes
        self.grant_key = GRANT if lanes is None else LANE_GRANT
        self.phase = 0
        self.authorized = False if lanes is None else 0
        self.previous = self.current = None
        self.policy = policy.OnlinePolicy(raw_bytes, per_peer=lanes is not None) if rank == 0 else None
        self.digest_ahead = DigestLookahead() if rank == 0 else None
        self._striped = None
        self.evidence = ()

    def close(self):
        try:
            if self._striped:
                self._striped.close()
        finally:
            self._striped = None
            if self.digest_ahead is not None:
                self.digest_ahead.close()

    def striped_receiver(self, store):
        if self._striped is None:
            try:
                self._striped = StripedPair(store)
            except (AttributeError, MemoryError, NotImplementedError, OSError, RuntimeError, TypeError, ValueError):
                self._striped = False
        return self._striped

    def offer(self, header):
        if self.previous is not None:
            peer, publish_s = self.previous
            header[EVIDENCE] = [self.phase - 1, *peer.identity(), publish_s, peer.seconds]

    def sent(self, peer, publish_s):
        self.current = peer, publish_s

    @staticmethod
    def _observed_mask(peers):
        return sum(1 << index for index, peer in enumerate(peers) if peer.mode == policy.FEW2)

    def allows(self, phase, leader):
        if type(phase) is not int or self.phase != phase:
            return False
        if self.lanes is None:
            return self.authorized
        return type(leader) is int and leader in self.lanes and bool(
            self.authorized & (1 << self.lanes.index(leader)))

    def eligible_formats(self, peers):
        if self.lanes is None:
            return peers[0].mode == peers[1].mode
        # A sender can fall back to RAW before publishing its descriptor. Do not
        # learn from the resulting combination as if it were selected by the root.
        return self._observed_mask(peers) == self.authorized

    def grant_ranks(self, mask):
        return [rank for index, rank in enumerate(self.lanes) if mask & (1 << index)]

    def received(self, peers, evidence, context, root_s, max_compute_s, local_ready_s):
        self.evidence = evidence
        self.current = Observation(peers, context if self.eligible_formats(peers) else None,
                                   root_s, max_compute_s, local_ready_s)

    def _sample(self, phase):
        previous = self.previous
        if previous is None or len(self.evidence) != 2 or previous.context is None:
            return None
        publish, encode = [], []
        for peer, report in zip(previous.peers, self.evidence, strict=True):
            identity = [phase - 1, *peer.identity()]
            if (type(report) is not list or len(report) != 7 or report[:5] != identity
                    or any(type(actual) is not type(want) for actual, want in zip(report, identity))):
                return None
            duration, coding = report[5:]
            if (not _seconds(duration) or duration <= 0 or not _seconds(coding)
                    or coding > duration or (coding != 0) != (peer.mode == policy.FEW2)):
                return None
            publish.append(duration)
            encode.append(coding)
        mask = self._observed_mask(previous.peers)
        return policy.Sample(phase=phase - 1, mode=policy.FEW2 if mask else policy.RAW,
                             wire_bytes=tuple(peer.wire_bytes for peer in previous.peers), publish_s=tuple(publish),
                             encode_s=tuple(encode), decode_s=tuple(peer.seconds for peer in previous.peers),
                             root_s=previous.root_s, ack_s=previous.ack_s, context=previous.context,
                             max_compute_s=previous.max_compute_s, local_ready_s=previous.local_ready_s,
                             mask=mask if self.lanes is not None else None)

    def prepare(self, phase, context):
        staged = self.policy.advance(phase, self._sample(phase), eligible=context is not None, context=context)
        if context is not None:
            current = self.current
            coded = self._observed_mask(current.peers)
            if coded == 3 or (self.lanes is not None and coded == self.authorized and coded != 0):
                staged = staged.recheck_fast_receive(current.root_s, sum(peer.wire_bytes for peer in current.peers))
            elif staged.mode == policy.FEW2 and all(
                    peer.mode == policy.RAW and peer.wire_bytes == staged.raw_bytes for peer in current.peers):
                staged = staged.recheck_fast_raw(current.root_s)
        return (staged.mode == policy.FEW2 if self.lanes is None else staged.grant_mask), staged

    def accept(self, phase, grant):
        if (phase != self.phase or type(grant) is not list or len(grant) != 2 or type(grant[0]) is not int
                or grant[0] != phase + 1):
            raise ValueError("Invalid dual FEW2 grant")
        value = grant[1]
        valid = type(value) is bool if self.lanes is None else type(value) is int and 0 <= value < 4
        if not valid:
            raise ValueError("Invalid dual FEW2 grant")
        return value

    def commit(self, authorized, *, staged=None, ack_s=0.):
        if staged is not None:
            self.policy = staged
            self.current = replace(self.current, ack_s=ack_s)
        self.previous, self.current = self.current, None
        self.phase += 1
        self.authorized = authorized
