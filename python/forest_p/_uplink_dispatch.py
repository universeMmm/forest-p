"""Plan grouped training splits from previously acknowledged raw uploads."""

from dataclasses import dataclass, field, replace
from math import isfinite
import sys


CAPABILITY = "grouped_uplink_v1"
CAP_AGNOSTIC = "grouped_uplink_cap_agnostic_v1"
DUPLEX = "grouped_uplink_duplex_v1"
TAIL_M5 = "grouped_uplink_tail_m5_v2"
VERSION = 1
_MAX_SECONDS = 86_400
_FAST_MAX_AGE = 3
_DUAL_FAST_INTERVAL = 8
_MAX_RAW_BYTES = 128 << 20
_MAX_COMPRESSED_RAW_BYTES = 64 << 20
_LARGE_FAST_BYTES_PER_SECOND = 256 << 20


def supported_size(raw_bytes):
    return type(raw_bytes) is int and (1 << 20) <= raw_bytes <= _MAX_RAW_BYTES and raw_bytes % 4 == 0


def supported_compression_size(raw_bytes):
    return supported_size(raw_bytes) and raw_bytes <= _MAX_COMPRESSED_RAW_BYTES


def _large_transfer_floor(raw_bytes):
    if raw_bytes > _MAX_COMPRESSED_RAW_BYTES:
        return raw_bytes / _LARGE_FAST_BYTES_PER_SECOND
    return 0.


def _seconds(value, minimum=0):
    return type(value) in (int, float) and minimum <= value <= _MAX_SECONDS


def _phase(value):
    return type(value) is int and 0 <= value < sys.maxsize


def _layout(groups):
    if (not isinstance(groups, (tuple, list)) or not 2 <= len(groups) <= 3
            or any(not isinstance(group, (tuple, list)) or not group for group in groups)):
        return None
    ranks = [rank for group in groups for rank in group]
    if any(type(rank) is not int for rank in ranks) or ranks[0] != 0 or sorted(ranks) != list(range(len(ranks))):
        return None
    return tuple(tuple(group) for group in groups)


def negotiate(headers, groups, raw_bytes, *, verified_native):
    """Require native server proof and a matching protocol offer from every lane."""
    layout = _layout(groups)
    if (verified_native is not True or not supported_size(raw_bytes) or layout is None
            or not isinstance(headers, (list, tuple))):
        return False
    return (len(headers) == sum(map(len, layout))
            and all(isinstance(header, dict) and type(header.get(CAPABILITY)) is int
                    and header[CAPABILITY] == VERSION for header in headers))


@dataclass(frozen=True, slots=True)
class Receipt:
    phase: int
    raw_bytes: int
    elapsed_s: float
    transition: bool = field(default=False, compare=False, repr=False)

    def to_wire(self):
        return [VERSION, self.phase, self.raw_bytes, self.elapsed_s]


def _receipt_ok(receipt, phase, raw_bytes):
    return (type(receipt) is Receipt and _phase(receipt.phase) and receipt.phase == phase
            and type(receipt.raw_bytes) is int and receipt.raw_bytes == raw_bytes
            and _seconds(receipt.elapsed_s) and receipt.elapsed_s > 0)


def decode_receipt(value, phase, raw_bytes):
    if (not _phase(phase) or not supported_size(raw_bytes) or type(value) is not list or len(value) != 4
            or type(value[0]) is not int or value[0] != VERSION):
        return None
    receipt = Receipt(value[1], value[2], value[3])
    return receipt if _receipt_ok(receipt, phase, raw_bytes) else None


@dataclass(frozen=True, slots=True)
class RootClock:
    phase: int
    compute_s: float
    gradient_residual_s: float | None
    ack_residual_s: float | None
    previous_ack_s: float | None = None


@dataclass(frozen=True, slots=True)
class _Estimate:
    phase: int = -1
    elapsed_s: float = 0.
    slow: bool = False
    streak: int = 0
    next_sample: int = 0


def _observe(state, receipt, compute_s, fast_interval=3, *, transfer_floor=0.):
    if receipt is None or not _seconds(compute_s) or compute_s <= 0:
        return state
    phase, elapsed = receipt.phase, receipt.elapsed_s
    fresh = 0 <= state.phase < phase and phase - state.phase <= 4
    was_slow = fresh and state.slow
    if elapsed >= max(.012, .20 * compute_s, transfer_floor):
        consecutive = fresh and (was_slow or state.phase + 1 == phase)
        streak = min(2, 1 + state.streak) if consecutive else 1
        slow = was_slow or streak == 2
        if was_slow:
            elapsed = min(elapsed, (elapsed + state.elapsed_s) / 2)
        elif slow:
            elapsed = min(elapsed, state.elapsed_s)
        return _Estimate(phase, elapsed, slow, streak, phase + (2 if slow else 1))
    if was_slow and elapsed > max(.006, .10 * compute_s, .75 * transfer_floor):
        return _Estimate(phase, min(elapsed, state.elapsed_s), True, 0, phase + 1)
    return _Estimate(phase, elapsed, False, 0, phase + (1 if was_slow else fast_interval))


def _allowance(state, planned_phase):
    if state.slow and 2 <= planned_phase - state.phase <= 5:
        return state.elapsed_s
    return 0.


def needs_dual_sample(gradient_s, compute_s):
    return gradient_s >= max(.030, .25 * compute_s)


class Sender:
    """Track the sampling cadence and send only the previous ACK-committed receipt."""

    def __init__(self, raw_bytes, *, verified_native, dual=False):
        if verified_native is not True or not supported_size(raw_bytes):
            raise ValueError("Unsupported grouped uplink sender")
        self.raw_bytes = raw_bytes
        self._transfer_floor = _large_transfer_floor(raw_bytes)
        self._fast_interval = _DUAL_FAST_INTERVAL if dual and not self._transfer_floor else 3
        self._phase = -1
        self._state = _Estimate()
        self._receipt = None

    def due(self, phase, *, wake=False, force=False):
        return (_phase(phase) and phase == self._phase + 1
                and (force is True or phase >= self._state.next_sample or wake and not self._state.slow))

    def offer(self, phase):
        return self._receipt.to_wire() if _phase(phase) and phase == self._phase + 1 and self._receipt else None

    def confirm_transition(self, phase, publish_s):
        """Use a changed local RAW publication only to request ordered confirmation."""
        previous = self._state
        if (not self._transfer_floor or not _phase(phase) or phase != self._phase + 1
                or phase >= previous.next_sample or not 0 <= previous.phase < phase
                or phase - previous.phase > self._fast_interval
                or not _seconds(publish_s) or publish_s <= 0):
            return False
        if previous.slow:
            return publish_s < .5 * min(self._transfer_floor, previous.elapsed_s)
        return not previous.streak and publish_s >= max(self._transfer_floor, 2 * previous.elapsed_s)

    def commit(self, phase, receipt, compute_s, *, full_raw=True, wake=False, compressed=False, force=False):
        """Call only after the ordinary application acknowledgement succeeds."""
        if not _phase(phase) or phase != self._phase + 1:
            raise ValueError("Out of order grouped uplink sender commit")
        startup_recheck = (phase == 1 and self._state.phase == 0 and self._state.next_sample == 1
                           and not self._state.streak)
        if compressed:
            if self._fast_interval != 3 or full_raw is not False or receipt is not None:
                raise ValueError("Compressed grouped upload cannot confirm a raw transfer")
            # Coded traffic at the optional startup recheck retains the original RAW cadence.
            if startup_recheck:
                self._state = replace(self._state, next_sample=self._fast_interval)
            self._receipt, self._phase = None, phase
            return
        if full_raw is not True or receipt is not None and not _receipt_ok(receipt, phase, self.raw_bytes):
            self._state = _Estimate()
            receipt = None
        elif receipt is not None and (not self.due(phase, wake=wake, force=force or receipt.transition is True)
                                      or not _seconds(compute_s) or compute_s <= 0):
            receipt = None
        if receipt is not None:
            estimate = _observe(self._state, receipt, compute_s, self._fast_interval,
                                transfer_floor=self._transfer_floor)
            # A cold first step can hide a wide upload that matters after the workers warm up.
            if (phase == 0 and self._transfer_floor and not estimate.streak
                    and receipt.elapsed_s >= max(self._transfer_floor, .15 * compute_s)):
                estimate = replace(estimate, next_sample=1)
            self._state = estimate
        if startup_recheck and self._state.phase >= 0 and not self._state.streak:
            self._state = replace(self._state, next_sample=self._fast_interval)
        self._receipt, self._phase = receipt, phase


def _clock_compute(clock, phase):
    if (type(clock) is RootClock and _phase(clock.phase) and clock.phase == phase
            and _seconds(clock.compute_s) and clock.compute_s > 0):
        return clock.compute_s
    return None


def _complete_clock(clock, phase):
    return (_clock_compute(clock, phase) is not None
            and _seconds(clock.gradient_residual_s, -_MAX_SECONDS) and _seconds(clock.ack_residual_s))


def _stable_ack(before, after):
    # A separate stable application tail does not explain a new upload delay.
    return (_seconds(before) and _seconds(after)
            and abs(before - after) <= max(.025, .25 * max(before, after)))


def _quiet_ack(clock):
    return clock.ack_residual_s <= max(.030, .40 * clock.compute_s)


def _fast_clock(elapsed, clock, duplex):
    return (elapsed <= max(.006, .10 * clock.compute_s)
            and abs(clock.gradient_residual_s) <= max(.025, .25 * clock.compute_s)
            and (_quiet_ack(clock) or duplex and _stable_ack(clock.previous_ack_s, clock.ack_residual_s)))


def _early_one(fast, receipt, clock, compute_s, gradient_s, eligible, phase, duplex):
    if fast is not None and not 1 <= phase - fast[0].phase <= _FAST_MAX_AGE:
        fast = None
    if receipt is None:
        return fast, None, 0.
    if not _complete_clock(clock, phase):
        return None, None, 0.
    if _fast_clock(receipt.elapsed_s, clock, duplex):
        return (receipt, clock), None, 0.
    if not eligible or fast is None:
        return None, None, 0.
    earlier, earlier_clock = fast
    slow, quick = receipt.elapsed_s, earlier.elapsed_s
    most = max(earlier_clock.compute_s, clock.compute_s, compute_s)
    least = min(earlier_clock.compute_s, clock.compute_s, compute_s)
    rebound_floor = max(.030, .5 * slow, max(0., earlier_clock.gradient_residual_s) + .5 * (slow - quick))
    if (most > 2 * least or slow < max(.012, .20 * clock.compute_s)
            or slow < 4 * quick or slow - quick < max(.020, .20 * most)
            or clock.gradient_residual_s < rebound_floor or gradient_s < rebound_floor):
        return None, None, 0.
    if _quiet_ack(earlier_clock) and clock.gradient_residual_s >= 4 * clock.ack_residual_s:
        return None, 1, 0.
    if (duplex and _stable_ack(clock.previous_ack_s, clock.ack_residual_s)
            and _stable_ack(earlier_clock.ack_residual_s, clock.ack_residual_s)):
        return None, 1, max(earlier_clock.ack_residual_s, clock.previous_ack_s, clock.ack_residual_s)
    return None, None, 0.


def _early_two(receipts, clock, gradient_s, phase, duplex):
    if not _complete_clock(clock, phase) or any(receipt is None for receipt in receipts):
        return None, 0.
    group = 1 if receipts[0].elapsed_s >= receipts[1].elapsed_s else 2
    slow, fast = receipts[group - 1].elapsed_s, receipts[2 - group].elapsed_s
    threshold = max(.030, .5 * slow)
    if (fast > max(.006, .10 * clock.compute_s) or slow < max(.012, .20 * clock.compute_s)
            or slow < 4 * fast or slow - fast < .020
            or clock.gradient_residual_s < threshold or gradient_s < threshold):
        return None, 0.
    if clock.gradient_residual_s >= 4 * clock.ack_residual_s:
        return group, 0.
    if duplex and _stable_ack(clock.previous_ack_s, clock.ack_residual_s):
        return group, max(clock.previous_ack_s, clock.ack_residual_s)
    return None, 0.


@dataclass(frozen=True, slots=True)
class Decision:
    phase: int
    delays: tuple[float, ...]
    early: int | None
    common_tail_s: float
    _states: tuple[_Estimate, ...] = field(repr=False)
    _fast: tuple[Receipt, RootClock] | None = field(repr=False)
    _owner: object = field(repr=False, compare=False)

    @property
    def confirmed_slow(self):
        return (len(self._states) == 1 and self._states[0].slow
                and self._states[0].phase == self.phase - 1)

    @property
    def single_raw(self):
        return self._states[0]

class Dispatch:
    """Bounded root policy for one or two remote representatives."""

    def __init__(self, groups, raw_bytes, *, verified_native, duplex=False):
        layout = _layout(groups)
        if verified_native is not True or not supported_size(raw_bytes) or layout is None:
            raise ValueError("Unsupported grouped uplink dispatch")
        self.raw_bytes = raw_bytes
        self._transfer_floor = _large_transfer_floor(raw_bytes)
        self.duplex = duplex is True
        self._states = (_Estimate(),) * (len(layout) - 1)
        self._single_early = tuple(map(len, layout)) == (2, 2)
        self._fast = None
        self._phase = -1
        self._owner = object()

    def prepare(self, phase, offers, full_raw, *, prior_clock, compute_s, gradient_residual_s, precedence=False,
                compressed=False, verified_dual_few2=False):
        """Stage this result's next-step budget. Do not advance memory before all ACKs."""
        if not _phase(phase) or phase != self._phase + 1:
            raise ValueError("Out of order grouped uplink dispatch")
        if len(offers) != len(self._states) or len(full_raw) != len(self._states):
            raise ValueError("Unexpected grouped uplink representative count")
        if compressed:
            if len(self._states) != 1 or full_raw[0] is not False or offers[0] is not None:
                raise ValueError("Compressed grouped upload cannot confirm a raw transfer")
            # Preserve the raw estimates but omit a new budget and discard the fast baseline.
            return Decision(phase, (0., 0.), None, 0., self._states, None, self._owner)
        previous = phase - 1
        previous_compute = _clock_compute(prior_clock, previous)
        receipts, states = [], []
        fast = self._fast
        for header, complete, state in zip(offers, full_raw, self._states, strict=True):
            receipt = decode_receipt(header, previous, self.raw_bytes) if complete is True else None
            retain = verified_dual_few2 is True and complete is False and header is None
            if (complete is not True and not retain
                    or header is not None and (receipt is None or previous_compute is None)):
                state, receipt, fast = _Estimate(), None, None
            receipts.append(receipt)
            states.append(_observe(state, receipt, previous_compute, transfer_floor=self._transfer_floor))
        delays = [0.] + [_allowance(state, phase + 1) for state in states]
        eligible = (previous >= 2 and not any(delays) and precedence is False and all(item is True for item in full_raw)
                    and _seconds(compute_s) and compute_s > 0 and _seconds(gradient_residual_s, -_MAX_SECONDS))
        early, tail = None, 0.
        if self._single_early:
            fast, early, tail = _early_one(fast, receipts[0], prior_clock, compute_s, gradient_residual_s,
                                           eligible, previous, self.duplex)
        elif eligible and len(states) == 2:
            early, tail = _early_two(receipts, prior_clock, gradient_residual_s, previous, self.duplex)
        if early is not None:
            delays[early] = receipts[early - 1].elapsed_s
        return Decision(phase, tuple(delays), early, tail, tuple(states), fast, self._owner)

    def commit(self, decision):
        if (type(decision) is not Decision or decision._owner is not self._owner
                or decision.phase != self._phase + 1):
            raise ValueError("Out of order grouped uplink decision commit")
        self._states, self._fast, self._phase = decision._states, decision._fast, decision.phase

    @property
    def single_raw(self):
        return self._states[0]

    def retained_raw_delay(self, planned_phase):
        """Use the ordinary expiry window without treating compressed data as a RAW receipt."""
        return _allowance(self.single_raw, planned_phase)


def _within_limits(total, phase, rates, floors, capacities):
    counts = floors.copy()
    remaining = total - sum(floors)
    room = [capacity - floor for capacity, floor in zip(capacities, floors, strict=True)]
    open_ranks = [i for i, available in enumerate(room) if available]
    while remaining > 0 and open_ranks:
        speed = sum(rates[i] for i in open_ranks)
        quotas = {i: remaining * rates[i] / speed for i in open_ranks}
        limited = {i for i in open_ranks if quotas[i] >= room[i]}
        if limited:
            for i in limited:
                counts[i] += room[i]
                remaining -= room[i]
            open_ranks = [i for i in open_ranks if i not in limited]
            continue
        for i in open_ranks:
            whole = int(quotas[i])
            counts[i] += whole
            remaining -= whole
        order = sorted(open_ranks, key=lambda i: (-(quotas[i] % 1), (i - phase) % len(rates)))
        for i in order[:remaining]:
            counts[i] += 1
        break
    return counts


def apply(total, phase, rates, groups, delays, base, caps=None, *, common_tail_s=0.):
    """Reassign samples only when the modeled latest upload improves, keeping lane floors."""
    if not delays or not any(delays):
        return base
    layout = _layout(groups)
    n = len(rates)
    if (layout is None or len(delays) != len(layout) or delays[0] != 0 or not all(_seconds(t) for t in delays)
            or not _seconds(common_tail_s)
            or n != sum(map(len, layout)) or type(total) is not int or not n <= total <= sys.maxsize
            or not _phase(phase) or len(base) != n or any(type(count) is not int or count <= 0 for count in base)
            or sum(base) != total or any(type(rate) not in (int, float) or not 0 < rate <= sys.maxsize for rate in rates)):
        return base
    if caps is None:
        caps = (1,) * n
    if len(caps) != n or any(type(cap) is not int or cap <= 0 for cap in caps):
        return base

    lane_delays = [0.] * n
    for ranks, elapsed in zip(layout, delays, strict=True):
        for rank in ranks:
            lane_delays[rank] = elapsed
    floors = [min(count, cap) for count, cap in zip(base, caps, strict=True)]

    def latest(counts):
        return max(delay + count / rate for count, rate, delay in zip(counts, rates, lane_delays, strict=True))

    ordinary = latest(base)
    lower = latest(floors)
    # Every rank pays the application tail after the last gradient arrives.
    minimum_gain = max(.002, .01 * (ordinary + common_tail_s))
    if not isfinite(ordinary) or ordinary - lower < minimum_gain:
        return base

    def fit(deadline):
        capacity = []
        for floor, delay, rate in zip(floors, lane_delays, rates, strict=True):
            slots = (deadline - delay) * rate + 1e-8
            capacity.append(total if slots >= total else max(floor, int(slots)))
        return capacity

    # This lower bound is exact whenever the floors' own latest time fits the full batch.
    capacity = fit(lower)
    if sum(capacity) < total:
        upper = ordinary
        for _ in range(40):
            middle = lower + (upper - lower) / 2
            if sum(fit(middle)) >= total:
                upper = middle
            else:
                lower = middle
        capacity = fit(upper)
        if sum(capacity) < total:
            return base
    chosen = _within_limits(total, phase, rates, floors, capacity)
    if (sum(chosen) != total or any(not lo <= count <= hi for count, lo, hi in zip(chosen, floors, capacity, strict=True))
            or ordinary - latest(chosen) < minimum_gain):
        return base
    return chosen


def tail_context(offers, groups, rank, early_group):
    """Validate an executed full M5 width and the lanes' common next shape."""
    if rank is None or type(early_group) is not int or not 0 < early_group < len(groups) or rank not in groups[early_group]:
        return None
    lengths = set()
    cap = None
    for group, items in zip(groups, offers, strict=True):
        if not isinstance(items, list) or len(items) != len(group):
            return None
        for lane, item in zip(group, items, strict=True):
            if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                    or not 0 < item[0] <= sys.maxsize):
                return None
            length, width = item
            lengths.add(length)
            if lane == rank:
                if type(width) is not int or not 0 < width <= sys.maxsize:
                    return None
                cap = width
            elif width is not None:
                return None
    return [rank, lengths.pop(), cap] if len(lengths) == 1 else None


def prioritize_m5_cap(phase, rates, groups, delays, counts, caps, rank, observed_cap):
    """Reduce callbacks on an early, critical M5 uplink and bound its CPU peer's share."""
    cap = caps[rank]
    if cap != observed_cap or not cap < counts[rank] < 2 * cap:
        return counts
    lane_delay = [0.] * len(counts)
    paced = ()
    for members, delay in zip(groups, delays, strict=True):
        if rank in members and delay > 0:
            paced = members
        for lane in members:
            lane_delay[lane] = delay
    if len(paced) != 2:
        return counts
    peer = next(lane for lane in paced if lane != rank)
    arrival = [delay + rows / speed for rows, speed, delay in zip(counts, rates, lane_delay, strict=True)]
    if max(arrival[rank], arrival[peer]) <= max((value for lane, value in enumerate(arrival) if lane not in paced), default=0.):
        return counts
    total = sum(counts)
    limit = max(arrival)

    def refill(peer_count):
        trial = counts.copy()
        trial[rank], trial[peer] = cap, peer_count
        deadline = max(delay + rows / speed for rows, speed, delay in zip(trial, rates, lane_delay, strict=True))
        room = [max(rows, min(total, int(deadline * speed + 1e-8))) if delay == 0. else rows
                for rows, speed, delay in zip(trial, rates, lane_delay, strict=True)]
        if sum(room) < total:
            return counts
        filled = _within_limits(total, phase, rates, trial, room)
        latest = max(delay + rows / speed for rows, speed, delay in zip(filled, rates, lane_delay, strict=True))
        return filled if sum(filled) == total and latest <= limit + 1e-9 else counts

    # Only a peer already at one CPU microbatch may release its bounded share.
    # The EWMA gives a projection, not a measured sub-microbatch runtime.
    cpu_fit = max(1, min(counts[peer], int((cap / rates[rank]) * rates[peer])))
    if counts[peer] <= caps[peer] and cpu_fit < counts[peer]:
        with_headroom = refill(cpu_fit)
        if with_headroom is not counts:
            return with_headroom
    return refill(counts[peer])
