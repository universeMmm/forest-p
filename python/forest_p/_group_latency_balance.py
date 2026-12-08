"""Private cap-grid prototype for two-host, four-lane RAW training.

The first two lanes share the root host and the last two share the remote
host. Feed completed phases to OnlinePolicy.commit after the collective ACK.
Call OnlinePolicy.plan with the ordinary next split, before running that phase.
"""

from dataclasses import dataclass, replace
from math import floor
import sys


Rows = tuple[int, int, int, int]
Times = tuple[float, float, float, float]
CAPABILITY = "group_latency_balance_v1"
CONTEXT_CAPABILITY = "group_latency_context_v2"
MIXED_CAPABILITY = "group_latency_mixed_caps_v3"
DUAL_GPU_CAPABILITY = "group_latency_dual_gpu_v1"
OBSERVATION = "group_latency_observation_v1"
MAX_SHIFT = 192
ROWS_PER_SHIFT_ROW = 40  # At most 2.5% of a batch moves between hosts.
MIN_MANIFEST_WAIT_S = .020
MIN_GAIN_S = .020
MAX_CLOCK_S = 86_400
MAX_RECEIPT_AGE = 3
MAX_CONTEXTS = 4
MAX_CONTEXT_AGE = 6
MAX_LATEST_CONTEXT_AGE = 4
MAX_RESIDUAL_RATIO = 1.25


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= sys.maxsize


def _duration(value, *, allow_zero=False):
    return (type(value) in (int, float) and 0 <= value <= MAX_CLOCK_S
            and (allow_zero or value > 0))


def _rows(values, cap):
    return (isinstance(values, (tuple, list)) and len(values) == 4 and _integer(cap, 1)
            and all(_integer(n, cap) for n in values) and sum(values) <= sys.maxsize)


@dataclass(frozen=True, slots=True)
class RawReceipt:
    phase: int
    body_bytes: int
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class Observation:
    phase: int
    counts: Rows
    times_s: Times
    cap: int
    sequence_length: int
    next_sequence_length: int | None
    raw_bytes: int
    pack_to_last_read_s: float
    manifest_wait_s: float
    ack_tail_s: float
    receipt: RawReceipt | None = None
    full_raw: bool = True
    precedence: bool = False

    @property
    def context(self):
        return sum(self.counts), self.cap, self.sequence_length, self.raw_bytes

    @property
    def slopes(self):
        return tuple(seconds / n for n, seconds in zip(self.counts, self.times_s, strict=True))

    @property
    def residual_s(self):
        return max(0., self.pack_to_last_read_s + max(self.times_s[:2]) - max(self.times_s[2:]))


@dataclass(frozen=True, slots=True)
class MixedObservation(Observation):
    cap: Rows


@dataclass(frozen=True, slots=True)
class Plan:
    counts: Rows
    reason: str
    source_phases: tuple[int, ...] = ()
    receipt_phase: int | None = None
    remote_residual_s: float | None = None
    ordinary_arrival_s: float | None = None
    chosen_arrival_s: float | None = None

    @property
    def emitted(self):
        return self.reason == "bounded_skew"


def _pair_cost(rows, slopes):
    return max(rows[0] * slopes[0], rows[1] * slopes[1])


def _balanced_pair(base, slopes, shift, cap):
    """Find the two feasible grid points nearest the equal-time crossing."""
    first, second = base
    waves = shift // cap
    low = max(min(0, waves), -((first - cap) // cap))
    high = min(max(0, waves), (second + shift - cap) // cap)
    if low > high:
        return None
    total = first + second + shift
    crossing = total * (slopes[1] / sum(slopes))
    left = floor((crossing - first) / cap)
    options = (first + cap * min(high, max(low, k)) for k in (left, left + 1))
    return min(((n, total - n) for n in options), key=lambda pair: (_pair_cost(pair, slopes), pair))


def _search_shifts(base, local_slopes, remote_slopes, split_local, split_remote, *,
                   stride, remote_residual_s, ack_tail_s):
    """Score feasible host shifts and retain the ordinary split below the gain floor."""
    def arrival(a, b):
        return max(_pair_cost(a, local_slopes), _pair_cost(b, remote_slopes) + remote_residual_s)

    ordinary = arrival(base[:2], base[2:])
    limit = min(MAX_SHIFT, sum(base) // ROWS_PER_SHIFT_ROW) // stride * stride
    if not limit:
        return Plan(base, "no_whole_wave_budget", remote_residual_s=remote_residual_s,
                    ordinary_arrival_s=ordinary, chosen_arrival_s=ordinary)
    best, chosen = (ordinary, 0), base
    for shift in range(-limit, limit + 1, stride):
        if not shift:
            continue
        a = split_local(shift)
        b = split_remote(-shift)
        if a is None or b is None:
            continue
        score = arrival(a, b), abs(shift)
        if score < best:
            best, chosen = score, a + b
    useful = ordinary - best[0] >= max(MIN_GAIN_S, .01 * (ordinary + ack_tail_s))
    reason = "bounded_skew" if useful else "predicted_gain_below_floor"
    return Plan(chosen if useful else base, reason, remote_residual_s=remote_residual_s,
                ordinary_arrival_s=ordinary, chosen_arrival_s=best[0] if useful else ordinary)


def solve(base, slopes, *, cap, remote_residual_s, ack_tail_s):
    """Optimize the two-host arrival bound over signed whole-wave moves."""
    base = tuple(base)
    if (not _rows(base, cap) or len(slopes) != 4 or any(not _duration(s) for s in slopes)
            or not _duration(remote_residual_s) or not _duration(ack_tail_s, allow_zero=True)):
        return Plan(base, "invalid_solver_inputs")
    local, remote = base[:2], base[2:]
    local_slopes, remote_slopes = slopes[:2], slopes[2:]
    return _search_shifts(
        base, local_slopes, remote_slopes,
        lambda shift: _balanced_pair(local, local_slopes, shift, cap),
        lambda shift: _balanced_pair(remote, remote_slopes, shift, cap),
        stride=cap, remote_residual_s=remote_residual_s, ack_tail_s=ack_tail_s,
    )


def _invalid_reason(observation, *, contextual=False, valid_rows=_rows):
    if (observation.full_raw is not True or not _integer(observation.raw_bytes, (64 << 20) + 1)
            or observation.raw_bytes > 128 << 20):
        return "unsupported_raw_layout"
    if observation.precedence is not False:
        return "another_policy_has_precedence"
    if (not valid_rows(observation.counts, observation.cap) or type(observation.counts) is not tuple
            or type(observation.times_s) is not tuple or len(observation.times_s) != 4
            or any(not _duration(s) for s in observation.times_s)):
        return "invalid_compute_observation"
    if contextual:
        if not _integer(observation.sequence_length, 1):
            return "invalid_current_shape"
        if observation.next_sequence_length is not None and not _integer(observation.next_sequence_length, 1):
            return "invalid_target_forecast"
    elif (not _integer(observation.sequence_length, 1) or not _integer(observation.next_sequence_length, 1)
          or observation.next_sequence_length != observation.sequence_length):
        return "missing_or_changed_next_shape"
    if (not _duration(observation.pack_to_last_read_s)
            or not _duration(observation.manifest_wait_s, allow_zero=True)
            or observation.manifest_wait_s > observation.pack_to_last_read_s
            or not _duration(observation.ack_tail_s, allow_zero=True)):
        return "invalid_root_clock"
    if observation.manifest_wait_s < max(MIN_MANIFEST_WAIT_S, .5 * observation.pack_to_last_read_s):
        return "manifest_wait_not_exposed"
    if not _duration(observation.residual_s):
        return "no_positive_remote_residual"
    receipt = observation.receipt
    if receipt is not None and (type(receipt) is not RawReceipt or not _integer(receipt.phase)
                                or not 1 <= observation.phase - receipt.phase <= MAX_RECEIPT_AGE
                                or receipt.body_bytes != observation.raw_bytes or not _duration(receipt.elapsed_s)):
        return "invalid_or_stale_raw_receipt"
    return None


def offer(groups, layout, raw_bytes, *, exact):
    if (exact is True and layout is not None and groups == [[0, 1], [2, 3]]
            and _integer(raw_bytes, (64 << 20) + 1) and raw_bytes <= 128 << 20 and raw_bytes % 4 == 0):
        return [layout, raw_bytes]
    return None


def negotiate(headers, offered):
    """Select one policy for the whole group, preserving the published fallback."""
    if offered is None or len(headers) != 4 or any(header.get(CAPABILITY) != offered for header in headers):
        return None
    if all(header.get(CONTEXT_CAPABILITY) == offered for header in headers):
        if all(header.get(MIXED_CAPABILITY) == offered for header in headers):
            return MIXED_CAPABILITY
        return CONTEXT_CAPABILITY
    return CAPABILITY


def negotiate_dual_gpu(headers, offered):
    if (negotiate(headers, offered) == MIXED_CAPABILITY
            and all(header.get(DUAL_GPU_CAPABILITY) == offered for header in headers)):
        return DUAL_GPU_CAPABILITY
    return None


def make_policy(result, offered):
    """Use only the version selected in the shared, acknowledged initialization."""
    if offered is not None and result.get(CAPABILITY) == offered:
        return OnlinePolicy()
    if offered is not None and result.get(CONTEXT_CAPABILITY) == offered:
        return ContextualPolicy()
    if offered is not None and any(result.get(key) == offered for key in (MIXED_CAPABILITY, DUAL_GPU_CAPABILITY)):
        return MixedContextualPolicy()
    return None


def encode_timing(phase, pack_to_last_read, manifest_wait, previous_ack_tail, estimate):
    """Attach root-only timing to the existing result frame."""
    proof = None
    if (_integer(estimate.phase) and 1 <= phase - estimate.phase <= MAX_RECEIPT_AGE
            and _duration(estimate.elapsed_s)):
        proof = [estimate.phase, estimate.elapsed_s]
    return [phase, pack_to_last_read, manifest_wait, previous_ack_tail, proof]


def read_observation(phase, counts, times, caps, warm, raw_bytes, timing, *, mixed=False):
    if (type(timing) is not list or len(timing) != 5 or type(timing[0]) is not int or timing[0] != phase
            or type(warm) is not dict or type(caps) is not list or len(caps) != 4):
        return None
    _, wait, manifest, previous_ack, proof = timing
    cap = caps[0]
    if any(not _integer(c, 1) for c in caps) or warm.get("caps") != caps or warm.get("cap") != cap:
        return None
    observation_type = Observation
    if any(c != cap for c in caps):
        if mixed is not True:
            return None
        cap = tuple(caps)
        observation_type = MixedObservation
    receipt = None
    if proof is not None:
        if type(proof) is not list or len(proof) != 2:
            return None
        receipt = RawReceipt(proof[0], raw_bytes, proof[1])
    return observation_type(phase, tuple(counts), tuple(times), cap, warm.get("observed_length"),
                            warm.get("next_length"), raw_bytes, wait, manifest, previous_ack, receipt)


class OnlinePolicy:
    """Retain at most two adjacent, comparable, fully acknowledged observations."""

    def __init__(self):
        self._last_phase = -1
        self._history = ()
        self._status = "collecting_observations"

    def commit(self, observation, *, acknowledged):
        if acknowledged is not True:
            return "unacknowledged"
        if (type(observation) is not Observation or not _integer(observation.phase)
                or observation.phase <= self._last_phase):
            return "out_of_order_observation"
        last = self._last_phase
        self._last_phase = observation.phase
        reason = _invalid_reason(observation)
        if reason is not None:
            self._history = ()
            self._status = reason
            return reason
        previous = self._history[-1] if self._history else None
        if previous is None:
            reason = "collecting_observations"
        elif observation.phase != last + 1 or observation.context != previous.context:
            reason = "changed_observation_context"
        elif any(max(a, b) > 1.15 * min(a, b) for a, b in zip(previous.slopes, observation.slopes, strict=True)):
            reason = "unstable_compute_rates"
        elif max(previous.residual_s, observation.residual_s) > 1.25 * min(previous.residual_s, observation.residual_s):
            reason = "unstable_remote_residual"
        self._history = (observation,) if reason is not None else (previous, observation)
        self._status = reason or "observations_stable"
        return self._status

    def skip(self, phase, reason):
        """Reset evidence from an acknowledged phase without a usable sample."""
        if not _integer(phase) or phase <= self._last_phase:
            return "out_of_order_observation"
        self._last_phase = phase
        self._history = ()
        self._status = reason
        return reason

    def plan(self, phase, ordinary_counts):
        """Only ordinary counts for this target phase are known before it runs."""
        base = tuple(ordinary_counts)
        if not _integer(phase, 1) or phase != self._last_phase + 1:
            return Plan(base, "no_adjacent_acknowledged_source")
        if len(self._history) != 2:
            return Plan(base, self._status)
        older, latest = self._history
        if not _rows(base, latest.cap) or sum(base) != sum(latest.counts):
            return Plan(base, "changed_target_batch")
        if latest.receipt is None:
            return Plan(base, "missing_fresh_raw_receipt")
        result = solve(base, latest.slopes, cap=latest.cap,
                       remote_residual_s=min(older.residual_s, latest.residual_s),
                       ack_tail_s=max(older.ack_tail_s, latest.ack_tail_s))
        return replace(result, source_phases=(older.phase, latest.phase), receipt_phase=latest.receipt.phase)


class ContextualPolicy:
    """Keep two comparable ACKed measurements for each of four exact shapes."""

    mixed_caps = False
    _observation_types = (Observation,)
    _valid_rows = staticmethod(_rows)
    _solve = staticmethod(solve)

    def __init__(self):
        self._last_phase = -1
        self._observed_cap = None
        self._current = None
        self._histories = {}
        self._status = "collecting_observations"

    def commit(self, observation, *, acknowledged):
        if acknowledged is not True:
            return "unacknowledged"
        if (type(observation) not in self._observation_types or not _integer(observation.phase)
                or observation.phase <= self._last_phase):
            return "out_of_order_observation"
        cap = observation.cap
        cap_vector_changed = (self.mixed_caps and self._observed_cap is not None and cap != self._observed_cap
                              and (type(cap) is tuple or type(self._observed_cap) is tuple))
        if observation.phase != self._last_phase + 1 or cap_vector_changed:
            self._histories.clear()
        self._last_phase = observation.phase
        self._observed_cap = cap
        self._current = None
        reason = _invalid_reason(observation, contextual=True, valid_rows=self._valid_rows)
        if reason is not None:
            if reason in ("manifest_wait_not_exposed", "no_positive_remote_residual"):
                # Other shapes can still have exposed upload time when this curve is censored.
                self._histories.pop(observation.context, None)
            else:
                self._histories.clear()
            self._status = reason
            return reason
        self._current = observation
        key = observation.context
        history = self._histories.pop(key, ())
        previous = history[-1] if history else None
        if previous is None:
            reason = "collecting_observations"
        elif observation.phase + 1 - previous.phase > MAX_CONTEXT_AGE:
            reason = "stale_target_context"
        elif any(max(a, b) > 1.15 * min(a, b) for a, b in zip(previous.slopes, observation.slopes, strict=True)):
            reason = "unstable_compute_rates"
        elif max(previous.residual_s, observation.residual_s) > MAX_RESIDUAL_RATIO * min(
                previous.residual_s, observation.residual_s):
            reason = "unstable_remote_residual"
        self._histories[key] = (observation,) if reason is not None else (previous, observation)
        if len(self._histories) > MAX_CONTEXTS:
            self._histories.pop(next(iter(self._histories)))
        self._status = reason or "observations_stable"
        return self._status

    def skip(self, phase, reason):
        """Reset evidence from an acknowledged phase without a usable sample."""
        if not _integer(phase) or phase <= self._last_phase:
            return "out_of_order_observation"
        self._last_phase = phase
        self._observed_cap = None
        self._current = None
        self._histories.clear()
        self._status = reason
        return reason

    def plan(self, phase, ordinary_counts):
        """Use only ordinary counts and the unanimous shape forecast for this phase."""
        base = tuple(ordinary_counts)
        if not _integer(phase, 1) or phase != self._last_phase + 1:
            return Plan(base, "no_adjacent_acknowledged_source")
        current = self._current
        if current is None:
            return Plan(base, self._status)
        if current.next_sequence_length is None:
            return Plan(base, "missing_target_forecast")
        total, cap, length, raw_bytes = current.context
        if not self._valid_rows(base, cap) or sum(base) != total:
            return Plan(base, "changed_target_batch")
        target = total, cap, current.next_sequence_length, raw_bytes
        history = self._histories.get(target, ())
        if len(history) != 2:
            reason = self._status if target == current.context else "collecting_target_context"
            return Plan(base, reason)
        older, latest = history
        if phase - older.phase > MAX_CONTEXT_AGE or phase - latest.phase > MAX_LATEST_CONTEXT_AGE:
            return Plan(base, "stale_target_context")
        if current.receipt is None:
            return Plan(base, "missing_fresh_raw_receipt")
        residuals = older.residual_s, latest.residual_s, current.residual_s
        residual = min(residuals)
        if length != current.next_sequence_length and max(residuals) > MAX_RESIDUAL_RATIO * residual:
            return Plan(base, "cross_context_residual_mismatch")
        result = self._solve(base, latest.slopes, cap=cap, remote_residual_s=residual,
                             ack_tail_s=max(older.ack_tail_s, latest.ack_tail_s, current.ack_tail_s))
        return replace(result, source_phases=(older.phase, latest.phase), receipt_phase=current.receipt.phase)


class MixedContextualPolicy(ContextualPolicy):
    """Apply the contextual policy on the exact ordered per-rank cap grid."""

    mixed_caps = True
    _observation_types = (Observation, MixedObservation)

    def __init__(self):
        from . import _group_latency_mixed

        super().__init__()
        self._mixed = _group_latency_mixed

    def _valid_rows(self, rows, cap):
        if type(cap) is int:
            return _rows(rows, cap)
        return type(cap) is tuple and self._mixed.valid_rows(rows, cap)

    def _solve(self, base, slopes, *, cap, remote_residual_s, ack_tail_s):
        if type(cap) is int:
            return solve(base, slopes, cap=cap, remote_residual_s=remote_residual_s, ack_tail_s=ack_tail_s)
        return self._mixed.solve_mixed(base, slopes, caps=cap, remote_residual_s=remote_residual_s,
                                       ack_tail_s=ack_tail_s)
