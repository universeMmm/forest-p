"""Lease streamed FP32 compression using acknowledged training-step timings."""

from dataclasses import dataclass, replace


RAW = "raw"
FEW1 = "few1"
_LEASE_STEPS = 4
_COOLDOWN_STEPS = 4
_MAX_REFERENCE_AGE = 8
_REPROBE_STEPS = 12
_MIN_GAIN_S = .015
_MIN_GAIN_RATIO = .03
_MAX_SECONDS = 86_400


def supported_size(raw_bytes):
    return type(raw_bytes) is int and (64 << 20) < raw_bytes <= (128 << 20) and raw_bytes % 4 == 0


@dataclass(frozen=True, slots=True)
class Sample:
    """One prior transfer after peer and root agree on mode, bytes and checksum.

    The root clocks share the same training-step start. ``root_s`` ends when
    the gradient is ready and ``ack_s`` ends when application is acknowledged.
    Sender publication time includes encoding. The optional RAW transfer time
    is used only to estimate whether a new probe can repay its codec work.
    A periodic weight refresh can delay the ACK independently of the gradient.
    """

    phase: int
    mode: str
    raw_bytes: int
    wire_bytes: int
    publish_s: float
    encode_s: float = 0.0
    decode_s: float = 0.0
    root_s: float | None = None
    context: tuple | str | None = None
    raw_transfer_s: float | None = None
    ack_s: float | None = None
    local_ready_s: float | None = None
    local_placement: tuple[tuple[int, int], ...] | None = None
    periodic_weight_refresh: bool = False


def _seconds(value):
    return type(value) in (int, float) and 0 <= value <= _MAX_SECONDS


def _valid_local(sample):
    placement = sample.local_placement
    if placement is None:
        return sample.local_ready_s is None
    return (type(placement) is tuple and bool(placement)
            and all(type(lane) is tuple and len(lane) == 2
                    and all(type(size) is int and size > 0 for size in lane) for lane in placement)
            and _seconds(sample.local_ready_s) and 0 < sample.local_ready_s <= sample.root_s)


def _valid(sample, phase, expected_mode, raw_bytes):
    if (type(sample) is not Sample or type(sample.phase) is not int or sample.phase != phase
            or sample.mode != expected_mode or type(sample.raw_bytes) is not int
            or sample.raw_bytes != raw_bytes or type(sample.wire_bytes) is not int
            or not _seconds(sample.publish_s) or not sample.publish_s
            or not _seconds(sample.encode_s) or not _seconds(sample.decode_s)
            or not _seconds(sample.root_s) or not _seconds(sample.ack_s)
            or not 0 < sample.root_s <= sample.ack_s
            or type(sample.periodic_weight_refresh) is not bool
            or not _valid_local(sample)
            or type(sample.context) not in (tuple, str, type(None))):
        return False
    if sample.mode == RAW:
        return (sample.wire_bytes == raw_bytes and not sample.encode_s and not sample.decode_s
                and (sample.raw_transfer_s is None
                     or _seconds(sample.raw_transfer_s) and 0 < sample.raw_transfer_s <= sample.publish_s))
    # FEW1 retains sign/mantissa bytes, even at its most compact. A nearly
    # incompressible frame may exceed RAW by its per-block record markers.
    return (raw_bytes * 3 // 4 <= sample.wire_bytes <= raw_bytes + 1024
            and sample.raw_transfer_s is None and 0 < sample.encode_s <= sample.publish_s
            and sample.decode_s > 0)


def _link_time(raw):
    elapsed = raw.raw_transfer_s if raw.raw_transfer_s is not None else raw.publish_s
    return min(elapsed, raw.root_s)


def _comparable_local(before, after):
    left, right = before.local_placement, after.local_placement
    if left == right:
        return True
    # Permit a modest local rebalance only when both observed root clocks
    # are dominated by waiting for the same remote workload.
    return (left is not None and right is not None and len(left) == len(right)
            and before.root_s >= 4 * before.local_ready_s and after.root_s >= 4 * after.local_ready_s
            and all(a_cap == b_cap and abs(a_rows - b_rows) <= 2 * a_cap
                    for (a_rows, a_cap), (b_rows, b_cap) in zip(left, right)))


def _local_gain(raw, other):
    if raw.local_placement == other.local_placement:
        return 0.
    return max(0., raw.local_ready_s - other.local_ready_s)


def _raw_reference(previous, sample):
    if previous is None or sample is None:
        return None
    if any(old.context != sample.context or not _comparable_local(old, sample)
           or max(old.root_s, sample.root_s) > 1.35 * min(old.root_s, sample.root_s)
           or max(old.ack_s, sample.ack_s) > 1.35 * min(old.ack_s, sample.ack_s) for old in previous):
        return None
    # Retain each measurement so local-ready corrections use the same
    # sample as the associated gradient-ready and ACK clocks.
    return (*previous, sample)


def _fastest(reference):
    return min(reference, key=lambda raw: raw.root_s) if reference else None


def _promising(raw, last_wide):
    if last_wide is None:
        # Prior for discovery only. It budgets about 180 ms for a 79 MB
        # frame, plus an explicit minimum gain, before spending a trial.
        saving = .13
        compute = raw.raw_bytes / (420 << 20)
    else:
        saving = 1.0 - last_wide.wire_bytes / raw.raw_bytes
        compute = last_wide.encode_s + last_wide.decode_s
    return _link_time(raw) * saving > 1.15 * compute + _MIN_GAIN_S


def _slower(raw, rejected):
    if rejected is None or rejected.context != raw.context or not _comparable_local(raw, rejected):
        return False
    return raw.root_s - _local_gain(raw, rejected) >= 1.24 * rejected.root_s


def _payoff(reference, wide, phase):
    if reference is None or wide is None or phase + 1 - wide.phase > _MAX_REFERENCE_AGE:
        return "missing_reference"
    if any(phase + 1 - raw.phase > _MAX_REFERENCE_AGE for raw in reference):
        return "missing_reference"
    if any(wide.context != raw.context for raw in reference):
        return "context_changed"
    if wide.wire_bytes >= .95 * wide.raw_bytes:
        return "insufficient_reduction"
    if not all(_comparable_local(raw, wide) for raw in reference):
        return "local_work_changed"
    if wide.root_s * wide.raw_bytes / wide.wire_bytes < .72 * min(raw.root_s for raw in reference):
        return "link_recheck"
    ack_gain = True
    for raw in reference:
        adjustment = _local_gain(raw, wide)
        if wide.root_s + adjustment > raw.root_s - max(_MIN_GAIN_S, _MIN_GAIN_RATIO * raw.root_s):
            return "no_gain"
        if wide.ack_s + adjustment > raw.ack_s - max(_MIN_GAIN_S, _MIN_GAIN_RATIO * raw.ack_s):
            ack_gain = False
    return "gain" if ack_gain else "no_ack_gain"


@dataclass(frozen=True, slots=True)
class OnlinePolicy:
    """Lease compression only after a probe repays its actual stage cost."""

    raw_bytes: int
    phase: int = -1
    reason: str = "initial_raw"
    _state: str = "search"
    _previous_mode: str = RAW
    _raw: Sample | None = None
    _reference: tuple[Sample, ...] | None = None
    _wide: Sample | None = None
    _until: int = -1
    _retry_after: int = -1
    _last_probe: int = -1
    _rejected: Sample | None = None
    _context: tuple | str | None = None

    def __post_init__(self):
        if not supported_size(self.raw_bytes):
            raise ValueError("Unsupported FEW1 FP32 frame size")

    @property
    def mode(self):
        return FEW1 if self._state in ("trial", "lease") else RAW

    def advance(self, phase, sample=None, *, eligible=True, context=None):
        """Stage the next decision. The caller keeps it only after this step commits."""
        if type(phase) is not int or phase != self.phase + 1:
            raise ValueError("Out of order online FEW1 decision")
        if type(context) not in (tuple, str, type(None)):
            raise ValueError("Invalid FEW1 workload context")
        state = replace(self, phase=phase, _previous_mode=self.mode, _context=context)
        changed = context is not None and self._context is not None and context != self._context
        if eligible is not True or changed:
            return replace(state, _state="search", reason="context_changed" if changed else "ineligible",
                           _raw=None, _reference=None, _wide=None, _rejected=None,
                           _retry_after=max(self._retry_after, phase + 1))
        if (not _valid(sample, phase - 1, self._previous_mode, self.raw_bytes)
                or context is not None and sample.context != context):
            sample = None
        raw = sample if sample is not None and sample.mode == RAW else None
        wide = sample if sample is not None and sample.mode == FEW1 else None

        if self._state == "trial":
            # A trial's receipt arrives with the following RAW bridge.
            reference = _raw_reference(self._reference, raw)
            return replace(state, _state="await_trial", reason="await_trial_receipt",
                           _reference=reference)

        if self._state in ("await_trial", "confirm_trial", "lease"):
            reference = self._reference
            candidate = wide if wide is not None else self._wide
            if raw is not None and self._state != "await_trial":
                reference = _raw_reference(reference, raw)
            # The decision requires the trial receipt and a comparable RAW
            # observation on each side. A missing receipt expires a lease.
            if sample is None or self._state == "await_trial" and wide is None:
                result = "missing_receipt"
            else:
                result = _payoff(reference, candidate, phase)
                if result == "gain" and raw is not None:
                    result = _payoff((raw,), candidate, phase)
                    reference = (raw,)
            if result != "gain":
                if (result == "no_ack_gain" and self._state == "lease" and phase < self._until
                        and wide is not None and wide.periodic_weight_refresh and self._wide is not None
                        and not self._wide.periodic_weight_refresh and self._wide.phase + 1 == wide.phase):
                    # Keep the adjacent clean comparison and the existing review date.
                    return replace(state, reason="weight_refresh_ack_deferred")
                # The first RAW observation in a slower regime cannot confirm
                # the old probe. Keep the earlier baseline so a second RAW
                # observation can establish a change and support a new probe.
                prior = _fastest(self._reference)
                slower_bracket = raw is not None and reference is None and _slower(raw, prior)
                rejected = prior if slower_bracket else raw or prior
                cooldown = _COOLDOWN_STEPS - 1 if slower_bracket else _COOLDOWN_STEPS
                reason = "slower_raw_bracket" if slower_bracket else result
                return replace(state, _state="search", reason=reason, _raw=raw,
                               _reference=None, _wide=candidate, _retry_after=phase + cooldown,
                               _rejected=rejected)
            if self._state == "await_trial":
                return replace(state, _state="confirm_trial", reason="await_raw_confirmation",
                               _reference=reference, _wide=candidate)
            if self._state == "lease" and phase >= self._until:
                return replace(state, _state="review", reason="lease_raw_review", _raw=None,
                               _reference=None, _wide=candidate)
            until = phase + _LEASE_STEPS if self._state == "confirm_trial" else self._until
            return replace(state, _state="lease", reason="profitable_lease",
                           _reference=reference, _wide=candidate, _until=until)

        consecutive = self._raw is not None and raw is not None and self._raw.phase + 1 == raw.phase
        reference = _raw_reference((self._raw,), raw) if consecutive else None
        baseline = _fastest(reference)
        cost = wide if wide is not None else self._wide
        if self._state == "review" and baseline is not None:
            if _payoff(reference, cost, phase) == "gain":
                return replace(state, _state="lease", reason="renewed_lease", _raw=None,
                               _reference=reference, _wide=cost, _until=phase + _LEASE_STEPS)
            return replace(state, _state="search", reason="raw_review_stop", _raw=raw,
                           _reference=None, _retry_after=phase + _COOLDOWN_STEPS,
                           _wide=cost, _rejected=baseline)
        if self._state == "review" and (cost is None or phase - cost.phase > _MAX_REFERENCE_AGE):
            state = replace(state, _state="search")

        if (cost is not None and (raw is not None and cost.context != raw.context
                                  or phase - cost.phase > 2 * _MAX_REFERENCE_AGE)):
            cost = None
        if state._state == "search" and baseline is not None:
            # An occasional actual root-stage comparison can discover an
            # overlap gain that is invisible in a transfer-only cost model.
            discover = self._last_probe < 0 or phase - self._last_probe >= _REPROBE_STEPS
            changed = self._rejected is not None and baseline.context != self._rejected.context
            predicted = _slower(baseline, self._rejected) and (_promising(baseline, cost) or _promising(raw, cost))
            retry_after = self._retry_after - 2 if predicted else self._retry_after
            if phase >= retry_after and (discover or changed or predicted):
                reason = "cost_supported_probe" if predicted else "evidence_probe"
                return replace(state, _state="trial", reason=reason,
                               _raw=None, _reference=reference, _wide=cost, _last_probe=phase)
        reason = "collect_raw" if baseline is None else "raw_backoff"
        return replace(state, reason=reason, _raw=raw, _wide=cost)
