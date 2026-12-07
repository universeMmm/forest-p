"""Bound the split planner's handoff from FEW1 to fresh RAW observations."""

from . import _wide_uplink_policy as policy


_LAST_RAW_AGE = 5
_MAX_WAIT_S = 86_400
_FAST_UPLINK_BYTES_PER_SECOND = 256 << 20


def _seconds(value):
    return type(value) in (int, float) and 0 < value <= _MAX_WAIT_S


def _floor(context, placement):
    """Require the wide uplink context for one declared remote microbatch."""
    if (type(context) is not tuple or len(context) != 2 or type(placement) is not tuple
            or not placement):
        return False
    total, shapes = context
    if (type(total) is not int or total <= 0 or type(shapes) is not tuple
            or len(shapes) != len(placement) + 1):
        return False
    if any(type(shape) is not tuple or len(shape) != 2
           or any(type(size) is not int or size <= 0 for size in shape) for shape in shapes):
        return False
    if any(type(lane) is not tuple or len(lane) != 2 or type(lane[0]) is not int or lane[0] <= 0
           or type(lane[1]) is not int or lane[1] != shape[0]
           for lane, shape in zip(placement, shapes[:-1], strict=True)):
        return False
    return sum(rows for rows, _ in placement) + shapes[-1][0] == total


def _receiver_wait(phase, current, mode, raw_bytes):
    recorded_phase = getattr(current, "phase", None)
    if type(recorded_phase) is not int or recorded_phase != phase or getattr(current, "mode", None) != mode:
        return 0.
    ready, local = getattr(current, "ready", None), getattr(current, "local_ready", None)
    size, count = getattr(current, "wire_bytes", None), getattr(current, "count", None)
    if (not _seconds(ready) or not _seconds(local) or ready <= local
            or type(size) is not int or type(count) is not int or count <= 0
            or not _floor(getattr(current, "context", None), getattr(current, "local_placement", None))):
        return 0.
    decode, seal = getattr(current, "decode", None), getattr(current, "seal", None)
    if mode == policy.RAW:
        return ready - local if size == raw_bytes and type(decode) in (int, float) and decode == 0 and seal is None else 0.
    if (not raw_bytes * 3 // 4 <= size < .95 * raw_bytes or not _seconds(decode)
            or not isinstance(seal, str) or len(seal) != 64):
        return 0.
    return max(0., ready - local - decode)


def _bridge_waits(phase, prior_sample, current, *, next_mode, retired_raw_phase, retired_raw_delay,
                  retained_raw_delay, retired_raw_slow, precedence):
    """Validate adjacent FEW1 waits as the older RAW allowance expires."""
    if (precedence is not False or next_mode != policy.RAW or type(phase) is not int or phase < 1
            or retired_raw_slow is not True or type(retired_raw_phase) is not int
            or retired_raw_phase < 0 or phase - retired_raw_phase != _LAST_RAW_AGE
            or type(retained_raw_delay) not in (int, float) or retained_raw_delay != 0
            or not _seconds(retired_raw_delay) or type(prior_sample) is not policy.Sample):
        return None
    raw_bytes = prior_sample.raw_bytes
    if not policy.supported_size(raw_bytes) or not policy._valid(prior_sample, phase - 1, policy.FEW1, raw_bytes):
        return None
    current_wait = _receiver_wait(phase, current, policy.FEW1, raw_bytes)
    if (not current_wait or current.context != prior_sample.context
            or not _floor(prior_sample.context, prior_sample.local_placement)
            or prior_sample.wire_bytes >= .95 * raw_bytes):
        return None
    if any(abs(now_rows - last_rows) > 2 * cap
           for (now_rows, cap), (last_rows, _) in zip(current.local_placement, prior_sample.local_placement, strict=True)):
        return None
    previous_wait = prior_sample.root_s - prior_sample.local_ready_s - prior_sample.decode_s
    minimum, maximum = sorted((previous_wait, current_wait))
    if minimum <= 0 or maximum > 1.35 * minimum:
        return None
    return minimum, maximum


def bridge_delay(phase, prior_sample, current, *, next_mode, retired_raw_phase, retired_raw_delay,
                 retained_raw_delay, retired_raw_slow, precedence=False):
    """Give the first RAW probe a bounded split from corroborated slow FEW1 evidence.

    The previous FEW1 sample has already passed publication matching and the
    application barrier. The current result's decision still commits through
    the normal barrier. The delay never enters the RAW sender estimator.
    """
    waits = _bridge_waits(phase, prior_sample, current, next_mode=next_mode, retired_raw_phase=retired_raw_phase,
                          retired_raw_delay=retired_raw_delay, retained_raw_delay=retained_raw_delay,
                          retired_raw_slow=retired_raw_slow, precedence=precedence)
    if waits is None:
        return 0.
    observed_wait = waits[0]
    if observed_wait < max(.5 * retired_raw_delay, 2 * current.local_ready, 2 * prior_sample.local_ready_s):
        return 0.
    return min(retired_raw_delay, observed_wait)


def _slow_floor(raw_bytes, local_ready):
    return max(raw_bytes / _FAST_UPLINK_BYTES_PER_SECOND, 2 * local_ready)


def recovered_bridge_delay(phase, prior_sample, current, *, next_mode, retired_raw_phase, retired_raw_delay,
                           retained_raw_delay, retired_raw_slow, precedence=False):
    """Use fresh FEW1 exposure for the first RAW split after a link recovery."""
    waits = _bridge_waits(phase, prior_sample, current, next_mode=next_mode, retired_raw_phase=retired_raw_phase,
                          retired_raw_delay=retired_raw_delay, retained_raw_delay=retained_raw_delay,
                          retired_raw_slow=retired_raw_slow, precedence=precedence)
    if waits is None:
        return 0.
    minimum, maximum = waits
    local_ready = max(prior_sample.local_ready_s, current.local_ready)
    # The observed wait must still exceed local preparation. The split
    # solver determines whether that wait warrants changing the placement.
    if (minimum < max(prior_sample.raw_bytes / _FAST_UPLINK_BYTES_PER_SECOND, local_ready)
            or maximum > min(.60 * retired_raw_delay, retired_raw_delay - .30)):
        return 0.
    return minimum


def observation_delay(phase, current, *, bridge_phase, bridge_context, raw_bytes, precedence=False):
    """Use the current RAW root wait while the ordered RAW receipts catch up."""
    if (precedence is not False or type(phase) is not int or type(bridge_phase) is not int or bridge_phase < 0
            or phase - bridge_phase not in (1, 2) or not policy.supported_size(raw_bytes)):
        return 0.
    wait = _receiver_wait(phase, current, policy.RAW, raw_bytes)
    if not wait or current.context != bridge_context:
        return 0.
    return wait if wait >= _slow_floor(raw_bytes, current.local_ready) else 0.
