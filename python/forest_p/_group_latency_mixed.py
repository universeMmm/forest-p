"""Two-host whole-wave solver for exact per-lane microbatch caps."""

from math import floor, gcd, lcm
import sys

from . import _group_latency_balance as balance


def _valid_caps(caps):
    return (isinstance(caps, (tuple, list)) and len(caps) == 4
            and all(balance._integer(cap, 1) for cap in caps))


def valid_rows(values, caps):
    return (_valid_caps(caps) and isinstance(values, (tuple, list)) and len(values) == 4
            and all(balance._integer(n, cap) for n, cap in zip(values, caps, strict=True))
            and sum(values) <= sys.maxsize)


def _pair_grid(base, slopes, caps):
    first, second = base
    first_cap, second_cap = caps
    divisor = gcd(first_cap, second_cap)
    period_waves = second_cap // divisor
    inverse = pow(first_cap // divisor, -1, period_waves) if period_waves > 1 else 0
    period_rows = first_cap * period_waves

    def split(shift):
        # Both lanes move in their host's direction and keep at least one full wave.
        low = max(min(0, shift), first_cap - first)
        high = min(max(0, shift), second + shift - second_cap)
        # first_move + second_move = shift, with each move on its own lane grid.
        residue = first_cap * ((shift // divisor * inverse) % period_waves)
        low_grid = -((residue - low) // period_rows)
        high_grid = (high - residue) // period_rows
        if low_grid > high_grid:
            return None
        total = first + second + shift
        crossing = total * (slopes[1] / sum(slopes)) - first
        left = floor((crossing - residue) / period_rows)
        moves = (residue + period_rows * min(high_grid, max(low_grid, k)) for k in (left, left + 1))
        pairs = ((first + moved, second + shift - moved) for moved in moves)
        return min(pairs, key=lambda pair: (balance._pair_cost(pair, slopes), pair))

    return divisor, split


def solve_mixed(base, slopes, *, caps, remote_residual_s, ack_tail_s):
    """Minimize the same arrival bound while preserving each lane's own remainder."""
    base = tuple(base)
    if not _valid_caps(caps):
        return balance.Plan(base, "invalid_solver_inputs")
    if all(cap == caps[0] for cap in caps):
        return balance.solve(base, slopes, cap=caps[0], remote_residual_s=remote_residual_s,
                             ack_tail_s=ack_tail_s)
    if (not valid_rows(base, caps) or len(slopes) != 4 or any(not balance._duration(s) for s in slopes)
            or not balance._duration(remote_residual_s) or not balance._duration(ack_tail_s, allow_zero=True)):
        return balance.Plan(base, "invalid_solver_inputs")

    local, remote = base[:2], base[2:]
    local_slopes, remote_slopes = slopes[:2], slopes[2:]
    local_divisor, split_local = _pair_grid(local, local_slopes, caps[:2])
    remote_divisor, split_remote = _pair_grid(remote, remote_slopes, caps[2:])

    return balance._search_shifts(
        base, local_slopes, remote_slopes, split_local, split_remote,
        stride=lcm(local_divisor, remote_divisor), remote_residual_s=remote_residual_s, ack_tail_s=ack_tail_s,
    )
