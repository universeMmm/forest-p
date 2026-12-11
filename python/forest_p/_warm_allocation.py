"""Negotiate and plan bounded sample reallocations using committed M5 widths."""

from dataclasses import dataclass
import sys


CAPABILITY = "warm_allocation_v1"
M5_CAPABILITY = "warm_allocation_m5"
MIXED_CAPS = "warm_allocation_mixed_caps_v1"
CAP_AGNOSTIC = "warm_allocation_cap_agnostic_v1"
GROUP_PACED = "warm_allocation_group_paced_v1"
UPLINK_FIRST = "warm_allocation_uplink_first_v1"
GROUP_BOUNDS = "warm_allocation_group_bounds_v1"
COLD_TAIL_COST = "warm_allocation_cold_tail_cost_v1"
ROOT_GROUP = "warm_allocation_root_group_v1"
_V1_RANKS = 3
_RADIUS = 4


def _positive(value):
    return type(value) is int and 0 < value <= sys.maxsize


def _counts(values):
    if (not isinstance(values, (list, tuple)) or len(values) < _V1_RANKS
            or any(type(n) is not int or n < 0 for n in values)):
        raise ValueError("Invalid warm allocation sample counts")
    return tuple(values)


def _rank(mps_rank, size):
    if type(mps_rank) is not int or not 0 <= mps_rank < size:
        raise ValueError("Invalid warm allocation M5 rank")


def mixed_caps(headers):
    """All participants use the same plan rules before selecting an extended plan."""
    return len(headers) >= _V1_RANKS and all(
        isinstance(h, dict) and type(h.get(MIXED_CAPS)) is int and h[MIXED_CAPS] == 1 for h in headers)


def group_paced(headers):
    if len(headers) != 4 or not mixed_caps(headers) or not all(h.get(GROUP_PACED) is True for h in headers):
        return False
    kinds = [h.get("device") for h in headers]
    return all(isinstance(kind, str) for kind in kinds) and [kind.partition(":")[0] for kind in kinds] == [
        "mps", "cpu", "cpu", "cpu"]


def negotiate(headers):
    """Return the one M5 rank after unanimous protocol and topology agreement."""
    if len(headers) not in (_V1_RANKS, 4) or any(not isinstance(h, dict) or type(h.get(CAPABILITY)) is not int
                                                or h[CAPABILITY] != 1 for h in headers):
        return None
    devices = [h.get("device") for h in headers]
    if any(not isinstance(device, str) for device in devices):
        return None
    kinds = [device.partition(":")[0] for device in devices]
    expected = ["cpu", "cpu", "mps"] if len(headers) == _V1_RANKS else ["cpu", "cpu", "cuda", "mps"]
    local_mps_and_cpu = group_paced(headers)
    if (sorted(kinds) != expected and not local_mps_and_cpu) or len(headers) == 4 and not mixed_caps(headers):
        return None
    rank = kinds.index("mps")
    if any(h.get(M5_CAPABILITY, False) is not (i == rank) for i, h in enumerate(headers)):
        return None
    return rank


def root_group_offer(nodes, layout_id):
    if (layout_id is not None and len(nodes) >= 5
            and tuple(i for i, node in enumerate(nodes) if node == nodes[0]) == (0, 1)):
        return layout_id


def negotiate_root_group(headers, layout_id):
    if layout_id is None or len(headers) < 5 or not mixed_caps(headers):
        return False
    kinds = [h["device"].partition(":")[0] for h in headers]
    return (kinds[:2] == ["mps", "cpu"] and all(kind in ("cpu", "cuda") for kind in kinds[2:])
            and all(h.get(ROOT_GROUP) == layout_id and h.get(CAP_AGNOSTIC) is True
                    and h.get(M5_CAPABILITY, False) is (i == 0) for i, h in enumerate(headers)))


def _waves(count, cap):
    return (count + cap - 1) // cap


def _unpack_widths(proof, count, cap):
    if (not _positive(count) or not _positive(cap)
            or not isinstance(proof, (list, tuple)) or len(proof) != 2):
        raise ValueError("Invalid warm allocation M5 widths")
    prefix, tails = proof
    if (type(prefix) is not int or not 0 <= prefix <= count // cap
            or not isinstance(tails, (list, tuple)) or len(tails) > 2
            or any(not _positive(width) or width >= cap for width in tails)
            or (len(tails) == 2 and tails[0] < tails[1])
            or prefix * cap + sum(tails) != count or prefix + len(tails) != _waves(count, cap)):
        raise ValueError("Invalid warm allocation M5 widths")
    return ([cap] if prefix else []) + list(tails)


def pack_widths(count, cap, executed_widths):
    """Convert the local planner's compact executed widths to a checked wire proof."""
    if not executed_widths:
        return None
    if (not _positive(count) or not _positive(cap) or not isinstance(executed_widths, (list, tuple))
            or any(not _positive(width) for width in executed_widths)):
        raise ValueError("Invalid warm allocation M5 widths")
    has_prefix = executed_widths[0] == cap
    tails = list(executed_widths[1:] if has_prefix else executed_widths)
    prefix = _waves(count, cap) - len(tails)
    if has_prefix != (prefix > 0):
        raise ValueError("Invalid warm allocation M5 widths")
    proof = [prefix, tails]
    if _unpack_widths(proof, count, cap) != list(executed_widths):
        raise ValueError("Invalid warm allocation M5 widths")
    return proof


def offer(counts, sequence_length, microbatch_size, next_sequence_length, widths=None):
    """Build one rank's metadata. Oversized legacy caps and lengths carry no hint."""
    return dict(counts=list(_counts(counts)), sequence_length=sequence_length if _positive(sequence_length) else None,
                cap=microbatch_size if _positive(microbatch_size) else None,
                next_sequence_length=next_sequence_length if _positive(next_sequence_length) else None,
                widths=widths)


def collect(offers, counts, mps_rank, *, pending=False, allow_mixed=False):
    """Check full selections before the optimizer step and return shared evidence."""
    selected = _counts(counts)
    _rank(mps_rank, len(selected))
    if not isinstance(offers, (list, tuple)) or len(offers) != len(selected):
        raise ValueError("Invalid warm allocation offers")
    sequences, caps, next_lengths = [], [], []
    observed_length, observed_widths = None, []
    for rank, supplied in enumerate(offers):
        if supplied is None and not pending:
            continue
        if not isinstance(supplied, dict) or _counts(supplied.get("counts")) != selected:
            raise ValueError("Workers disagree on the warm allocation sample plan")
        length, cap, next_length = (supplied.get(key) for key in ("sequence_length", "cap", "next_sequence_length"))
        if any(value is not None and not _positive(value) for value in (length, cap, next_length)):
            raise ValueError("Invalid warm allocation sequence length or microbatch cap")
        sequences.append(length)
        caps.append(cap)
        next_lengths.append(next_length)
        proof = supplied.get("widths")
        if proof is not None:
            if rank != mps_rank or length is None:
                raise ValueError("Unexpected warm allocation M5 widths")
            observed_widths = _unpack_widths(proof, selected[rank], cap)
            observed_length = length
    common = (bool(observed_widths) and len(sequences) == len(selected) and _positive(sum(selected))
              and len(set(sequences)) == len(set(next_lengths)) == 1
              and None not in (sequences[0], next_lengths[0]) and None not in caps and min(selected) > 0)
    old_plan = common and len(selected) == _V1_RANKS and len(set(caps)) == 1
    result = dict(observed_length=observed_length, observed_widths=observed_widths,
                  next_length=next_lengths[0] if old_plan else None, cap=caps[0] if old_plan else None)
    if allow_mixed and common and not old_plan:
        result.update(next_length=next_lengths[0], cap=caps[mps_rank], caps=caps)
    return result


def _all_known(count, cap, known):
    full, tail = divmod(count, cap)
    if not tail or tail in known:
        return not full or cap in known
    if not full or full > 1 and cap not in known:
        return False
    total = cap + tail
    return any(total - width in known for width in known)


def _cpu_share(total, first, second):
    weight = first + second
    low, remainder = divmod(total * first, weight)
    twice = 2 * remainder
    return low + int(twice > weight or twice == weight and low % 2 != 0)


def choose(counts, cap, known, mps_rank):
    """Replace a cold M5 shard if nearby known widths fit the existing wave bounds."""
    counts = _counts(counts)
    _rank(mps_rank, len(counts))
    if len(counts) != _V1_RANKS:
        return None
    total = sum(counts)
    if not _positive(cap) or not _positive(total) or min(counts) <= 0 or not known:
        return None
    known = {width for width in known if _positive(width) and width <= cap}
    gpu = counts[mps_rank]
    if not known or _all_known(gpu, cap, known):
        return None
    first, second = (i for i in range(_V1_RANKS) if i != mps_rank)
    gpu_waves = _waves(gpu, cap)
    cpu_waves = _waves(counts[first], cap), _waves(counts[second], cap)
    candidates = []
    for rows in range(max(1, gpu - _RADIUS), min(total - 2, gpu + _RADIUS) + 1):
        if _waves(rows, cap) != gpu_waves or not _all_known(rows, cap, known):
            continue
        cpu0 = _cpu_share(total - rows, counts[first], counts[second])
        cpu1 = total - rows - cpu0
        if min(cpu0, cpu1) > 0 and _waves(cpu0, cap) <= cpu_waves[0] and _waves(cpu1, cap) <= cpu_waves[1]:
            candidates.append((abs(rows - gpu), rows, cpu0, cpu1))
    if not candidates:
        return None
    _, rows, cpu0, cpu1 = min(candidates)
    selected = [0] * _V1_RANKS
    selected[mps_rank], selected[first], selected[second] = rows, cpu0, cpu1
    return tuple(selected)


def choose_mixed(counts, caps, known, mps_rank, *, peer_ranks=None, bounds=None):
    """Move at most four rows while keeping every peer's callback count bounded."""
    counts = _counts(counts)
    _rank(mps_rank, len(counts))
    if (not isinstance(caps, (list, tuple)) or len(caps) != len(counts)
            or not all(_positive(cap) for cap in caps) or not _positive(sum(counts)) or min(counts) <= 0 or not known):
        return None
    cap = caps[mps_rank]
    gpu = counts[mps_rank]
    known = {width for width in known if _positive(width) and width <= cap}
    if not known or _all_known(gpu, cap, known):
        return None
    waves = tuple(_waves(count, cap) for count, cap in zip(counts, caps))
    peers = [i for i in (range(len(counts)) if peer_ranks is None else peer_ranks) if i != mps_rank]
    limits = [(1, waves[i] * caps[i]) for i in range(len(counts))]
    if bounds is not None:
        for rank, (lower, upper) in bounds.items():
            limits[rank] = (lower, min(upper, limits[rank][1]))
    gpu_lower, gpu_upper = limits[mps_rank]
    for distance in range(1, _RADIUS + 1):
        for direction in (-1, 1):
            rows = gpu + direction * distance
            if not gpu_lower <= rows <= gpu_upper or _waves(rows, cap) != waves[mps_rank] or not _all_known(rows, cap, known):
                continue
            room = {i: (limits[i][1] - counts[i] if direction < 0 else counts[i] - limits[i][0]) for i in peers}
            if sum(room.values()) < distance:
                continue
            moves = {i: 0 for i in peers}
            for _ in range(distance):
                rank = min((i for i in peers if moves[i] < room[i]),
                           key=lambda i: ((moves[i] + 1) / counts[i], i))
                moves[rank] += 1
            changed = list(counts)
            changed[mps_rank] = rows
            for i in peers:
                changed[i] -= direction * moves[i]
            return tuple(changed)
    return None


class ColdTailCost:
    """Estimate part of a first-use M5 tail cost from comparable committed passes."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = self._credit = None

    def observe(self, phase, length, widths, caps, counts, times, rank, known):
        previous, self._previous = self._previous, None
        if not caps or any(not cap or not count or seconds <= 0
                           for cap, count, seconds in zip(caps, counts, times, strict=True)):
            return
        cap = caps[rank]
        if cap not in known:
            return
        key = length, tuple(caps)
        tails = tuple(width for width in widths if width != cap)
        fresh = set(tails).difference(known)
        if previous is None and len(fresh) != 1:
            return
        rows, elapsed = counts[rank], times[rank]
        waves = _waves(rows, cap)
        peers = tuple(count / seconds for i, (count, seconds) in enumerate(zip(counts, times, strict=True)) if i != rank)
        if len(fresh) == 1:
            self._previous = phase, key, tails, waves, rows, peers, elapsed
        if previous is None or fresh:
            return
        old_phase, old_key, old_tails, old_waves, old_rows, old_peers, old_elapsed = previous
        if old_phase != phase - 1 or key != old_key:
            return
        same_tail = tails == old_tails and old_waves - waves in (0, 1)
        full_only = not tails and len(old_tails) == 1 and waves >= 2 and old_waves == waves + 1
        if (not (same_tail or full_only)
                or any(max(old, new) > 1.2 * min(old, new) for old, new in zip(old_peers, peers, strict=True))):
            return
        # Price a missing tail as a full callback before attributing the remainder to first use.
        predicted_warm = elapsed * max(old_waves / waves, old_rows / rows)
        first_use = old_elapsed - predicted_warm
        if first_use > max(.003, elapsed * .1):
            self._credit = phase, key, .25 * first_use

    def for_shape(self, phase, length, caps):
        if self._credit is not None:
            stamp, key, seconds = self._credit
            if phase - stamp <= 8 and key == (length, tuple(caps)):
                return seconds
        return 0.


def group_bounds(ordinary, planned, caps, rates, root_group, deadline):
    """Reuse the uplink floor and bound each local shift at the modeled deadline."""
    bounds = {}
    for rank in root_group:
        count = planned[rank]
        # A warm adjustment moves at most four rows. Check those integer counts
        # with the same division as the solver rather than rounding a time product.
        upper = next((count + extra for extra in range(_RADIUS, 0, -1)
                      if (count + extra) / rates[rank] <= deadline), count)
        bounds[rank] = min(ordinary[rank], caps[rank]), upper
    return bounds


def root_group_bounds(counts, caps, rates, root_group):
    ordinary = max(count / rate for count, rate in zip(counts, rates, strict=True))
    # Spend at most one millisecond, and at most one percent of the estimated
    # compute budget, to replace an unseen width with a known one.
    return group_bounds(counts, counts, caps, rates, root_group, ordinary + min(.001, .01 * ordinary))


@dataclass(frozen=True, slots=True)
class Pending:
    phase: int
    total: int
    sequence_length: int
    cap: int | None
    counts: tuple[int, ...]

    def __post_init__(self):
        counts = _counts(self.counts)
        if (type(self.phase) is not int or self.phase < 0 or not _positive(self.total)
                or not _positive(self.sequence_length) or self.cap is not None and not _positive(self.cap)
                or min(counts) <= 0 or sum(counts) != self.total):
            raise ValueError("Invalid pending warm allocation plan")
        object.__setattr__(self, "counts", counts)

    def for_step(self, phase, total, sequence_length, cap):
        actual = phase, total, sequence_length, cap
        expected = self.phase, self.total, self.sequence_length, self.cap
        # A cap-independent plan uses the agreed sample counts even if one local cap
        # changes. Each worker honors its actual cap inside its own slice.
        if (all(type(value) is int for value in actual[:3]) and actual[:3] == expected[:3]
                and (self.cap is None or type(cap) is int and cap == self.cap)):
            return list(self.counts)
        return None
