"""Rebalance the next committed step after one worker becomes much slower.

Caller provides identical global state on every replica. Only commit the returned
state and post-commit rates when the ordinary collective has succeeded. A first
plan, including startup synchronization, is always the existing public plan.
"""
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class Sample:
    counts: tuple
    caps: tuple
    times: tuple
    teams: tuple


@dataclass(frozen=True)
class Probe:
    rank: int
    phase: int
    expected: tuple
    caps: tuple
    healthy_rate: float
    normal_call_s: float
    shock_rate: float


@dataclass(frozen=True)
class Recovery:
    rank: int
    cap: int
    healthy_rate: float
    healthy_call_s: float
    slow_call_s: float
    confirm_phase: int | None = None


@dataclass(frozen=True)
class State:
    layout: tuple = ()
    history: tuple = ()
    probe: Probe | None = None
    last_phase: int = -1
    recovery: Recovery | None = None


@dataclass(frozen=True)
class Decision:
    state: State
    next_counts: tuple
    rates: tuple
    action: str


def _apportion(total, rates, phase, ranks):
    available = total - len(ranks)
    speed = sum(rates[i] for i in ranks)
    ideal = {i: available * rates[i] / speed for i in ranks}
    counts = [0] * len(rates)
    for i in ranks:
        counts[i] = 1 + int(ideal[i])
    order = sorted(ranks, key=lambda i: (-(ideal[i] % 1), (i - phase) % len(rates)))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def _call_cost(sample, rank):
    n = sample.counts[rank]
    cap = sample.caps[rank]
    return sample.times[rank] / ((n + cap - 1) // cap)


def _surge(history, recent, i):
    window = (*history, recent)
    cap = recent.caps[i]
    if any(row.caps[i] != cap or row.counts[i] < 2 * cap or i in row.teams for row in window):
        return False
    old = max(_call_cost(row, i) for row in history)
    peers = max(t for j, t in enumerate(recent.times) if i != j)
    return _call_cost(recent, i) >= 8 * old and recent.times[i] >= 4 * peers


def _consider_recovery(clean, row, normal, rates):
    recovery = clean.recovery
    if recovery is None:
        return Decision(clean, normal, rates, "public")
    rank = recovery.rank
    phase = clean.last_phase
    if row.caps[rank] != recovery.cap or row.teams:
        return Decision(replace(clean, recovery=None), normal, rates, "public")
    call_s = _call_cost(row, rank)
    if recovery.confirm_phase == phase:
        # A short tail may look quick. Confirm using the ordinary allocation
        # only after it has returned to at least two full microbatches.
        measured = row.counts[rank] / row.times[rank]
        if (row.counts[rank] >= 2 * recovery.cap and call_s <= 1.5 * recovery.healthy_call_s
                and measured >= .75 * recovery.healthy_rate):
            done = replace(clean, recovery=None)
            restored = min(recovery.healthy_rate, measured)
            if restored > rates[rank]:
                changed = list(rates)
                changed[rank] = restored
                plan = _apportion(sum(normal), changed, phase+1, range(len(rates)))
                return Decision(done, plan, tuple(changed), "restore_recovered")
            return Decision(done, normal, rates, "public")
        recovery = replace(recovery, confirm_phase=None)
    if (normal[rank] >= 2 * recovery.cap and call_s <= 3 * recovery.healthy_call_s
            and 4 * call_s <= recovery.slow_call_s):
        next_recovery = replace(recovery, confirm_phase=phase+1)
        return Decision(replace(clean, recovery=next_recovery), normal, rates, "recovery_observed")
    return Decision(replace(clean, recovery=recovery), normal, rates, "public")


def _positive_float(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def advance(state, *, layout, phase, counts, caps, times, changed_teams, rates_before,
            rates_after, ordinary_next, dynamic, multi_node, negotiated, committed, recover=False):
    """Return a decision for phase+1 using only phase's committed evidence.

    phase is zero-based. ordinary_next and rates_after already include the
    public allocator's update using this phase's actual sample. layout is the
    ordered, stable identity of all ranks. caps are each rank's *used* local
    caps. No identities, timings or thread settings are probed in this helper.
    """
    normal = tuple(ordinary_next)
    rates = tuple(rates_after)
    if not committed:
        return Decision(state, normal, tuple(rates_before), "uncommitted")
    layout = tuple(layout)
    n = len(layout)
    reset = State(layout=layout, last_phase=phase)
    vectors = (counts, caps, times, rates_before, rates, normal)
    valid = (all(len(v) == n for v in vectors) and n >= 3 and len(set(layout)) == n
             and all(type(x) is int and x > 0 for x in (*counts, *caps, *normal))
             and sum(counts) == sum(normal)
             and all(_positive_float(x) for x in (*times, *rates_before, *rates))
             and all(type(i) is int and 0 <= i < n for i in changed_teams))
    if not (dynamic and multi_node and negotiated and valid):
        return Decision(reset, normal, rates, "public")
    row = Sample(tuple(counts), tuple(caps), tuple(times), tuple(changed_teams))
    previous = state if state.layout == layout and state.last_phase + 1 == phase else reset
    if previous.history and sum(previous.history[-1].counts) != sum(counts):
        previous = reset
    history = previous.history
    latest = (*history[-2:], row)
    clean = State(layout, latest, None, phase, previous.recovery if recover else None)
    if previous.probe is not None:
        p = previous.probe
        if (p.phase != phase or p.expected != row.counts or row.caps != p.caps or row.teams):
            return Decision(State(layout, (row,), None, phase), normal, rates, "cancelled")
        # A single tail has fixed overhead; it is not a full-shard throughput sample.
        healthy = row.times[p.rank] <= 2 * p.normal_call_s
        fixed = list(rates)
        fixed[p.rank] = p.healthy_rate if healthy else p.shock_rate
        nxt = _apportion(sum(counts), fixed, phase+1, range(n))
        recovery = None
        if recover and not healthy:
            slowed = min(_call_cost(history[-1], p.rank), row.times[p.rank])
            recovery = Recovery(p.rank, row.caps[p.rank], p.healthy_rate, p.normal_call_s, slowed)
        return Decision(State(layout, (), None, phase, recovery), nxt, tuple(fixed),
                        "restore_healthy" if healthy else "use_shock_observation")
    if len(history) < 3 or row.teams:
        return _consider_recovery(clean, row, normal, rates)
    # A worker four times slower than every other worker must have the longest duration.
    slow = max(range(n), key=row.times.__getitem__)
    if not _surge(history, row, slow):
        return _consider_recovery(clean, row, normal, rates)
    peers = [i for i in range(n) if i != slow]
    candidate = list(_apportion(sum(counts)-1, rates, phase+1, peers))
    candidate[slow] = 1
    if normal[slow] == 1 or any(candidate[i] < normal[i] for i in peers):
        return Decision(clean, normal, rates, "public")
    p = Probe(slow, phase+1, tuple(candidate), row.caps, rates_before[slow],
              max(_call_cost(x, slow) for x in history), row.counts[slow]/row.times[slow])
    return Decision(State(layout, latest, p, phase), tuple(candidate), rates, "probe")
