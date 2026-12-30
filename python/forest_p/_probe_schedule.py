"""Sample finite plans or periodic step costs without expanding repeated cycles."""
from hashlib import sha256
from statistics import median


def plan_digest(classes):
    """Bind the complete finite plan, including the suffix of a partial run."""
    digest = sha256(b"forest-p-step-classes-v1")
    for value in classes:
        digest.update(value.to_bytes(8, "big"))
    return digest.hexdigest()


def remaining_work(classes, cursor, steps):
    """Count the suffix by ordinal of first appearance in the original plan."""
    result = dict(steps=steps - cursor)
    if not classes:
        return result
    counts = {}
    start_cycles, start_tail = divmod(cursor, len(classes))
    end_cycles, end_tail = divmod(steps, len(classes))
    for index, label in enumerate(classes):
        if index == steps:
            break
        occurrences = end_cycles - start_cycles + (index < end_tail) - (index < start_tail)
        counts[label] = counts.get(label, 0) + occurrences
    # Keep receipts bounded even if every single step has a different shape.
    result["distinct"] = sum(n > 0 for n in counts.values())
    if len(counts) <= 101:
        result["counts"] = list(counts.values())
    return result


def make_schedule(step_cycle, steps, repeats, *, expected_steps=None):
    """Take one actual step from each class per pass, preferring earlier steps on ties.

    Keep step zero and restore chronological order. Extra samples on very
    short jobs wrap as before, but projections ignore those extra passes.
    Report ordinal classes, never the caller's cost labels.
    """
    if not step_cycle:
        return None
    budget = repeats + 1
    loops, tail = divmod(steps, len(step_cycle))
    positions, counts = {}, {}
    for i, label in enumerate(step_cycle):
        if i == steps:
            break
        positions.setdefault(label, []).append(i)
        counts[label] = counts.get(label, 0) + loops + int(i < tail)
    if len(counts) > budget:
        return dict(covered=False, distinct=len(counts), indices=[], classes=[], counts=[])
    if steps < budget:
        indices = [i % steps for i in range(budget)]
    else:
        indices = []
        turn = 0
        while len(indices) < budget:
            for label, offsets in positions.items():
                if turn < counts[label]:
                    period, which = divmod(turn, len(offsets))
                    indices.append(period * len(step_cycle) + offsets[which])
                    if len(indices) == budget:
                        break
            turn += 1
        indices.sort()
    ordinals = {label: i for i, label in enumerate(counts)}
    result = dict(covered=True, distinct=len(counts), indices=indices,
                  classes=[ordinals[step_cycle[i % len(step_cycle)]] for i in indices],
                  counts=list(counts.values()))
    if expected_steps is not None and expected_steps < steps:
        # The sampling plan and hence the cache identity remain unchanged.
        # Some sampled classes may not occur until after the expected stop.
        loops, tail = divmod(expected_steps, len(step_cycle))
        result["projection_counts"] = [
            loops * len(offsets) + sum(i < tail for i in offsets) for offsets in positions.values()]
    return result


def project(schedule, times):
    """Charge first visits once and weight subsequent median costs by actual class populations."""
    if not schedule["covered"] or len(times) != len(schedule["indices"]):
        raise ValueError("Trial does not cover the scheduled step classes")
    counts = schedule.get("projection_counts", schedule["counts"])
    samples = [[] for _ in counts]
    for cls, seconds in zip(schedule["classes"], times, strict=True):
        if len(samples[cls]) < counts[cls]:
            samples[cls].append(seconds)
    total = uncertainty = 0.
    details = []
    for count, values in zip(counts, samples, strict=True):
        if not count:
            details.append(dict(steps=0, samples=0, projected_seconds=0., uncertainty_seconds=0.))
            continue
        first, *warm = values
        typical = median(warm) if warm else first
        # A sole observation cannot establish a steady-state rate.
        # Include its entire extrapolated cost in the promotion margin.
        mad = median(abs(v - typical) for v in warm) if len(warm) >= 2 else typical
        extra = count - 1
        projected = first + extra * typical
        spread = max(0, count - len(values)) * mad
        total += projected
        uncertainty += spread
        details.append(dict(steps=count, samples=len(values), first_seconds=first, typical_seconds=typical,
                            projected_seconds=projected, uncertainty_seconds=spread))
    return total, uncertainty, details
