"""Stop a disposable local challenge only at synchronized update boundaries."""
import math
from statistics import median

from ._probe_schedule import project


def expand(windows, width):
    return [windows[0]] + [value / width for value in windows[1:] for _ in range(width)]


def projection_floor(policy, windows, schedule):
    """Bound the eventual point estimate, not the duration of a future job.

    The first visit and median are monotone in each input. Fill unmeasured
    durations with zero and omit setup and all dispersion terms. A class
    sampled only once gets no extrapolation credit here.
    """
    if not windows:
        return 0.
    partial = expand(windows, policy.probe_window_steps)
    values = partial + [0.] * (policy.repeats + 1 - len(partial))
    if schedule is None:
        return values[0] + (policy.projected_steps - 1) * median(values[1:])
    _, _, classes = project(schedule, values)
    # Match project()'s accumulation order, including floating point rounding.
    total = 0.
    for entry in classes:
        total += entry["first_seconds"] if entry["samples"] == 1 else entry["projected_seconds"]
    return total


def context(plan, start):
    """These readings are private to the inline candidate, never the actual job."""
    floor = 0.
    if "local_budget" in plan:
        item, = plan["local_budget"]["candidates"]
        floor = item["worker_floor_seconds"]
    return dict(start=start, startup=plan["target"].get("startup_seconds", 0.),
                schedule=plan.get("step_cycle"), worker_floor=floor)


def assess(policy, state, windows, elapsed):
    root = policy.root_costs_seconds[0] if policy.root_costs_seconds else 0.
    limit = policy.selection_target_seconds
    spent = state["startup"] + elapsed
    duration = (projection_floor(policy, windows, state["schedule"])
                if policy.challenge_cutoff == "bound" else 0.)
    predicted = max(spent + (root + duration), spent + state["worker_floor"] + root)
    # Roundoff in summing a known root fee or grouped windows must not
    # disqualify a tight, otherwise achievable projection.
    reason = "continue"
    if policy.probe_budget_seconds is not None and elapsed >= policy.probe_budget_seconds:
        reason = "seconds_budget_exhausted"
    elif spent + root >= limit:
        reason = "challenge_target_exhausted"
    elif spent + state["worker_floor"] + root > limit:
        reason = "challenge_worker_over_target"
    elif predicted > limit and not math.isclose(predicted, limit, rel_tol=1e-12):
        reason = "challenge_projection_over_target"
    return dict(completed_steps=1+(len(windows)-1)*policy.probe_window_steps,
                elapsed_seconds=elapsed, training_floor_seconds=duration, estimated_min_seconds=predicted,
                decision=reason)


def decode(policy, state, payload, first, last):
    """Recompute the stopping boundary. Never interpret a short list as a full trial."""
    if not isinstance(payload, dict) or set(payload) != {"windows", "times"}:
        raise ValueError("Invalid local challenge timing record")
    windows, times = payload["windows"], payload["times"]
    width = policy.probe_window_steps
    count = 1 + policy.repeats // width
    if (not isinstance(windows, list) or not 1 <= len(windows) <= count
            or any(type(t) not in (float, int) or not 0 < t < 1e20 for t in windows)
            or not isinstance(times, list) or len(times) != min(len(windows), count-1)):
        raise ValueError("Invalid local challenge windows")
    checks = []
    previous = first
    for n, elapsed in enumerate(times, 1):
        if (type(elapsed) not in (float, int) or not previous <= elapsed <= last
                or elapsed-previous + 1e-8 < windows[n-1]):
            raise ValueError("Invalid local challenge clock")
        previous = elapsed
        check = assess(policy, state, windows[:n], elapsed)
        if (check["decision"] != "continue") != (n == len(windows)):
            raise ValueError("Inconsistent local challenge stopping boundary")
        checks.append(check)
    if len(windows) == count and last-previous + 1e-8 < windows[-1]:
        raise ValueError("Invalid final challenge window")
    reason = checks[-1]["decision"] if len(windows) < count else None
    durations = expand(windows, width)
    return durations, dict(mode=policy.challenge_cutoff, checks=checks, window_seconds=windows, reason=reason,
                           completed_steps=len(durations), planned_steps=policy.repeats+1,
                           worker_floor_seconds=state["worker_floor"],
                           root_cost_seconds=policy.root_costs_seconds[0] if policy.root_costs_seconds else 0.)

