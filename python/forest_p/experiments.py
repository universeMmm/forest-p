"""Plan experiments from end-to-end costs and optionally run the chosen plan."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import factorial, prod

from ._experiment_execution import execute_plan as execute_plan
from ._experiment_history import ExperimentHistory as ExperimentHistory
from ._experiment_history import batch_confirmation as batch_confirmation
from ._experiment_history import series_confirmation as series_confirmation
from ._experiment_history import series_start as series_start
from ._experiment_payback import Payback as Payback
from ._experiment_series import SeriesSpec as SeriesSpec
from ._seed_series import SeedSeries as SeedSeries

__all__ = ["RunEstimate", "ConcurrentEstimate", "ExperimentHistory", "Payback", "SeriesSpec", "SeedSeries",
           "plan_experiments", "execute_plan", "batch_confirmation", "series_confirmation", "series_start"]


def _group(names):
    if (not isinstance(names, (tuple, list)) or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Use one or more distinct, nonempty resource names")
    return tuple(sorted(names))


def _validate_measurement(seconds, quality_ok, failure, retries):
    if seconds is not None and (type(seconds) not in (float, int) or not 0 < seconds < 1e20):
        raise ValueError("seconds must be a positive duration or None")
    if quality_ok is not None and type(quality_ok) is not bool:
        raise ValueError("Expected boolean or unknown quality")
    if failure is not None and (not isinstance(failure, str) or not failure.strip()):
        raise ValueError("failure must describe the failed attempt or be None")
    if type(retries) is not int or retries < 0:
        raise ValueError("retries must be a nonnegative integer")


def _rejection(seconds, quality_ok, failure, available=True):
    if failure is not None:
        return "failed"
    if not available:
        return "unavailable"
    if seconds is None:
        return "missing_duration"
    if quality_ok is not True:
        return "unknown_quality" if quality_ok is None else "quality_failed"
    return None


@dataclass(frozen=True)
class RunEstimate:
    """One option occupying all named resources exclusively until completion.

    Include startup, selection, transfers, training, validation, retries and
    teardown in seconds. Use None for missing data. Set quality_ok only after
    checking the experiment's own acceptance criterion.
    """

    resources: tuple[str, ...]
    seconds: float | None = None
    quality_ok: bool | None = None
    available: bool = True
    failure: str | None = None
    retries: int = 0

    def __post_init__(self):
        object.__setattr__(self, "resources", _group(self.resources))
        if type(self.available) is not bool:
            raise ValueError("Expected boolean availability")
        _validate_measurement(self.seconds, self.quality_ok, self.failure, self.retries)

    def _rejection(self):
        return _rejection(self.seconds, self.quality_ok, self.failure, self.available)


@dataclass(frozen=True)
class ConcurrentEstimate:
    """Time to finish a group launched together, including retries and teardown.

    Each assignment is (experiment name, resources). Both the participating
    tasks and their resource mappings are significant. Pass one aggregate per
    configuration. Public plan_experiments requires eligible individual
    RunEstimates. History can separately authorize a complete observed batch.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    seconds: float | None
    quality_ok: bool | None = None
    failure: str | None = None
    retries: int = 0

    def __post_init__(self):
        entries = self.assignments
        if (not isinstance(entries, (list, tuple)) or len(entries) < 2
                or any(not isinstance(item, (list, tuple)) or len(item) != 2 for item in entries)):
            raise ValueError("Supply at least two (task, resources) assignments")
        _group([task for task, _ in entries])
        canonical = tuple(sorted((task, _group(resources)) for task, resources in entries))
        # The flattened resource group also enforces exclusivity across jobs.
        _group([resource for _, group in canonical for resource in group])
        _validate_measurement(self.seconds, self.quality_ok, self.failure, self.retries)
        object.__setattr__(self, "assignments", canonical)

    def _rejection(self):
        return _rejection(self.seconds, self.quality_ok, self.failure)


def _observations(estimates, options, whole=()):
    evidence, eligible = {}, []
    available = {task: {run.resources for run in runs} for task, runs in options.items()}
    for item in estimates:
        if not isinstance(item, ConcurrentEstimate):
            raise TypeError("Expected ConcurrentEstimate entries")
        key = item.assignments
        if key in evidence:
            raise ValueError("Aggregate duplicate concurrent estimates before planning")
        if any(task not in available for task, _ in key):
            raise ValueError("Concurrent estimate contains an unknown task")
        reason = item._rejection()
        if not reason and key not in whole and any(group not in available[task] for task, group in key):
            reason = "ineligible_assignment"
        evidence[key] = dict(assignments={task: list(group) for task, group in key},
                             seconds=item.seconds, quality_ok=item.quality_ok, retries=item.retries,
                             failure=item.failure, rejection=reason)
        if not reason:
            eligible.append(item)
    return sorted(eligible, key=lambda item: item.assignments), [evidence[k] for k in sorted(evidence)]


def _with_whole(plan, eligible, whole, *, independent=False):
    """Compare an indivisible full batch without manufacturing standalone times."""
    if not whole:
        return plan
    complete = (obs for obs in eligible if obs.assignments in whole and
                (not independent or all(len(group) == 1 for _, group in obs.assignments)))
    winner = min(complete, key=lambda o: o.seconds, default=None)
    if winner is None or plan and plan["makespan_seconds"] <= winner.seconds:
        return plan
    seconds = winner.seconds
    schedule = [dict(task=task, resources=list(group), start_seconds=0., end_seconds=seconds,
                     after=[], retries=0, wave=0) for task, group in winner.assignments]
    wave = dict(tasks=[r["task"] for r in schedule], seconds=seconds,
                retries=winner.retries, source="concurrent")
    lower = min(plan["lower_bound_seconds"], seconds) if plan else seconds
    return dict(makespan_seconds=seconds, schedule=schedule, waves=[wave],
                method="exact" if lower == seconds else "greedy", lower_bound_seconds=lower)


def _measured(options, observations):
    """Minimize sequential batches. Permit only explicitly measured overlaps."""
    if not all(options.values()):
        return None
    # A batch is either one standalone experiment or a measured combination.
    # A faster individual option always dominates when run on its own.
    standalone = {task: min(runs, key=lambda r: (r.seconds, len(r.resources), r.resources))
                  for task, runs in options.items()}
    tasks = sorted(standalone)
    bits = {task: 1 << i for i, task in enumerate(tasks)}
    batches = [(bits[t], r.seconds, ((t, r.resources),), r.retries) for t, r in standalone.items()]
    for obs in observations:
        if all(any(r.resources == g for r in options[t]) for t, g in obs.assignments):
            batches.append((sum(bits[t] for t, _ in obs.assignments), obs.seconds, obs.assignments, obs.retries))
    # Bound the search in both number of tasks and number of submitted options.
    exact = len(tasks) <= 16 and len(batches) * (1 << (len(tasks) - 1)) <= 4_000_000
    if exact:
        @lru_cache(maxsize=None)
        def solve(mask):
            if not mask:
                return 0., ()
            anchor = mask & -mask
            best = None
            for i, (group, seconds, _, _) in enumerate(batches):
                if group & anchor and group & mask == group:
                    rest, indices = solve(mask ^ group)
                    total = seconds + rest
                    if best is None or total < best[0]:
                        best = total, (i, *indices)
            return best

        chosen = solve((1 << len(tasks)) - 1)[1]
        solve.cache_clear()
    else:
        # Replace independent serial runs by non-overlapping batches in
        # descending order of measured time saved. Never add a slower batch.
        chosen, used = [], 0
        gains = [(sum(standalone[t].seconds for t, _ in row[2]) - row[1], i)
                 for i, row in enumerate(batches) if len(row[2]) > 1]
        for gain, i in sorted(gains, key=lambda pair: (-pair[0], pair[1])):
            if gain > 0 and not (batches[i][0] & used):
                chosen.append(i)
                used |= batches[i][0]
        chosen.extend(i for i, t in enumerate(tasks) if not bits[t] & used)

    entries, previous, waves, start = [], [], [], 0.
    for wave, index in enumerate(chosen):
        _, seconds, group, retries = batches[index]
        end = start + seconds
        for task, resources in group:
            entries.append(dict(task=task, resources=list(resources), start_seconds=start, end_seconds=end,
                                after=previous.copy(), retries=retries if len(group) == 1 else 0, wave=wave))
        previous = [task for task, _ in group]
        waves.append(dict(tasks=previous, seconds=seconds, retries=retries,
                          source="concurrent" if len(group) > 1 else "standalone"))
        start = end
    # A task cannot finish sooner than the shortest eligible batch containing it.
    floor = {task: r.seconds for task, r in standalone.items()}
    for _, seconds, group, _ in batches:
        for task, _ in group:
            floor[task] = min(floor[task], seconds)
    return dict(makespan_seconds=start, schedule=entries, waves=waves, method="exact" if exact else "greedy",
                lower_bound_seconds=start if exact else max(floor.values()))


def _start(ready, group):
    return max(ready.get(device, 0.) for device in group)


def _schedule(tasks, choices):
    ready, entries = {}, []
    for task in tasks:
        # Earliest finish. Ties leave as many resources as possible free.
        run = min(choices[task], key=lambda r: (_start(ready, r.resources) + r.seconds,
                                               len(r.resources), r.resources))
        start = _start(ready, run.resources)
        end = start + run.seconds
        ready.update(dict.fromkeys(run.resources, end))
        entries.append(dict(task=task, resources=list(run.resources), start_seconds=start,
                            end_seconds=end, retries=run.retries))
    entries.sort(key=lambda item: (item["start_seconds"], item["task"]))
    return dict(makespan_seconds=max(ready.values()), schedule=entries)


def _fixed(options, joint):
    # All tasks use the same resource set in sequence.
    eligible = [{r.resources: r for r in runs if (len(r.resources) > 1) == joint}
                for runs in options.values()]
    common = set.intersection(*(set(mapping) for mapping in eligible))
    if not common:
        return None
    group = min(common, key=lambda g: (sum(mapping[g].seconds for mapping in eligible), g))
    plan = _schedule(options, {name: [mapping[group]] for name, mapping in zip(options, eligible)})
    return dict(plan, method="exact", lower_bound_seconds=plan["makespan_seconds"])


def _parallel(choices, baselines):
    if not all(choices.values()):
        return None
    # Minimum duration of the longest task and minimum resource-seconds
    # divided by the number of available resources are both lower bounds.
    resources = {name for runs in choices.values() for r in runs for name in r.resources}
    minimum = {task: min(r.seconds for r in runs) for task, runs in choices.items()}
    work = sum(min(r.seconds * len(r.resources) for r in runs) for runs in choices.values())
    bound = max(max(minimum.values()), work / len(resources))
    order = sorted(choices, key=lambda task: (-minimum[task], task))
    best = _schedule(order, choices)
    for plan in baselines:
        if plan and plan["makespan_seconds"] < best["makespan_seconds"]:
            best = plan

    # Independent singleton assignments have order-independent makespan.
    # For joint jobs, every feasible schedule has a start order. Placing that
    # order at the earliest free times cannot delay any of its tasks.
    joint = any(len(run.resources) > 1 for runs in choices.values() for run in runs)
    exact = (len(order) <= 12 and
             prod(map(len, choices.values())) * (factorial(len(order)) if joint else 1) <= 50_000)
    if exact and best["makespan_seconds"] > bound:
        for assignment in product(*(choices[name] for name in order)):
            fixed = {task: [run] for task, run in zip(order, assignment)}
            for sequence in permutations(order) if joint else (order,):
                plan = _schedule(sequence, fixed)
                if plan["makespan_seconds"] < best["makespan_seconds"]:
                    best = plan
    proven = exact or best["makespan_seconds"] <= bound
    return dict(best, method="exact" if proven else "greedy",
                lower_bound_seconds=best["makespan_seconds"] if proven else bound)


def plan_experiments(jobs, *, strategy="auto", overrides=None, min_gain=.05, concurrent=None):
    """Compare exclusive resource assignments without launching training.

    jobs maps independent experiment names to RunEstimate sequences. All jobs
    are ready at time zero. Give resources a common name if they cannot overlap.
    A single or joint plan reuses one fixed device or group respectively.
    Independent plans use only singletons. Mixed plans may use any option.
    Explicit per-task resource overrides never waive quality or availability.
    Auto keeps an eligible single-device schedule unless the fastest plan
    saves more than min_gain of its duration. A zero threshold opts out.
    By default standalone costs are assumed to hold under concurrency.
    Pass concurrent as a sequence of ConcurrentEstimate records to permit
    only measured, quality-checked simultaneous assignments. An empty sequence
    means no overlap. A measured wave reserves its resources until every
    member finishes. Sequential waves are separated by explicit dependencies.
    Exactness in this mode is relative to the supplied set of allowed batches.
    """
    return _plan_experiments(jobs, strategy=strategy, overrides=overrides, min_gain=min_gain,
                             concurrent=concurrent, whole=())


def _plan_experiments(jobs, *, strategy, overrides, min_gain, concurrent, whole):
    if strategy not in ("auto", "single", "joint", "independent", "mixed"):
        raise ValueError("Unknown experiment strategy")
    if type(min_gain) not in (int, float) or not 0 <= min_gain < 1:
        raise ValueError("min_gain must be in [0, 1)")
    if not jobs or any(not isinstance(name, str) or not name.strip() for name in jobs):
        raise ValueError("Provide at least one named experiment")
    overrides = {} if overrides is None else overrides
    if set(overrides) - set(jobs):
        raise ValueError("Unknown experiment in overrides")
    options, excluded = {}, []
    for task in sorted(jobs):
        forced = _group(overrides[task]) if task in overrides else None
        feasible = {}
        for run in jobs[task]:
            if not isinstance(run, RunEstimate):
                raise TypeError("Each option must be a RunEstimate")
            reason = run._rejection()
            if reason or forced and forced != run.resources:
                excluded.append(dict(task=task, resources=list(run.resources), reason=reason or "override",
                                     failure=run.failure, retries=run.retries))
                continue
            current = feasible.get(run.resources)
            if current is None or (run.seconds, run.retries) < (current.seconds, current.retries):
                feasible[run.resources] = run
        if forced and not feasible and not any((task, forced) in batch for batch in whole):
            raise ValueError(f"No eligible option matches the override for {task}")
        options[task] = [feasible[group] for group in sorted(feasible)]

    plans = dict(single=_fixed(options, False), joint=_fixed(options, True))
    singles = {task: [r for r in runs if len(r.resources) == 1] for task, runs in options.items()}
    evidence = None
    if concurrent is None:
        plans["independent"] = _parallel(singles, [plans["single"]])
        plans["mixed"] = _parallel(options, plans.values())
    else:
        eligible, evidence = _observations(concurrent, options, whole)
        plans["independent"] = _with_whole(_measured(singles, eligible), eligible, whole, independent=True)
        mixed = _with_whole(_measured(options, eligible), eligible, whole)
        # Extra joint options can change the greedy order. An independent
        # schedule remains feasible in the larger search space.
        independent = plans["independent"]
        if independent and mixed["makespan_seconds"] > independent["makespan_seconds"]:
            mixed = dict(independent, method=mixed["method"], lower_bound_seconds=mixed["lower_bound_seconds"])
        plans["mixed"] = mixed
    available = [name for name, plan in plans.items() if plan]
    best = min(available, key=lambda name: plans[name]["makespan_seconds"], default=None)
    selected = best if strategy == "auto" else strategy if strategy in available else None
    reason = "unavailable" if selected is None else "fastest" if strategy == "auto" else "explicit"
    if strategy == "auto" and plans["single"] and best != "single":
        baseline = plans["single"]["makespan_seconds"]
        if plans[best]["makespan_seconds"] >= baseline * (1 - min_gain):
            selected, reason = "single", "insufficient_gain"
    return dict(requested=strategy, selected=selected, fastest=best, min_gain=min_gain,
                task_names=sorted(options), concurrent_evidence=evidence,
                reason=reason, plans=plans, excluded=excluded,
                missing_tasks=[] if whole and selected else [task for task, runs in options.items() if not runs])
