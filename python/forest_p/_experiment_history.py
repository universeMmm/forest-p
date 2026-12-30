"""Use completed, quality-checked experiment batches as local scheduling evidence."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

from . import _cpu_load, _experiment_coverage, _experiment_fallback, _experiment_series, _experiment_store as store
from ._experiment_context import context_key
from ._experiment_execution import _assigned, _run_schedule


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _member(key, name, group):
    return _digest([key, name, sorted(group)])


def _snapshot(rows):
    """Keep the portable timing digest independent of local storage metadata."""
    return _digest([{k: v for k, v in row.items() if k != "confirmation_required"}
                    if "confirmation_required" in row else row for row in rows])


def _load_rejection(sample):
    if sample is not None and sample["status"] != "clear":
        return "cpu_load_" + sample["status"]
    return None


def _observed(key, report, batches, *, between=None):
    """Split wall time at batch boundaries. Never infer solo costs from overlapping work."""
    tasks = {t["task"]: t for t in report["tasks"]}
    entries = []
    start = 0.
    for i, names in enumerate(batches):
        batch = [tasks[name] for name in names]
        if i == len(batches) - 1:
            end = report["makespan_seconds"]
        elif between is not None:
            end = between[i]["start_seconds"]
        else:
            end = max(t["end_seconds"] for t in batch)
        # A concurrent attempt that did not overlap cannot corroborate a previous measurement.
        overlap = max(t["start_seconds"] for t in batch) < min(t["end_seconds"] for t in batch)
        signature = sorted(_member(key, t["task"], t["resources"]) for t in batch)
        entries.append(dict(signature=signature, seconds=end - start,
                            quality_ok=overlap and all(t["quality_ok"] for t in batch),
                            retries=sum(t["retries"] for t in batch)))
        start = between[i]["end_seconds"] if between is not None and i < len(between) else end
    return entries


_DRIFT = .15


def _changed(current, baseline):
    difference = abs(current - baseline)
    return difference > _DRIFT * baseline and not isclose(difference, _DRIFT * baseline, rel_tol=1.e-12)


def _sealed_copy(plan):
    plan = deepcopy(plan)
    info = plan.get("history") if isinstance(plan, dict) else None
    if not isinstance(info, dict):
        raise ValueError("Expected a sealed experiment history plan")
    content = info.copy()
    seal = content.pop("seal", None)
    if not seal or seal != _digest(dict(plan, history=content)):
        raise ValueError("Experiment plan was modified. Plan again.")
    return plan


def _confirmation(plan, assignments):
    from .experiments import ConcurrentEstimate

    if not isinstance(assignments, dict) or assignments.keys() != set(plan["task_names"]):
        raise ValueError("Assign every experiment exactly once")
    mapping = ConcurrentEstimate(tuple(assignments.items()), None).assignments
    groups = {t: list(g) for t, g in mapping}
    info = plan["history"]
    if plan["requested"] != "auto" or info["status"] != "hit":
        return None
    row = next((r for r in info.get("coverage", ()) if r["assignments"] == groups), None)
    if (not row or not row.get("whole_batch") or row["blocked_by"] or row["eligible"]
            or row["reason"] not in ("insufficient_samples", "timing_changed")
            or row["samples"] != 1 or row["needed"] != 1):
        return None
    evidence = next((r for r in info["observations"] if r["assignments"] == groups), None)
    if not evidence or evidence["rejection"] != row["reason"] or evidence["samples"] != 1:
        return None
    elapsed = evidence["seconds"]
    bounds = [elapsed * (1. - _DRIFT), elapsed * (1. + _DRIFT)]
    medians = [(elapsed + limit) / 2 for limit in bounds]
    selected = plan["selected"]
    price = plan["plans"][selected]["makespan_seconds"] if selected else None
    return dict(assignments=groups, reason=row["reason"], sample_seconds=elapsed,
                compatible_seconds=bounds, median_seconds=medians,
                selected=selected, selected_seconds=price,
                can_beat_selected=medians[0] < price if price is not None else None)


def batch_confirmation(plan, assignments):
    """Inspect a complete concurrent assignment awaiting one matching observation.

    Returns None unless this exact mapping was opted into via reuse_batches
    and only one stable measurement is missing. Bounds refer to execution
    seconds, assuming another successful overlap in the same unexpired window.
    can_beat_selected compares the lowest possible two-sample median with
    the current point estimate, before switching costs or uncertainty checks.
    This reads only the plan. It never dispatches work or predicts a speedup.
    """
    return _confirmation(_sealed_copy(plan), assignments)


def _pending_series(plan):
    info = plan["history"]
    if plan["requested"] != "auto" or info["status"] != "hit" or "series" not in info:
        return None
    selected = plan["selected"]
    price = plan["plans"][selected]["makespan_seconds"] if selected else None
    limit = price * (1. - plan["min_gain"]) if price is not None else None
    pending = []
    for row in info.get("series_candidates", [info["series"]]):
        if (row["samples"] != 1 or row["needed"] != 1
                or row["rejection"] not in ("insufficient_samples", "timing_changed")):
            continue
        seconds = row["seconds"]
        bounds = [seconds * (1. - _DRIFT), seconds * (1. + _DRIFT)]
        if limit is not None and (bounds[1] >= limit or isclose(bounds[1], limit, rel_tol=1.e-12)):
            continue
        pending.append(dict(spec=row["spec"], reason=row["rejection"], sample_seconds=seconds,
                            compatible_seconds=bounds, selected=selected, selected_seconds=price))
    return min(pending, key=lambda item: item["sample_seconds"], default=None)


def series_confirmation(plan):
    """Describe one candidate awaiting its second compatible measurement.

    Read a sealed auto plan without scheduling work. If a schedule is already
    selected, the entire acceptance interval for the second measurement must
    beat its point estimate by more than min_gain. The interval is a history
    rule, not a prediction. Confirming does not guarantee future selection.
    """
    return _pending_series(_sealed_copy(plan))


def series_start(plan, *, remaining):
    """Preview one real submission while building whole-series evidence.

    remaining counts comparable batches including this one. With no usable
    schedule, start in declaration order. Try a different unmeasured series
    only if there is room to confirm and reuse a winner in later batches.
    An existing schedule can be displaced only by a pending confirmation
    with a strict gain margin and at least one later batch. The normal
    plan and execute methods never opt in to this exploration.
    """
    return _series_start(_sealed_copy(plan), remaining)


def _series_start(plan, remaining):
    if type(remaining) is not int or remaining < 1:
        raise ValueError("remaining must be a positive count including the current batch")
    history = plan["history"]
    if plan["requested"] != "auto" or "series" not in history:
        raise ValueError("Use a history plan with series and strategy='auto'")
    selected = plan["selected"]

    def decision(action, reason, spec=None):
        return dict(action=action, reason=reason, remaining=remaining, spec=spec, selected=selected)

    pending = _pending_series(plan)
    if selected:
        if remaining >= 2 and pending:
            return decision("confirm", "gain_margin", pending["spec"])
        spec = history["series"]["spec"] if selected == "series" else None
        return decision("execute", "qualified_plan", spec)
    if history["status"] not in ("hit", "miss", "expired"):
        return decision("unavailable", history["status"])
    rows = history.get("series_candidates", [history["series"]])
    missing = next((row for row in rows if row["rejection"] == "missing_series"
                    and row["samples"] == 0 and row["needed"] == 2), None)
    if pending:
        if missing and remaining >= 3:
            return decision("compare", "unmeasured_alternative", missing["spec"])
        return decision("confirm", "pending_measurement", pending["spec"])
    if missing:
        return decision("first", "declaration_order", missing["spec"])
    return decision("unavailable", "no_eligible_series")


def _summaries(rows, assignments, *, drifted=None):
    """Track the most recent stable sequence for each exact assignment."""
    by_mapping = defaultdict(list)
    for index, row in enumerate(rows):
        ids = row["signature"]
        if not all(i in assignments for i in ids):
            continue
        mapping = tuple(sorted(assignments[i] for i in ids))
        names = [task for task, _ in mapping]
        resources = [r for _, group in mapping for r in group]
        if len(set(names)) != len(names) or len(set(resources)) != len(resources):
            continue
        by_mapping[mapping].append((index, row))

    evidence = {}
    changed = {}
    # Establish failure and timing boundaries for solo assignments first.
    # An overlap may only use samples newer than every such boundary.
    for mapping in sorted(by_mapping, key=len):
        series = by_mapping[mapping]
        boundary = min((changed.get(member, len(rows)) for member in mapping), default=len(rows))
        newest, first = series[0]
        values = []
        drift = False
        rejection = "member_changed" if newest >= boundary else None
        for index, item in reversed(series):
            if index >= boundary:
                continue
            if not item["quality_ok"]:
                values.clear()
                drift = False
                rejection = "failed_or_no_overlap"
                if len(mapping) == 1:
                    changed[mapping[0]] = index
                continue
            elapsed = item["seconds"]
            if item.get("confirmation_required") or values and _changed(elapsed, median(values)):
                values.clear()
                drift = True
                if len(mapping) == 1:
                    changed[mapping[0]] = index
                rejection = "timing_changed" if len(mapping) > 1 else None
            else:
                rejection = None
            values.append(elapsed)
            # Keep only the rolling median window, preserving the last change point.
            values = values[-5:]
        if drifted is not None and drift and len(values) == 1:
            drifted.add(mapping)
        evidence[mapping] = dict(samples=len(values), rejection=rejection,
                                 seconds=median(values) if values else None, retries=first["retries"],
                                 low=min(values, default=None), high=max(values, default=None))
    return evidence


def _obsolete_overlaps(previous, entries):
    """Prevent a failed or slower/faster solo run's old overlaps reviving on expiry."""
    # A callback batch contains each assignment at most once. The store
    # holds only digests. Singletons suffice to recover their rolling costs.
    singles = {row["signature"][0]: row for row in entries if len(row["signature"]) == 1}
    if not singles or not any(len(r["signature"]) > 1 for r in previous):
        return []
    ids = {member: (member, (member,)) for member in singles}
    costs = _summaries([r for r in previous if len(r["signature"]) == 1], ids)
    changed = set()
    for member, row in singles.items():
        prior = costs.get((ids[member],))
        if (not row["quality_ok"] or prior and
                (prior["rejection"] or _changed(row["seconds"], prior["seconds"]))):
            changed.add(member)
    return [index for index, item in enumerate(previous)
            if len(item["signature"]) > 1 and not changed.isdisjoint(item["signature"])]


def _timing_changes(previous, entries):
    """Compare new measurements inside the same transaction as retirement."""
    ids = {i: (i, (i,)) for entry in entries for i in entry["signature"]}
    data = _summaries(previous, ids)
    for index, entry in enumerate(entries):
        prior = data.get(tuple(sorted(ids[i] for i in entry["signature"])))
        if entry["quality_ok"] and prior and prior["samples"] and _changed(entry["seconds"], prior["seconds"]):
            yield index


def _retirement(entries, changes, indices):
    def retire(previous):
        for i in _timing_changes(previous, entries):
            if len(entries[i]["signature"]) > 1:
                # The prior median can change as its oldest observation
                # expires. Persist the need for a new corroborating overlap.
                entries[i]["confirmation_required"] = True
            if changes is not None:
                changes.add(indices[i])
        return _obsolete_overlaps(previous, entries)
    return retire


def _batches(plan, selected):
    schedule = plan["plans"][selected]["schedule"]
    if selected in ("single", "joint"):
        return [[r["task"]] for r in sorted(schedule, key=lambda r: r["start_seconds"])]
    waves = defaultdict(list)
    for row in schedule:
        waves[row["wave"]].append(row["task"])
    return [waves[i] for i in sorted(waves)]


def _forecast(plan, selected, data, provided):
    """Use the same units as execution. Every measured wave contributes exactly once."""
    result = dict(status="missing", seconds=None, min_samples=0, low_seconds=None, high_seconds=None)
    if not selected:
        return result
    choice = plan["plans"][selected]
    result["seconds"] = choice["makespan_seconds"]
    members = {r["task"]: (r["task"], tuple(r["resources"])) for r in choice["schedule"]}
    mappings = [tuple(sorted(members[t] for t in batch)) for batch in _batches(plan, selected)]
    # A standalone estimate never contributes to a concurrent wave's cost,
    # including when a complete observed batch is explicitly authorized.
    if any(len(mapping) == 1 and mapping[0] in provided for mapping in mappings):
        result["status"] = "provided"
        return result
    rows = [data[mapping] for mapping in mappings]
    result["min_samples"] = min(r["samples"] for r in rows)
    if result["min_samples"] < 2:
        result["status"] = "limited"
    else:
        # Extrema are empirical per-wave bounds, not a confidence interval.
        result.update(status="measured", low_seconds=sum(r["low"] for r in rows),
                      high_seconds=sum(r["high"] for r in rows))
    return result


def _apply_forecast(plan, data, provided):
    selected = plan["selected"]
    forecast = _forecast(plan, selected, data, provided)
    if (plan["requested"] == "auto" and selected != "single" and plan["plans"]["single"]
            and forecast["status"] == "measured"):
        baseline = _forecast(plan, "single", data, provided)
        if baseline["status"] == "measured":
            threshold = baseline["low_seconds"] * (1 - plan["min_gain"])
            upper = forecast["high_seconds"]
            if upper >= threshold or isclose(upper, threshold, rel_tol=1.e-12):
                plan.update(selected="single", reason="uncertain_gain")
                forecast = baseline
    return forecast


@dataclass(frozen=True)
class ExperimentHistory:
    """Local evidence for independent tasks with stable names and resource groups.

    Give the model, data, budget, quality criterion and task definitions a common
    workload revision. Include hardware, link and known load changes in environment.
    Use run() for fixed work, then plan() and execute() for measured scheduling.
    A missing or unreadable store never prevents explicitly assigned work.

    Set cpu_resources to the local CPU resource names to enable load checks.
    Only a clear reading permits historical CPU estimates. Explicit estimates
    remain available. New timings require clear readings before and after
    execution and are stored separately from unchecked observations.

    With separate_cpu_load=True, use independent clear and busy histories
    for all resources, including accelerators. Require a matching category
    at submission and after execution. A missing profile gives no implicit
    estimate. A concurrent batch needs two recent, consistent observations.

    Also set sample_between_batches=True to check only at idle barriers,
    in addition to the start and end of execution. Consecutive batches share
    a boundary sample. The execution clock includes checks, but historical
    training costs exclude the measured intervals of these extra checks.
    """
    directory: str | Path
    workload: str
    environment: str
    max_age_seconds: float = 3600.
    cpu_resources: tuple[str, ...] = ()
    separate_cpu_load: bool = False
    sample_between_batches: bool = False

    def __post_init__(self):
        if not self.directory:
            raise ValueError("Provide a private directory for experiment history")
        object.__setattr__(self, "directory", Path(self.directory).absolute())
        if type(self.max_age_seconds) not in (int, float) or not 0 < self.max_age_seconds < 1e20:
            raise ValueError("max_age_seconds must be positive and finite")
        if not isinstance(self.cpu_resources, tuple):
            raise ValueError("cpu_resources must be a tuple of local CPU resource names")
        if self.cpu_resources:
            from .experiments import _group
            object.__setattr__(self, "cpu_resources", _group(self.cpu_resources))
        if type(self.separate_cpu_load) is not bool:
            raise ValueError("separate_cpu_load must be a boolean")
        if self.separate_cpu_load and not self.cpu_resources:
            raise ValueError("separate_cpu_load requires local cpu_resources")
        if type(self.sample_between_batches) is not bool or self.sample_between_batches and not self.separate_cpu_load:
            raise ValueError("sample_between_batches must be a boolean and requires separate_cpu_load=True")
        self._key()

    def _key(self):
        key = context_key(self.workload, self.environment)
        if self.sample_between_batches:
            return _digest(["batch-profiles-v1", key, self.cpu_resources])
        if self.separate_cpu_load:
            return _digest(["cpu-profiles-v1", key, self.cpu_resources])
        return _digest(["cpu-load-v1", key, self.cpu_resources]) if self.cpu_resources else key

    def _profile(self, key, load):
        if not self.separate_cpu_load:
            return key
        state = load["status"]
        return _digest([key, state]) if state in ("clear", "busy") else None

    def _recent(self, key, load, *, capture):
        profile = self._profile(key, load)
        if profile is None:
            return _load_rejection(load), []
        return store.recent(self.directory, profile, self.max_age_seconds, capture=capture)

    def _window(self, capture):
        # Bind even a fully expired profile to its last write. An age
        # decreasing for that same revision indicates a clock rollback.
        latest = capture.get("latest")
        return dict(max_age_seconds=self.max_age_seconds,
                    newest_age_seconds=None if latest is None else capture["now"] - latest,
                    revision=_digest([latest, capture.get("identities", [])]))

    def _load(self):
        return _cpu_load.observe() if self.cpu_resources else None

    def _save_batches(self, key, report, batches, before, after):
        """Attribute each wave to one stable profile and commit both profiles together."""
        between = report.pop("_between")
        if len(between) != len(batches) - 1:
            raise RuntimeError("Unexpected number of experiment boundaries")
        readings = [before, *(mark["reading"] for mark in between), after]
        entries = _observed(key, report, batches, between=between)
        statuses, profiles = [], []
        groups = defaultdict(list)
        changed_environment = key != self._key()
        for i, (start, end) in enumerate(zip(readings, readings[1:])):
            profile = self._profile(key, start)
            if changed_environment:
                status = "environment_changed"
            elif start["status"] != end["status"]:
                status = "cpu_load_changed"
            elif profile is None:
                status = _load_rejection(start)
            else:
                groups[profile].append(i)
                status = "recorded"
            statuses.append(status)
            profiles.append(start["status"] if status == "recorded" else None)
        changes, writes = set(), {}
        for profile, indices in groups.items():
            rows = [entries[i] for i in indices]
            writes[profile] = (rows, _retirement(rows, changes, indices))
        if writes and not store.append_profiles(self.directory, writes, max_age_seconds=self.max_age_seconds):
            statuses = ["unavailable" if s == "recorded" else s for s in statuses]
            profiles = [None] * len(batches)
            status = "unavailable"
        elif len(set(statuses)) == 1:
            status = statuses[0]
        else:
            status = "partial" if writes else "cpu_load_changed"
        outcomes = _experiment_coverage.outcomes(report, batches, status, changes, batch_statuses=statuses)
        for row, profile in zip(outcomes, profiles):
            row["profile"] = profile
        report["history"] = dict(status=status, batches=statuses.count("recorded"), outcomes=outcomes,
                                 cpu_load=dict(before=before, between=between, after=after),
                                 sampling_seconds=sum((m["end_seconds"] - m["start_seconds"] for m in between), 0.))
        return report

    def _save(self, key, report, batches, before, *, explain=False):
        after = self._load()
        if self.sample_between_batches:
            return self._save_batches(key, report, batches, before, after)
        changes = set() if explain and self.separate_cpu_load else None
        profile = self._profile(key, before)
        if self.separate_cpu_load:
            rejected = ("cpu_load_changed" if before["status"] != after["status"]
                        else _load_rejection(before) if profile is None else None)
        else:
            rejected = _load_rejection(before) or _load_rejection(after)
        if key != self._key():
            status = "environment_changed"
        elif rejected:
            status = rejected
        else:
            entries = _observed(key, report, batches)
            saved = store.append(self.directory, profile, entries, max_age_seconds=self.max_age_seconds,
                                 obsolete=_retirement(entries, changes, range(len(entries))))
            status = "recorded" if saved else "unavailable"
        report["history"] = dict(status=status, batches=len(batches) if status == "recorded" else 0)
        if before is not None:
            report["history"]["cpu_load"] = dict(before=before, after=after)
        if explain:
            report["history"]["outcomes"] = _experiment_coverage.outcomes(report, batches, status, changes)
        return report

    def run(self, assignments, run, *, max_retries=0, explain=False):
        """Execute a fixed mapping of task names to resource groups and remember the results.

        One shared group runs in name order. Disjoint groups launch together.
        For partial overlap, submit separate batches. Use execute_plan's callback contract.
        Set explain=True to report per-batch acceptance and failure reasons.
        """
        from .experiments import _group

        if not isinstance(assignments, dict) or not assignments:
            raise ValueError("Supply a nonempty mapping of tasks to resources")
        if type(explain) is not bool:
            raise ValueError("explain must be a boolean")
        _group(list(assignments))
        groups = {task: _group(group) for task, group in assignments.items()}
        names = sorted(groups)
        batches = [[name] for name in names] if len(set(groups.values())) == 1 else [names]
        key = self._key()
        before = self._load()
        report = _assigned(groups, run, max_retries, sample=self._load if self.sample_between_batches else None)
        return self._save(key, report, batches, before, explain=explain)

    def run_series(self, spec, open_series):
        """Run an explicit SeriesSpec once, even with no prior observations.

        open_series(spec) returns a context manager yielding a synchronous
        run(task, resources, attempt) callback. Tasks run in the supplied
        order, on one thread, with no retries. Stop at the first failure.
        Include initialization and teardown in the measured series cost.
        """
        if not isinstance(spec, _experiment_series.SeriesSpec):
            raise TypeError("spec must be a SeriesSpec")
        return self._run_series(spec, open_series, self._key(), self._load())

    def _run_series(self, spec, open_series, key, before):
        from ._series_execution import dispatch

        report = dispatch(spec, open_series)
        after = self._load()
        profile = self._profile(key, before)
        if key != self._key():
            status = "environment_changed"
        elif self.separate_cpu_load and before["status"] != after["status"]:
            status = "cpu_load_changed"
        elif self.separate_cpu_load:
            status = _load_rejection(before) if profile is None else None
        else:
            status = _load_rejection(before) or _load_rejection(after)
        if status is None:
            item = dict(signature=spec._signature(key), seconds=report["makespan_seconds"],
                        quality_ok=report["quality_ok"], retries=0)
            saved = store.append(self.directory, profile, [item], max_age_seconds=self.max_age_seconds,
                                 obsolete=_experiment_series.retire_previous(spec, key, item))
            status = "recorded" if saved else "unavailable"
        report["history"] = dict(status=status, batches=int(status == "recorded"))
        if before is not None:
            report["history"]["cpu_load"] = dict(before=before, after=after)
        return report

    def plan(self, jobs, *, strategy="auto", overrides=None, min_gain=.05, inspect_batches=None, fallbacks=None,
             series=None, max_concurrent=None, diagnose=False, payback=None, reuse_batches=None):
        """Fill empty RunEstimate slots from history. Only recorded overlaps are allowed.

        Supply one RunEstimate per permitted task/resource option. An explicit duration or
        exclusion takes precedence. A missing duration alone requests historical evidence.
        No job is submitted and no unobserved speedup is assumed.

        Pass inspect_batches=[] to report coverage of every individual option.
        Include mappings of disjoint tasks to resource groups to check specific
        simultaneous assignments too. This does not constrain the search.
        needed counts further stable observations for the row itself. Resolve
        blocked_by members separately. None means unavailable or indeterminate.

        Optionally pass reuse_batches=[assignments, ...] to allow exact
        full-submission placements with disjoint resources to compete even
        when individual durations are missing. Each such placement requires
        two stable, successful, overlapping observations. No durations are
        inferred for its members, subsets or alternative placements.

        Set diagnose=True for read-only guidance in history.diagnostics, including
        the time remaining before any current observation expires, reasons for
        missing estimates and further stable measurements that could help.
        This implies inspect_batches=[] when no batches are specified.

        Optionally supply fallbacks={name: assignments} with strategy="auto".
        These are complete fixed placements you explicitly allow when there
        is no measured plan. See history.fallback for the suggested name
        and reasons. This never changes selected or adds a training job.
        Only execute_fallback() can launch this suggestion.

        Supply a SeriesSpec or an ordered list or tuple of distinct specs.
        Each ordered single-process run needs at least two stable measurements
        of the entire series. Ties preserve the supplied order. With multiple
        candidates, history.series_candidates retains all evidence. The series
        representative in history.series is used for dispatch and payback.
        Use strategy="series" to require this mode.
        max_concurrent limits the number of simultaneous tasks in a measured
        wave or approved fallback. It does not limit devices inside one task.

        With strategy="auto", supply Payback to compare the final selection
        with an eligible baseline in history.payback. The point projection
        uses recorded batch medians. The conservative projection requires
        repeated measurements of both schedules and compares observed
        extrema. These estimates assume a stable workload and environment.
        """
        from .experiments import ConcurrentEstimate, Payback, RunEstimate, _plan_experiments

        if payback is not None:
            if not isinstance(payback, Payback):
                raise TypeError("payback must be a Payback")
            if strategy != "auto":
                raise ValueError("Payback requires strategy='auto'")
        if max_concurrent is not None and (type(max_concurrent) is not int or max_concurrent < 1):
            raise ValueError("max_concurrent must be a positive integer")
        if type(diagnose) is not bool:
            raise ValueError("diagnose must be a boolean")
        key = self._key()
        load = self._load()
        capture = {}
        status, rows = self._recent(key, load, capture=capture)
        assignments, options = {}, {}
        for name, runs in jobs.items():
            options[name] = list(runs)
            for run in options[name]:
                if not isinstance(run, RunEstimate):
                    raise TypeError("Each option must be a RunEstimate")
                identity = _member(key, name, run.resources)
                if identity in assignments:
                    raise ValueError("Provide one estimate for each assignment")
                assignments[identity] = (name, run.resources)
        reuse = set(_experiment_coverage.requested(reuse_batches, options, whole=True)
                    if reuse_batches is not None else ())
        inspect = diagnose or inspect_batches is not None or fallbacks is not None or bool(reuse)
        if inspect:
            inspected = _experiment_coverage.requested([] if inspect_batches is None else inspect_batches, options)
            if reuse:
                inspected = sorted(reuse.union(inspected))
        if fallbacks is not None:
            if strategy != "auto":
                raise ValueError("Fallbacks require strategy='auto'")
            placements = _experiment_fallback.normalize(fallbacks, options)
            inspected = sorted(set(inspected).union(m for m, parallel in placements.values() if parallel))
        drifted = set() if diagnose else None
        data = _summaries(rows, assignments, drifted=drifted)
        rejected = _load_rejection(load)
        blocked = set(self.cpu_resources) if rejected and not self.separate_cpu_load else set()
        updates, provided = set(), set()
        for name, runs in options.items():
            for index, run in enumerate(runs):
                entry = data.get(((name, run.resources),))
                if run._rejection() is None:
                    provided.add((name, run.resources))
                if (entry and run._rejection() is None and
                        (entry["rejection"] or _changed(run.seconds, entry["seconds"]))):
                    updates.add((name, run.resources))
                if (entry and blocked.isdisjoint(run.resources) and not entry["rejection"]
                        and run.available and run.failure is None
                        and run.seconds is None and run.quality_ok is not False):
                    runs[index] = RunEstimate(run.resources, entry["seconds"], True, retries=entry["retries"])
        for mapping, entry in data.items():
            if max_concurrent is not None and len(mapping) > max_concurrent:
                entry["rejection"] = "concurrency_limit"
            elif blocked and any(not blocked.isdisjoint(group) for _, group in mapping):
                entry["rejection"] = rejected
            elif len(mapping) > 1 and updates.intersection(mapping):
                entry["rejection"] = "member_changed"
            elif ((self.separate_cpu_load or mapping in reuse) and len(mapping) > 1 and not entry["rejection"]
                  and entry["samples"] < 2):
                entry["rejection"] = "insufficient_samples"
        whole = set()
        if inspect:
            coverage = _experiment_coverage.coverage(options, inspected, data, updates, overrides, rejected,
                                                     status, self.separate_cpu_load, reuse=reuse)
            for row in coverage:
                if max_concurrent is not None and len(row["assignments"]) > max_concurrent:
                    row.update(eligible=False, reason="concurrency_limit", needed=None)
                if row.get("whole_batch") and row["eligible"]:
                    whole.add(_experiment_fallback._mapping(row))
        concurrent = [ConcurrentEstimate(mapping, entry["seconds"], True, retries=entry["retries"])
                      for mapping, entry in data.items() if len(mapping) > 1 and not entry["rejection"]]
        specs = _experiment_series.candidates(series) if series is not None else ()
        candidates = []
        if specs:
            unavailable = status if status == "unavailable" or status.startswith("cpu_load_") else None
            if not self.separate_cpu_load:
                unavailable = unavailable or rejected
            candidates = [_experiment_series.evidence(spec, key, rows, options, data, overrides, updates, unavailable)
                          for spec in specs]
        ordinary = options
        forced = overrides
        if (any(not row["rejection"] for row in candidates) and overrides
                and strategy in ("series", "auto") and set(overrides).issubset(options)):
            # Matching overrides can be satisfied by full-series timings even
            # when no independent duration exists. Still constrain all other plans.
            from .experiments import _group
            ordinary = {name: [r for r in runs if name not in overrides or r.resources == _group(overrides[name])]
                        for name, runs in options.items()}
            forced = None
        requested = "auto" if series is not None and strategy == "series" else strategy
        plan = _plan_experiments(ordinary, strategy=requested, overrides=forced,
                                 min_gain=min_gain, concurrent=concurrent, whole=whole)
        observations = [dict(assignments={t: list(g) for t, g in mapping}, samples=row["samples"],
                             seconds=row["seconds"], retries=row["retries"], rejection=row["rejection"])
                        for mapping, row in sorted(data.items())]
        plan["history"] = dict(status=status, context=key, observations=observations, snapshot=_snapshot(rows))
        plan["history"]["window"] = self._window(capture)
        if max_concurrent is not None:
            plan["history"]["max_concurrent"] = max_concurrent
        if load is not None:
            plan["history"]["cpu_load"] = load
        if self.separate_cpu_load:
            plan["history"]["forecast"] = _apply_forecast(plan, data, provided)
        if series is not None:
            baseline = (_forecast(plan, "single", data, provided)
                        if self.separate_cpu_load and plan["plans"]["single"] else None)
            evidence = _experiment_series.representative(plan, candidates, strategy, baseline)
            _experiment_series.consider(plan, evidence, strategy, baseline)
        if inspect:
            plan["history"]["coverage"] = coverage
        if fallbacks is not None:
            plan["history"]["fallback"] = _experiment_fallback.suggest(
                plan, placements, options, self.cpu_resources, self.separate_cpu_load)
        if diagnose:
            from ._experiment_diagnostics import diagnose_plan
            plan["history"]["diagnostics"] = diagnose_plan(plan, capture, assignments, specs, drifted)
        if payback is not None:
            from ._experiment_payback import estimate
            plan["history"]["payback"] = estimate(plan, payback, data, provided)
        plan["history"]["seal"] = _digest(plan)
        return plan

    def _checked(self, plan, *, fallback=False, confirm=False):
        plan = _sealed_copy(plan)
        key = self._key()
        info = plan["history"]
        if info.get("context") != key:
            raise ValueError("Plan belongs to a different workload or environment. Plan again.")
        window = info.get("window")
        if not window or window["max_age_seconds"] != self.max_age_seconds:
            raise ValueError("History validity period changed. Plan again.")
        selected = plan.get("selected")
        if fallback:
            advice = info.get("fallback") or {}
            name = advice.get("suggested")
            if selected is not None or not name or plan["requested"] != "auto":
                raise ValueError("No fallback suggested for this plan")
            candidate = advice["candidates"][name]
            groups = {t: tuple(g) for t, g in candidate["assignments"].items()}
            if candidate["rejection"] or sorted(groups) != plan["task_names"]:
                raise ValueError("Invalid fallback assignment")
        elif not confirm:
            if selected is None:
                raise ValueError("No feasible experiment strategy selected")
            schedule = ([dict(resources=[info["series"]["spec"]["resource"]])] if selected == "series"
                        else plan["plans"][selected]["schedule"])
        before = self._load()
        if self.separate_cpu_load or ((fallback or confirm or selected == "series") and before is not None):
            if before["status"] != info["cpu_load"]["status"]:
                raise ValueError(f"CPU load changed to {before['status']}. Plan again.")
        elif (_load_rejection(before) and info["cpu_load"]["status"] == "clear"
              and any(not set(row["resources"]).isdisjoint(self.cpu_resources) for row in schedule)):
            raise ValueError(f"CPU load changed to {before['status']}. Plan again.")
        capture = {}
        status, rows = self._recent(key, before, capture=capture)
        current = self._window(capture)
        if (info.get("snapshot") != _snapshot(rows) or window["revision"] != current["revision"]
                or ((fallback or confirm) and status != info["status"])):
            raise ValueError("Experiment history changed or expired. Plan again.")
        prior_age = window["newest_age_seconds"]
        if prior_age is not None and current["newest_age_seconds"] < prior_age:
            raise ValueError("Experiment history clock moved backwards. Plan again.")
        return plan, key, before

    def execute_series_start(self, plan, run, *, open_series, remaining):
        """Opt into series_start for this batch only. Do not issue extra work.

        Pass a fresh plan and the remaining batch count on each submission.
        A first measurement is exploratory and may cost more than other
        possible placements. A failure never triggers an automatic retry.
        """
        # Bind the advice and dispatch to the same caller snapshot.
        plan = _sealed_copy(plan)
        advice = _series_start(plan, remaining)
        action = advice["action"]
        if action == "unavailable":
            raise ValueError("No eligible series or schedule. Review the plan.")
        if action == "execute":
            report = self.execute(plan, run, open_series=open_series)
        elif action == "confirm":
            report = self.confirm_series(plan, open_series)
        else:
            _, key, before = self._checked(plan, confirm=True)
            spec = _experiment_series.SeriesSpec(**advice["spec"])
            if not callable(open_series):
                raise ValueError("Provide open_series to execute the selected series")
            report = self._run_series(spec, open_series, key, before)
        report["series_start"] = advice
        return report

    def confirm_series(self, plan, open_series):
        """Explicitly run the suggested pending series once for the submitted work.

        Recheck the snapshot first. Never also launch the previous selection,
        retry a failed member or promote a series without a new plan.
        """
        plan, key, before = self._checked(plan, confirm=True)
        suggestion = _pending_series(plan)
        if suggestion is None:
            raise ValueError("No pending series confirmation. Plan again.")
        spec = _experiment_series.SeriesSpec(**suggestion["spec"])
        report = self._run_series(spec, open_series, key, before)
        report["confirmation"] = suggestion
        return report

    def confirm_batch(self, plan, assignments, run):
        """Use one explicitly requested batch of real work for confirmation.

        Revalidate the plan before dispatch, then execute the exact pending
        mapping once instead of its selected strategy. No retries, follow-up
        jobs or automatic promotion. Plan again to check current eligibility.
        """
        plan, key, before = self._checked(plan, confirm=True)
        advice = _confirmation(plan, assignments)
        if advice is None:
            raise ValueError("No pending confirmation for this complete assignment. Plan again.")
        groups = {t: tuple(g) for t, g in advice["assignments"].items()}
        report = _assigned(groups, run, 0, sample=self._load if self.sample_between_batches else None)
        report["confirmation"] = advice
        return self._save(key, report, [sorted(groups)], before, explain=True)

    def execute_fallback(self, plan, run, *, max_retries=0):
        """Run the approved fallback once after rechecking history and CPU load.

        No implicit fallback is attempted by execute(). A changed plan must
        be reviewed again. A rejected submission never invokes the callback.
        """
        plan, key, before = self._checked(plan, fallback=True)
        advice = plan["history"]["fallback"]
        name = advice["suggested"]
        row = advice["candidates"][name]
        groups = {t: tuple(g) for t, g in row["assignments"].items()}
        names = sorted(groups)
        batches = [names] if row["parallel"] else [[n] for n in names]
        report = _assigned(groups, run, max_retries, sample=self._load if self.sample_between_batches else None)
        report["fallback"] = dict(name=name, reason=advice["reason"])
        return self._save(key, report, batches, before, explain=True)

    def execute(self, plan, run, *, max_retries=0, max_workers=None, open_series=None):
        """Recheck a history plan. For a selected series supply open_series as in run_series.

        A series never falls back to the ordinary callback after dispatch.
        """
        plan, key, before = self._checked(plan)
        selected, info = plan["selected"], plan["history"]
        if selected == "series":
            if type(max_retries) is not int or max_retries != 0:
                raise ValueError("Series do not support retries")
            if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
                raise ValueError("max_workers must be a positive integer or None")
            if not callable(open_series):
                raise ValueError("Provide open_series to execute the selected series")
            spec = _experiment_series.SeriesSpec(**info["series"]["spec"])
            return self._run_series(spec, open_series, key, before)
        batches = _batches(plan, selected)
        checked = plan.copy()
        del checked["history"]
        report = _run_schedule(checked, run, max_retries, max_workers,
                               sample=self._load if self.sample_between_batches else None)
        return self._save(key, report, batches, before, explain="coverage" in info)
