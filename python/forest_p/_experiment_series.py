"""Scheduling evidence for an explicitly isolated, ordered series on one device."""
from dataclasses import dataclass
from hashlib import sha256
from math import isclose
from statistics import median

_TAG = sha256(b"forest-p.process-series.v1").hexdigest()


@dataclass(frozen=True)
class SeriesSpec:
    """Declare independent reset-safe tasks using one base revision in one process.

    Supply a stable base fingerprint including the loading policy. Keep the
    dataset, step budgets, quality gates and callback version in the history
    workload. A series covers the entire submission, in the specified order.
    Only declare tasks for which the callback can recreate model, optimizer,
    data cursor and random state. The engine does not reset arbitrary user code.
    """
    tasks: tuple[str, ...]
    resource: str
    base: str

    def __post_init__(self):
        if (not isinstance(self.tasks, (tuple, list)) or len(self.tasks) < 2 or
                any(type(s) is not str or not s.strip() for s in (*self.tasks, self.resource, self.base)) or
                len(set(self.tasks)) != len(self.tasks)):
            raise ValueError("A series needs distinct ordered tasks, one resource and a base revision")
        object.__setattr__(self, "tasks", tuple(self.tasks))

    def _description(self):
        return dict(tasks=list(self.tasks), resource=self.resource, base=self.base)

    def _signature(self, key):
        from ._experiment_history import _digest, _member

        # Keep a domain tag outside the standalone namespace. Include the
        # member digests so the store can retire old series atomically.
        return [_TAG, _digest([key, self._description()]),
                *(_member(key, name, [self.resource]) for name in self.tasks)]


def retire_previous(spec, key, entry):
    """Make a series change point permanent before any contributing sample expires."""
    from ._experiment_history import _changed

    def retire(previous):
        times, _ = _window(spec, key, previous)
        if entry["quality_ok"] and (not times or not _changed(entry["seconds"], median(times))):
            return []
        return [i for i, row in enumerate(previous) if row["signature"] == entry["signature"]]
    return retire


def _window(spec, key, rows):
    """Read the newest stable suffix. Never turn a warm task into a standalone sample."""
    from ._experiment_history import _changed, _member

    signature = spec._signature(key)
    members = {_member(key, task, [spec.resource]): [] for task in spec.tasks}
    times, reason = [], "missing_series"
    for row in reversed(rows):
        if row["signature"] == signature:
            if not row["quality_ok"]:
                times.clear()
                reason = "series_failed"
                continue
            value = row["seconds"]
            if times and _changed(value, median(times)):
                times.clear()
                reason = "timing_changed"
            else:
                reason = "insufficient_samples"
            times.append(value)
            times = times[-5:]
        elif len(row["signature"]) == 1 and row["signature"][0] in members:
            # A failed or substantially changed independent task invalidates
            # older evidence for every series containing that task.
            values = members[row["signature"][0]]
            if not row["quality_ok"] or values and _changed(row["seconds"], median(values)):
                times.clear()
                values.clear()
                reason = "member_changed"
            if row["quality_ok"]:
                values.append(row["seconds"])
                del values[:-5]
    return times, reason if len(times) < 2 else None


def evidence(spec, key, rows, options, data, overrides, updates, unavailable):
    from .experiments import _group

    if not isinstance(spec, SeriesSpec):
        raise TypeError("series must be a SeriesSpec")
    if set(spec.tasks) != set(options):
        raise ValueError("A series must cover exactly the submitted tasks")
    times, reason = _window(spec, key, rows)
    row = dict(spec=spec._description(), samples=len(times), seconds=median(times) if times else None,
               low_seconds=min(times, default=None), high_seconds=max(times, default=None),
               needed=max(0, 2 - len(times)), rejection=reason)
    blocked = unavailable
    for name in spec.tasks:
        group = (spec.resource,)
        run = next((r for r in options[name] if r.resources == group), None)
        if run is None:
            raise ValueError("Series requires a declared single-device option for every task")
        member = (name, group)
        if overrides and name in overrides and group != _group(overrides[name]):
            blocked = "override"
        elif not run.available or run.failure or run.quality_ok is False or run.seconds is not None and not run.quality_ok:
            blocked = "quality_failed" if run.quality_ok is False else run._rejection()
        elif data.get((member,), {}).get("rejection") or member in updates:
            blocked = "member_changed"
    if blocked:
        row.update(rejection=blocked, needed=None)
    return row


def candidates(series):
    if isinstance(series, SeriesSpec):
        return (series,)
    if not isinstance(series, (tuple, list)) or not all(isinstance(s, SeriesSpec) for s in series):
        raise TypeError("series must be a SeriesSpec or an ordered list or tuple of SeriesSpec values")
    specs = tuple(series)
    if not specs or len(set(specs)) != len(specs):
        raise ValueError("Provide at least one series and no duplicate specifications")
    return specs


def _margin(plan, row, baseline):
    single = plan["plans"]["single"]
    if single:
        margin = 1 - plan["min_gain"]
        if row["seconds"] >= single["makespan_seconds"] * margin:
            return "insufficient_gain"
        if baseline and baseline["status"] == "measured":
            threshold = baseline["low_seconds"] * margin
            if row["high_seconds"] >= threshold or isclose(row["high_seconds"], threshold, rel_tol=1e-12):
                return "uncertain_gain"
    return None


def representative(plan, rows, strategy, baseline):
    # Price every candidate against the same unmodified schedule. A fast but
    # noisy series must not mask a different series that clears the margin.
    if len(rows) == 1:
        return rows[0]
    plan["history"]["series_candidates"] = rows
    available = [r for r in rows if not r["rejection"]]
    if not available:
        return rows[0]
    if strategy == "auto":
        for row in available:
            row["margin_rejection"] = _margin(plan, row, baseline)
        available = [r for r in available if not r["margin_rejection"]] or available
    return min(available, key=lambda r: r["seconds"])


def consider(plan, row, strategy, baseline):
    """Compare the whole wall time once, with the same single-device margin."""
    info = plan["history"]
    info["series"] = row
    plan["requested"] = strategy
    choice = None
    if not row["rejection"]:
        choice = dict(makespan_seconds=row["seconds"], method="measured_series", **row["spec"])
    plan["plans"]["series"] = choice
    if choice is not None and strategy in ("auto", "series"):
        plan["missing_tasks"] = []
        fastest = plan["fastest"]
        if fastest is None or row["seconds"] < plan["plans"][fastest]["makespan_seconds"]:
            plan["fastest"] = "series"
    if strategy == "series" and choice is None:
        plan.update(selected=None, reason="unavailable")
        if "forecast" in info:
            info["forecast"] = dict(status="missing", seconds=None, min_samples=0,
                                    low_seconds=None, high_seconds=None)
        return
    if strategy == "auto" and choice is not None:
        current = plan["selected"]
        if current and row["seconds"] >= plan["plans"][current]["makespan_seconds"]:
            return
        reason = _margin(plan, row, baseline)
        if reason:
            if current == "single":
                plan["reason"] = reason
            return
    elif strategy != "series":
        return
    plan.update(selected="series", reason="explicit" if strategy == "series" else "fastest")
    info["forecast"] = dict(status="measured", seconds=row["seconds"], min_samples=row["samples"],
                            low_seconds=row["low_seconds"], high_seconds=row["high_seconds"])
