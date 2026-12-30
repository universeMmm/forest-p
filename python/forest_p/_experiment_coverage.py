"""Read-only diagnostics for requested assignments and completed batches.

No sampling, database access or training is performed in this module. All
arguments come from a single plan snapshot or one completed execution.
"""


def requested(batches, options, *, whole=False):
    """Validate only the caller's list. Never enumerate a product of options."""
    from .experiments import ConcurrentEstimate

    field = "reuse_batches" if whole else "inspect_batches"
    if not isinstance(batches, (list, tuple)):
        raise ValueError(f"{field} must be a list or tuple of concurrent assignments")
    allowed = {(task, run.resources) for task, runs in options.items() for run in runs}
    unique = set()
    for group in batches:
        if not isinstance(group, dict):
            raise ValueError(f"Use a mapping of tasks to resource groups in {field}")
        if whole and group.keys() != options.keys():
            raise ValueError("Each entry in reuse_batches must cover every task")
        mapping = ConcurrentEstimate(tuple(group.items()), None).assignments
        if not allowed.issuperset(mapping):
            raise ValueError(f"Unknown task or resource option in {field}")
        if mapping in unique:
            raise ValueError(f"Duplicate assignment in {field}")
        unique.add(mapping)
    return sorted(unique)


def coverage(options, batches, data, updates, overrides, load_reason, status, separate, *, reuse=()):
    """Report minimum additional *stable* samples, conditional on member eligibility."""
    from .experiments import _group

    forced = {task: _group(group) for task, group in (overrides or {}).items()}
    singles = {}
    # An error reading the store is not evidence of an empty history.
    unavailable = status if status == "unavailable" or status.startswith("cpu_load_") else None
    cannot_record = load_reason if not separate else None

    def row(mapping, reason, needed, blocked_by=()):
        return dict(assignments={name: list(group) for name, group in mapping},
                    samples=data.get(mapping, {}).get("samples", 0), needed=needed,
                    eligible=reason is None, reason=reason, blocked_by=list(blocked_by))

    for name in sorted(options):
        for run in sorted(options[name], key=lambda r: r.resources):
            member = (name, run.resources)
            mapping = (member,)
            reason, needed = None, 0
            if name in forced and forced[name] != run.resources:
                reason, needed = "override", None
            elif run._rejection() is None:
                pass
            elif run.failure is not None or not run.available or run.quality_ok is False or run.seconds is not None:
                reason = "quality_failed" if run.quality_ok is False and run.available and run.failure is None else run._rejection()
                needed = None
            elif unavailable or cannot_record:
                reason, needed = unavailable or cannot_record, None
            else:
                reason = data.get(mapping, {}).get("rejection") or "missing_duration"
                needed = 1
            singles[member] = row(mapping, reason, needed)

    result = list(singles.values())
    for mapping in batches:
        whole = mapping in reuse
        conflicts = updates.intersection(mapping)
        if separate or whole:
            # Restoring a previously failed solo will retire all its overlaps.
            conflicts.update(m for m in mapping if data.get((m,), {}).get("rejection") == "failed_or_no_overlap")
        blocked_by = [m[0] for m in mapping if m in conflicts or
                      (not singles[m]["eligible"] and not (whole and singles[m]["reason"] == "missing_duration"))]
        entry = data.get(mapping, {})
        rejection = entry.get("rejection")
        if unavailable or (cannot_record and (not entry or rejection or blocked_by)):
            reason, needed = unavailable or cannot_record, None
        elif any(singles[member]["needed"] is None for member in mapping):
            reason, needed = "ineligible_assignment", None
        else:
            # A changed explicit estimate can keep an overlap ineligible even
            # after further pair measurements. Reconcile the solo cost first.
            if conflicts:
                reason, needed = "member_changed", None
            else:
                required = 2 if separate or whole else 1
                needed = max(int(bool(rejection)), required - entry.get("samples", 0))
                reason = rejection
                if not entry:
                    reason = "missing_overlap"
                if not reason and blocked_by:
                    reason = "ineligible_assignment"
        result.append(row(mapping, reason, needed, blocked_by))
        if whole:
            result[-1]["whole_batch"] = True
    return result


def outcomes(report, batches, status, changes, *, batch_statuses=None):
    """Describe this execution only. Never persist tasks, exceptions or callback data."""
    tasks = {r["task"]: r for r in report["tasks"]}
    result = []
    for index, batch in enumerate(batches):
        saved = batch_statuses[index] if batch_statuses is not None else status
        rows = [tasks[name] for name in batch]
        failures = {r["task"]: r["attempts"][-1]["failure"] for r in rows if not r["quality_ok"]}
        overlap = max(r["start_seconds"] for r in rows) < min(r["end_seconds"] for r in rows)
        if failures:
            reason = "failed"
        elif not overlap:
            reason = "no_overlap" if len(rows) > 1 else "empty_interval"
        elif saved != "recorded":
            reason = saved
        else:
            reason = None
        result.append(dict(assignments={r["task"]: list(r["resources"]) for r in rows},
                           accepted=reason is None, reason=reason, failures=failures,
                           timing_changed=index in changes if saved == "recorded" and changes is not None else None))
    return result
