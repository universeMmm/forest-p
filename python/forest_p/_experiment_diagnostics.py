"""Explain one planning snapshot. Never probe, execute or read the store here."""
from collections import Counter


def _mapping(row):
    return tuple(sorted((task, tuple(group)) for task, group in row["assignments"].items()))


def _placements(plan):
    """Group strategy aliases and include slower, eligible whole-batch overlaps.

    This is not an enumeration of every possible combination of partial waves.
    """
    from ._experiment_history import _batches

    placements = {}

    def remember(mode, batches, seconds, name=None, *, base=None):
        key = (mode, tuple(_mapping(dict(assignments=b)) for b in batches), base)
        item = placements.setdefault(key, dict(mode=mode, batches=batches, seconds=seconds, strategies=[]))
        if base is not None:
            item["base"] = base
        if name:
            item["strategies"].append(name)

    for name, choice in plan["plans"].items():
        if not choice:
            continue
        if name == "series":
            info = plan["history"]
            for row in info.get("series_candidates", [info["series"]]):
                if not row["rejection"]:
                    spec = row["spec"]
                    batches = [{t: [spec["resource"]]} for t in spec["tasks"]]
                    base = spec["base"] if "series_candidates" in info else None
                    remember("series", batches, row["seconds"], name if row == info["series"] else None, base=base)
        else:
            groups = {r["task"]: r["resources"] for r in choice["schedule"]}
            batches = [{t: groups[t] for t in batch} for batch in _batches(plan, name)]
            remember("run", batches, choice["makespan_seconds"], name)
    for row in plan["concurrent_evidence"] or ():
        if not row["rejection"] and len(row["assignments"]) == len(plan["task_names"]):
            remember("run", [row["assignments"]], row["seconds"])
    return list(placements.values())


def _feasible(plan):
    """Find placements usable after filling gaps, respecting fixed-group strategies."""
    strategy = plan["requested"]
    possible = {name: set() for name in plan["task_names"]}
    for row in plan["history"]["coverage"]:
        if len(row["assignments"]) != 1 or not (row["eligible"] or row["reason"] == "missing_duration"):
            continue
        (name, group), = _mapping(row)
        if strategy in ("single", "independent") and len(group) > 1:
            continue
        if strategy == "joint" and len(group) == 1:
            continue
        possible[name].add(group)
    blocked = sorted(name for name, groups in possible.items() if not groups)
    if blocked:
        return set(), blocked
    if strategy in ("single", "joint"):
        common = set.intersection(*possible.values())
        return {(t, g) for t in possible for g in common}, []
    return {(t, g) for t, groups in possible.items() for g in groups}, []


def _summary(info, capture):
    status = info["status"]
    identities = capture.get("identities", ())
    limit = info["window"]["max_age_seconds"]
    unknown = status == "unavailable" or status.startswith("cpu_load_")
    active = None if unknown else len(identities)
    expired = None if unknown else capture.get("total", 0) - active
    state = "clock_conflict" if capture.get("clock_conflict") else status
    if status == "hit" and expired:
        state = "partially_expired"
    remaining = limit - (capture["now"] - identities[-1][1]) if identities else None
    return dict(state=state, max_age_seconds=limit, current_records=active, expired_records=expired,
                newest_age_seconds=info["window"]["newest_age_seconds"],
                next_expiry_seconds=remaining,
                measurements=[], changed_assignments=[], blocked_tasks=[], no_common_group=False)


def diagnose_plan(plan, capture, assignments, specs, drifted):
    """Report additional evidence that could help, without speculating about speedups.

    Expired signatures may identify a missing placement. Their durations,
    success flags and retries never participate in the decision.
    """
    info = plan["history"]
    result = _summary(info, capture)
    result["placements"] = _placements(plan)
    if result["current_records"] is None:
        return result
    ids = {member: digest for digest, member in assignments.items()}
    expired = Counter(capture.get("expired", []))
    strategy = plan["requested"]
    feasible, blocked = _feasible(plan)
    if strategy != "series":
        result["blocked_tasks"] = blocked
        result["no_common_group"] = strategy in ("single", "joint") and not blocked and not feasible
    for row in info["coverage"]:
        mapping = _mapping(row)
        if mapping in drifted:
            result["changed_assignments"].append(row["assignments"])
        if not row["needed"] or row["blocked_by"] or strategy == "series":
            continue
        if row["reason"] not in ("missing_duration", "missing_overlap", "insufficient_samples", "timing_changed"):
            continue
        if strategy in ("single", "joint") and len(mapping) > 1:
            continue
        if not feasible.issuperset(mapping):
            continue
        count = expired["".join(sorted(ids[m] for m in mapping))]
        reason = "expired" if count and not row["samples"] else row["reason"]
        result["measurements"].append(dict(mode="run", assignments=row["assignments"], reason=reason,
                                           needed=row["needed"], expired_records=count))
    if specs and strategy in ("auto", "series"):
        rows = info.get("series_candidates", [info["series"]])
        for series, evidence in zip(specs, rows):
            if evidence["needed"] and evidence["rejection"] in ("missing_series", "insufficient_samples", "timing_changed"):
                count = expired["".join(series._signature(info["context"]))]
                reason = "expired" if count and not evidence["samples"] else evidence["rejection"]
                item = dict(mode="run_series", tasks=list(series.tasks), resource=series.resource,
                            reason=reason, needed=evidence["needed"], expired_records=count)
                if len(specs) > 1:
                    item["base"] = series.base
                result["measurements"].append(item)
    return result
