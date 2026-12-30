"""Rank caller-approved fixed placements without inventing missing durations."""


def normalize(fallbacks, options):
    from .experiments import _group

    if not isinstance(fallbacks, dict) or not fallbacks:
        raise ValueError("Supply a nonempty mapping of named fallbacks")
    _group(list(fallbacks))
    allowed = {(t, run.resources) for t, runs in options.items() for run in runs}
    seen, result = set(), {}
    for name, group in sorted(fallbacks.items()):
        if not isinstance(group, dict) or group.keys() != options.keys():
            raise ValueError("Each fallback must assign every experiment exactly once")
        mapping = tuple(sorted((t, _group(g)) for t, g in group.items()))
        if not allowed.issuperset(mapping):
            raise ValueError("Unknown resource option in fallback")
        if mapping in seen:
            raise ValueError("Duplicate fallback placement")
        seen.add(mapping)
        parallel = len({g for _, g in mapping}) > 1
        if parallel:
            _group([resource for _, g in mapping for resource in g])
        result[name] = (mapping, parallel)
    return result


def _mapping(row):
    return tuple(sorted((t, tuple(g)) for t, g in row["assignments"].items()))


def suggest(plan, placements, options, cpu_resources, separate):
    """Only compare whole, stable costs. A partial cost never outranks another cost."""
    info = plan["history"]
    load = info.get("cpu_load", {}).get("status")
    coverage = {_mapping(row): row for row in info["coverage"]}
    observations = {_mapping(row): row for row in info["observations"]}
    costs = {(t, r.resources): r.seconds for t, runs in options.items() for r in runs
             if r._rejection() is None}
    rows, uses_cpu = {}, set()
    for name, (mapping, parallel) in placements.items():
        if any(not set(cpu_resources).isdisjoint(g) for _, g in mapping):
            uses_cpu.add(name)
        rejection = None
        # Missing data can be collected by an approved job. A known failure,
        # resource restriction or stale combination must never be retried here.
        for member in mapping:
            solo = coverage[(member,)]
            if not solo["eligible"] and solo["reason"] != "missing_duration":
                rejection = solo["reason"]
                break
        if parallel:
            pair = coverage[mapping]
            if not rejection and pair["reason"] not in (
                    None, "missing_overlap", "insufficient_samples", "ineligible_assignment"):
                rejection = pair["reason"]
            batches = [mapping]
        else:
            batches = [(m,) for m in mapping]
        known, gaps = [], []
        for batch in batches:
            row = coverage[batch]
            value = None
            if len(batch) == 1 and row["eligible"]:
                value = costs[batch[0]]
            elif len(batch) > 1:
                obs = observations.get(batch)
                if obs and not obs["rejection"] and obs["samples"] >= (2 if separate else 1):
                    value = obs["seconds"]
            if value is not None:
                known.append(value)
            if row["needed"] and not rejection:
                gaps.append(row["assignments"])
        rows[name] = dict(assignments={t: list(g) for t, g in mapping}, parallel=parallel,
                          rejection=rejection, observed_seconds=sum(known) if len(known) == len(batches) else None,
                          unknown_batches=len(batches) - len(known), may_fill=gaps)

    def result(name, reason):
        return dict(suggested=name, reason=reason, candidates=rows)

    if plan["selected"] is not None:
        return result(None, "plan_available")
    if info["status"] == "unavailable" or load in ("uncertain", "unavailable"):
        return result(None, "unavailable")
    allowed = [n for n, row in rows.items() if not row["rejection"]]
    if not allowed:
        return result(None, "no_allowed_fallback")
    if len(allowed) == 1:
        return result(allowed[0], "only_allowed")
    if load == "busy":
        other = [n for n in allowed if n not in uses_cpu]
        if other:
            if len(other) == 1 and len(other) < len(allowed):
                return result(other[0], "busy_cpu")
            allowed = other
    timed = [n for n in allowed if rows[n]["observed_seconds"] is not None]
    if timed:
        return result(min(timed, key=lambda n: rows[n]["observed_seconds"]), "observed_batch")
    # An explicit cold-start preference, never an estimate of speedup.
    if load == "clear":
        parallel = [n for n in allowed if rows[n]["parallel"]]
        if parallel:
            return result(parallel[0], "clear_parallel")
    serial = [n for n in allowed if not rows[n]["parallel"]]
    return result((serial or allowed)[0], "fixed_order")
