"""Explain an actual selection without re-reading history or changing the score."""
from ._selection_preview import _costs, _minimum_runs


def _matching(rows, ranks):
    return next((row for row in rows if row["ranks"] == ranks), None)


def explain(policy, decision, fallback=None, scores=()):
    """Keep rejected history distinct from estimates used to choose a group."""
    source = decision["source"]
    chosen = decision["selected_ranks"]
    plan = decision.get("plan", {})
    prior = _costs(scores, policy.projected_steps) if scores else []
    forecast = []
    if source in ("measured", "cache"):
        forecast = _costs([decision], policy.projected_steps)
    elif source == "profiles":
        forecast = prior
    elif source == "history":
        # Successful formal launches have no independent component forecasts.
        for row in decision["history"]["observations"]:
            if row["runs"]:
                item = dict(ranks=row["ranks"], projected_seconds=row["median_seconds"])
                if "root_cost_seconds" in row:
                    item.update(root_cost_seconds=row["root_cost_seconds"],
                                projected_seconds=row["median_seconds"] + row["root_cost_seconds"])
                forecast.append(item)
    fallback = list(fallback) if fallback is not None else None
    choice = _matching(forecast, chosen)
    base = _matching(forecast, fallback)
    cost = decision["calibration_seconds"]
    comparison = None
    if base and choice:
        gain = base["projected_seconds"] - choice["projected_seconds"]
        # An accounting threshold, not a prediction of future cache hits.
        # Charge all recorded selection time, assuming a free direct launch.
        comparison = dict(projected_saving_seconds=gain, after_selection_seconds=gain - cost,
                          minimum_runs=_minimum_runs(gain, cost) if gain > 0 else None)
    vote = plan.get("profile_reuse", {})
    extra = {}
    projected_steps = policy.projected_steps
    if source == "checkpoint":
        # Older or compact decisions may lack the cursor. Keep the remaining
        # horizon unknown instead of charging the entire job on a restart.
        cursor = decision.get("checkpoint_cursor_hint")
        projected_steps = None if cursor is None else max(0, projected_steps - cursor)
    if "probe_cutoff" in plan:
        extra["probe_cutoff"] = plan["probe_cutoff"]
    if "target" in plan:
        extra["target"] = dict(plan["target"], accepted=source == "target")
        if source == "target":
            extra["target"]["root_cost_seconds"] = policy.root_costs_seconds[0] if policy.root_costs_seconds else 0.
    return dict(**extra, source=source, reason=decision.get("reason", source), selected_ranks=chosen,
                projected_steps=projected_steps, fallback_ranks=fallback, selection_seconds=cost,
                reuse_reason=vote.get("reason"), prior_count=len(scores),
                prior_winners=[row["selected_ranks"] for row in scores],
                prior_candidates=prior, candidates=forecast, vs_fallback=comparison)


def completed(detail, elapsed, timing, completed_steps):
    """Only compare runs at the scored horizon. Durations never cross host clocks."""
    result = dict(detail)
    loop, steps = timing if timing else (None, completed_steps)
    if completed_steps is not None and completed_steps != steps:
        loop, steps = None, completed_steps
    if loop is not None and loop > elapsed:
        # A custom timer might include work before dispatch. Do not fabricate
        # a negative non-loop duration or alter the completed training result.
        loop = None
    other = None if loop is None else elapsed - loop
    result["actual"] = dict(elapsed_seconds=elapsed, training_seconds=loop, other_seconds=other, steps=steps)
    if detail.get("target", {}).get("accepted"):
        target = detail["target"]
        actual = target.get("startup_seconds", 0.) + detail["selection_seconds"] + elapsed + target["root_cost_seconds"]
        result["target"] = dict(target, actual_seconds=actual,
                                within_target=(actual <= target["limit_seconds"]
                                               if steps == detail["projected_steps"] else None))
    result["error"] = None
    choice = _matching(detail["candidates"], detail["selected_ranks"])
    if choice is None:
        status = "no_forecast"
    elif steps is None:
        status = "unknown_steps"
    elif steps != detail["projected_steps"]:
        status = "different_steps"
    else:
        # Root costs are external inputs, outside the measured worker interval.
        projected = choice["projected_seconds"] - choice.get("root_cost_seconds", 0.)
        error = dict(elapsed_seconds=elapsed - projected)
        if loop is not None and "training_seconds" in choice:
            # Medians of the separate terms need not sum to the median total.
            # Report the exact reconciliation term separately, including sign.
            error.update(training_seconds=loop - choice["training_seconds"],
                         other_seconds=other - choice["setup_seconds"],
                         aggregation_seconds=choice["training_seconds"] + choice["setup_seconds"] - projected)
            status = "components"
        else:
            status = "total_only"
        result["error"] = error
    result["comparison_status"] = status
    return result
