"""Price local trials and choose a direct alternative without a partial score."""
from statistics import median


def _upper(values):
    """Keep a new slowdown visible even if most samples are still fast."""
    if not values:
        return 0.
    center = median(values)
    return max(values[-1], center + median(abs(t - center) for t in values))


def evidence(policy, pool, groups, samples, timings):
    """Use only fresh, ordered profiles and same-horizon, warm worker times."""
    explicit = dict(policy.local_probe_reserves)
    candidates = []
    for position, ranks in enumerate(groups):
        device = pool.ranks[ranks[0]].device
        costs = []
        for _, sample in samples:
            item = sample["candidates"][position]
            if item["ranks"] != list(ranks):
                raise ValueError("Local budgets require matching calibration order")
            costs.append(item["setup_seconds"] + sum(item["step_seconds"]))
        workers = timings.get(tuple(ranks), ())
        forecast = _upper(costs)
        candidates.append(dict(ranks=list(ranks), device=device, probe_samples=len(costs), probe_seconds=forecast,
                               reserve_seconds=max(forecast, explicit.get(device, 0.)), worker_samples=len(workers),
                               worker_floor_seconds=_upper(workers) if len(workers) >= 2 else 0.))
    if policy.local_trial_order == "cpu_first":
        candidates.sort(key=lambda item: item["device"] != "cpu")
    early = policy.selection_target_seconds is not None and policy.max_probe_fraction is not None
    return dict(history=policy.local_budget_history, scope="next" if early else "remaining", candidates=candidates)


def forecast(plan, remaining):
    """Unknown devices get the old estimate. Never extrapolate across a known price."""
    local = plan["local_budget"]
    candidates = local["candidates"][-remaining:]
    if local["scope"] == "next":
        candidates = candidates[:1]
    default = min((row["wall_seconds"] for row in plan["probe_timing"]), default=0.)
    return sum(item["reserve_seconds"] or default for item in candidates) or None


def check_challenge(policy, plan, elapsed):
    """A lone trial is useful only if it could still meet the time target."""
    target = plan["target"]
    ranks = plan["challenge_ranks"]
    root = policy.root_costs_seconds[0] if policy.root_costs_seconds else 0.
    floor = 0.
    reserve = policy.probe_cost_seconds or 0.
    if "local_budget" in plan:
        item, = plan["local_budget"]["candidates"]
        if item["ranks"] != ranks:
            raise ValueError("Challenge price must refer to the alternative device")
        floor = item["worker_floor_seconds"]
        # User and per-device estimates describe the same disposable trial.
        reserve = max(reserve, item["reserve_seconds"])
    committed = target.get("startup_seconds", 0.) + elapsed + root
    limit = target["limit_seconds"]
    reason = None
    if committed >= limit:
        reason = "challenge_target_exhausted"
    elif committed + floor > limit:
        reason = "challenge_worker_over_target"
    elif committed + floor + reserve > limit:
        reason = "challenge_probe_over_target"
    target["precheck"] = dict(ranks=ranks, elapsed_seconds=elapsed, root_cost_seconds=root,
                              remaining_seconds=limit - committed, worker_floor_seconds=floor,
                              reserve_seconds=reserve, decision=reason or "run")
    return reason


def _interval_check(policy, controls, candidate, root, feedback):
    """Compare *all* endpoints in the control window, with no second noise charge."""
    recent = feedback.get(candidate, ())[-2:]
    # The rival with the least spare time after the required gain is the
    # binding comparison. A recent fallback cannot qualify any candidate.
    rivals = (row for group, row in controls.items() if group != candidate)
    other = min(rivals, key=lambda row: row["min_seconds"])
    rival = other["min_seconds"]
    required = policy.min_gain * (rival + root)
    saving = rival - controls[candidate]["max_seconds"]
    detail = dict(candidate_ranks=list(candidate), competing_ranks=other["ranks"],
                  saving_seconds=saving, required_seconds=required, recent_fallback_seconds=list(recent))
    if saving <= required:
        return "uncertain_controls", detail
    if len(recent) == 2 and rival - min(recent) <= required:
        return "fallback_slowdown", detail
    return "separated_controls", detail


def choose_fallback(policy, pool, groups, default, history, timings, *, covered, fallback_timings=None):
    """Only cold, independent, same-length controls can establish a preference.

    Use the same direct alternative to price calibration and to launch if
    the budget runs out. A name supplies a prior when controls are missing.
    Trial order, incomplete timings and target decisions never vote here.
    """
    requested = policy.local_fallback
    interval = requested == "interval"
    detail = dict(requested=requested, default_ranks=list(default), controls=[])

    def result(reason, ranks=default):
        return ranks, dict(detail, selected_ranks=list(ranks), reason=reason)

    if policy.require_calibration_agreement or policy.max_probe_fraction is None:
        return result("explicit_probe_policy")
    if not covered:
        return result("incomplete_step_coverage")
    if history and (history["invalidate"] or history["reason"] not in ("no_history", "insufficient_evidence")):
        return result(history["reason"])

    # The root is shared by all local ranks. Charge it to the denominator
    # of the relative gain, never to the difference between worker times.
    root = policy.root_costs_seconds[0] if policy.root_costs_seconds else 0.
    detail["root_cost_seconds"] = root
    controls = {}
    for ranks in groups:
        samples = timings.get(ranks, ())
        if not samples:
            continue
        mid = median(samples)
        row = dict(ranks=list(ranks), runs=len(samples), median_seconds=mid,
                   mad_seconds=median(abs(t-mid) for t in samples), last_seconds=samples[-2:])
        if interval:
            row.update(min_seconds=min(samples), max_seconds=max(samples))
        controls[ranks] = row
        detail["controls"].append(row)
    complete = len(controls) == len(groups) and all(row["runs"] >= 2 for row in controls.values())
    if interval:
        if not complete or len(groups) < 2:
            return result("insufficient_controls")
        candidate = min(groups, key=lambda g: controls[g]["median_seconds"])
        reason, comparison = _interval_check(policy, controls, candidate, root, fallback_timings or {})
        detail.update(comparison)
        if reason != "separated_controls":
            return result(reason)
    elif complete:
        candidate = min(groups, key=lambda g: controls[g]["median_seconds"])
        best = controls[candidate]
        for group, other in controls.items():
            if group == candidate:
                continue
            required = max(policy.min_gain * (other["median_seconds"] + root),
                           best["mad_seconds"] + other["mad_seconds"])
            saving = min(other["median_seconds"] - best["median_seconds"],
                         min(other["last_seconds"]) - max(best["last_seconds"]))
            if saving <= required:
                detail.update(competing_ranks=list(group), saving_seconds=saving, required_seconds=required)
                return result("uncertain_controls")
        reason = "manual_controls"
    else:
        if requested == "auto":
            return result("insufficient_controls")
        candidate = next((g for g in groups if pool.ranks[g[0]].device == requested), None)
        if candidate is None:
            return result("device_unavailable")
        reason = "device_hint"

    if history:
        if any(veto["ranks"] == list(candidate) for veto in history.get("profile_vetoes", ())):
            return result("contrary_training_times")
        observed = {tuple(row["ranks"]): row["median_seconds"] for row in history["observations"] if row["runs"]}
        if candidate in observed and observed[candidate] > min(observed.values()):
            return result("contrary_training_times")
    return result(reason, candidate)

