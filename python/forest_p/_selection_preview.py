"""Read-only accounting for a device-selection decision and its cost assumptions."""
import math
from statistics import median


def pays_off(gain, runs, cost):
    """Require strictly positive savings, ignoring one ULP of product rounding."""
    total = gain * runs
    if type(total) is int and type(cost) is int:
        return total > cost
    return total > math.nextafter(cost, math.inf)


def _minimum_runs(gain, cost):
    # Search the supported integer domain. Division can overflow for tiny
    # gains and is ambiguous at a tie (in particular, 0.1 * 3 vs 0.3).
    low, high = 1, 2**31 - 1
    if not pays_off(gain, high, cost):
        return None
    while low < high:
        middle = (low + high) // 2
        if pays_off(gain, middle, cost):
            high = middle
        else:
            low = middle + 1
    return low


def winning_savings(scores, fallback, *, errors=None):
    """Estimate a repeatable improvement over the actual no-trial route.

    At each launch only the winner of the production scorer can earn a
    saving. Take medians for a *fixed* group, including its zeroes, before
    choosing a gain. Different trials need not have the same winner.
    """
    base = list(fallback)
    alternatives = []
    for index, candidate in enumerate(scores[0]["candidates"]):
        ranks = candidate["ranks"]
        if ranks == base:
            continue
        gains = []
        wins = 0
        for score in scores:
            baseline = next(p for p in score["candidates"] if p["ranks"] == base)
            current = score["candidates"][index]
            if current["ranks"] != ranks:
                raise ValueError("Inconsistent device order in paired comparisons")
            won = score["selected_ranks"] == ranks
            wins += int(won)
            gains.append(baseline["projected_seconds"] - current["projected_seconds"] if won else 0.)
        gain = median(gains)
        row = dict(ranks=ranks, wins=wins, saving_seconds=gain)
        if errors is not None:
            # Recorded elapsed time is the formal launch, not a separately
            # priced root transfer. Remove that cost from the prediction
            # before measuring its error. Only unfavorable errors count.
            def penalty(profile, sign):
                values = errors.get(tuple(profile["ranks"]), ())
                error = median(values) + profile["root_cost_seconds"] if values else None
                return dict(runs=len(values), median_error_seconds=error,
                            penalty_seconds=max(0., sign * error) if values else 0.)

            actual = penalty(candidate, 1)
            reference = penalty(baseline, -1)
            deviation = median(abs(value - gain) for value in gains)
            remaining = gain - deviation - actual["penalty_seconds"] - reference["penalty_seconds"]
            if len(scores) < 2:
                reason = "insufficient_calibrations"
            elif wins * 2 <= len(scores):
                reason = "no_majority"
            elif remaining <= 0:
                reason = "uncertain_saving"
            else:
                reason = "supported"
            row.update(median_saving_seconds=gain, saving_mad_seconds=deviation,
                       candidate_error=actual, fallback_error=reference, reason=reason,
                       saving_seconds=remaining if reason == "supported" else 0.)
        alternatives.append(row)
    return alternatives


def observed_savings(scores, trials, fallback, robust, steps):
    """Limit extrapolation when past training has only exercised one side.

    Use paired scores at the requested horizon for eligibility throughout.
    Only full independent calibrations carry a loop duration. Signed errors
    are scaled by the warm-step count, without scaling setup or transfers.
    """
    pairs = [(n, trial.get("loop"), score["selected_ranks"],
              {tuple(c["ranks"]): c for c in score["candidates"]})
             for (n, trial), score in zip(trials, scores, strict=True)]
    base = tuple(fallback)

    def price(item, n):
        return (item["root_cost_seconds"] + item["setup_seconds"] + item["step_seconds"][0]
                + (n - 1) * item["median_step_seconds"])

    def evidence(group, sign):
        residuals = []
        for n, loop, _, profiles in pairs:
            if not loop or n == steps or n < 2 or tuple(loop["ranks"]) != group:
                continue
            row = profiles[group]
            forecast = row["step_seconds"][0] + (n - 1) * row["median_step_seconds"]
            residuals.append((loop["training_seconds"] - forecast) * (steps - 1) / (n - 1))
        error = median(residuals) if residuals else None
        return dict(runs=len(residuals), median_error_seconds=error,
                    penalty_seconds=max(0., sign * error) if len(residuals) >= 2 else 0.)

    output = []
    reference = evidence(base, -1)
    for row in robust:
        group = tuple(row["ranks"])
        actual = evidence(group, 1)
        supported = min(reference["runs"], actual["runs"]) >= 2
        gains = []
        for n, _, winner, profiles in pairs:
            if winner != row["ranks"]:
                gains.append(0.)
                continue
            single, other = profiles[base], profiles[group]
            gain = single["projected_seconds"] - other["projected_seconds"]
            if not supported and n < steps:
                # A shorter budget can never increase the credit for a group
                # with lower setup cost but a slower training loop.
                gain = min(gain, price(single, n) - price(other, n))
            gains.append(max(0., gain))
        capped = median(gains)
        # A same-length total error can already include the loop error.
        # Use only the larger adverse correction for each side.
        remaining = (capped - row["saving_mad_seconds"]
                     - max(row["candidate_error"]["penalty_seconds"], actual["penalty_seconds"])
                     - max(row["fallback_error"]["penalty_seconds"], reference["penalty_seconds"]))
        saving = min(row["saving_seconds"], max(0., remaining))
        reason = row["reason"]
        if reason == "supported" and saving < row["saving_seconds"]:
            reason = "limited_horizon" if capped < row["median_saving_seconds"] else "loop_error"
        output.append(dict(ranks=row["ranks"], reason=reason, candidate_loop=actual, fallback_loop=reference,
                           paired_support=supported, capped_seconds=capped, saving_seconds=saving))
    return output


def _costs(scores, steps):
    # Aggregate independently. The paired saving is never reconstructed
    # from differences of these component medians.
    estimates = []
    for i, item in enumerate(scores[0]["candidates"]):
        rows = [s["candidates"][i] for s in scores]
        def work(row):
            if "step_classes" in row:
                return sum(c["projected_seconds"] for c in row["step_classes"])
            return row["step_seconds"][0] + (steps - 1) * row["median_step_seconds"]
        estimates.append(dict(ranks=item["ranks"], setup_seconds=median(p["setup_seconds"] for p in rows),
                              root_cost_seconds=item["root_cost_seconds"],
                              training_seconds=median(work(p) for p in rows),
                              projected_seconds=median(p["projected_seconds"] for p in rows),
                              uncertainty_seconds=median(p["uncertainty_seconds"] for p in rows)))
    return estimates


def summarize(policy, decision, groups, fallback, start, *, scores=()):
    """Build a JSON-safe snapshot and never claim a provisional choice was executed."""
    from time import perf_counter

    result = dict(decision)
    result.pop("calibration_seconds", None)
    plan = result.setdefault("plan", dict(skip_reason="only_eligible_group", probe_steps=0, completed_candidates=0))
    gain, cost = plan.get("saving_per_run_seconds"), plan.get("probe_cost_seconds")
    reuse = policy.cache_dir is not None and not policy.require_calibration_agreement
    # A challenge never publishes a complete comparison, even with a
    # writable cache. Use the launcher's actual amortization horizon.
    runs = plan.get("effective_runs", policy.expected_runs if reuse and policy.local_trial_order != "challenge" else 1)
    accounting = dict(steps=policy.projected_steps, max_steps=policy.steps, expected_runs=policy.expected_runs,
                      effective_runs=runs, cache_reuse_assumed=runs > 1, source=plan.get("cost_source", "none"),
                      would_probe=result["source"] == "pending",
                      planned_probe_cost_seconds=cost if result["source"] == "pending" else 0.,
                      probe_cost_seconds=cost, saving_per_run_seconds=gain,
                      net_saving_seconds=None, minimum_runs=None, pays_off=None)
    if decision["source"] == "checkpoint":
        cursor = decision["checkpoint_cursor_hint"]
        accounting.update(steps=max(0, policy.projected_steps - cursor), max_steps=policy.steps - cursor,
                          effective_runs=1, cache_reuse_assumed=False)
    if cost is not None and gain is not None:
        net = gain * runs - cost
        positive = pays_off(gain, runs, cost)
        accounting.update(net_saving_seconds=0 if not positive and net > 0 else net,
                          minimum_runs=_minimum_runs(gain, cost), pays_off=positive)
    if decision["source"] == "cache":
        scores = [decision]
        evidence = "cache"
    else:
        evidence = "calibrations" if scores else "none"
    accounting.update(profile_source=evidence, profile_count=len(scores),
                      candidates=_costs(scores, policy.projected_steps) if scores else [])
    if scores and fallback is not None:
        accounting["eligible_savings"] = winning_savings(scores, fallback)
    for name in ("robust_savings", "observed_savings", "observed_fallback"):
        if name in plan.get("cost_prior", {}):
            accounting[name] = plan["cost_prior"][name]
    result.update(preview=True, cache_written=False, groups=[list(group) for group in groups],
                  fallback_ranks=list(fallback) if fallback is not None else None,
                  estimate=accounting, preview_seconds=perf_counter() - start)
    return result
