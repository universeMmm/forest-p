"""Guard optional historical first-step allocations on flat two-worker jobs."""


CAPABILITY = "history_partition_v1"


def _pair(values, minimum):
    return (type(values) is list and len(values) == 2
            and all(type(v) is int and minimum <= v < 2**63 for v in values))


def offer(selection, members):
    """Return a bounded proposal for the init handshake, or a rejection reason.

    Worker ranks are compacted during selection. Validate against the original
    roster before using its indices to interpret any ordered history.
    """
    if len(members) != 2:
        return "requires_pair"
    if selection.get("source") not in ("manual", "budget", "measured", "cache", "history", "profiles"):
        return "not_training"
    proposal = selection.get("partition_hint")
    if type(proposal) is not dict:
        return "invalid_hint"
    ranks = selection.get("selected_ranks")
    roster = selection.get("roster")
    if (not _pair(ranks, 0) or ranks[0] == ranks[1] or type(roster) is not list
            or not _pair(proposal.get("ranks"), 0) or ranks != proposal["ranks"]):
        return "rank_mismatch"
    for rank, original in enumerate(ranks):
        member = members[rank]
        if original >= len(roster) or type(roster[original]) is not dict:
            return "rank_mismatch"
        row = roster[original]
        if (member.rank != rank or type(row.get("rank")) is not int or row["rank"] != original
                or type(row.get("node")) is not int or row["node"] != member.node_rank
                or row.get("device") != member.device):
            return "rank_mismatch"
    runs = proposal.get("runs")
    reference, counts = proposal.get("reference"), proposal.get("allocations")
    if (type(runs) is not int or not 3 <= runs < 2**63 or not _pair(reference, 1)
            or not _pair(counts, 1) or sum(reference) != sum(counts)):
        return "invalid_hint"
    if reference == counts:
        return "unchanged"
    if 8 * abs(reference[0] - counts[0]) > sum(reference):
        return "large_shift"
    return dict(ranks=ranks.copy(), reference=reference.copy(), allocations=counts.copy(), runs=runs)


def decide(proposal, ordinary, caps, devices=()):
    """Compare with the actual cold-start plan after both caps are known."""
    proposed = proposal["allocations"]
    if not sum(ordinary):
        reason = "empty_batch"
    elif proposal["reference"] != ordinary:
        reason = "reference_mismatch"
    elif not _pair(caps, 1):
        reason = "missing_caps"
    elif any(min(n, cap) > min(base, cap) for n, base, cap in zip(proposed, ordinary, caps)):
        reason = "increased_peak_microbatch"
    elif any(str(device).split(":")[0] == "mps" and n % cap and n % cap != base % cap
             for device, n, base, cap in zip(devices, proposed, ordinary, caps)):
        # Per-sample extrapolation does not capture the first execution
        # cost of a new MPS tail shape. Keep the measured cold split.
        reason = "new_mps_tail"
    elif sum((n - 1) // cap - (base - 1) // cap for n, base, cap in zip(proposed, ordinary, caps)) > 1:
        # A change can create one partial tail, but should not turn a
        # balanced batch into many tiny calls on a low-capacity worker.
        reason = "extra_microbatches"
    else:
        reason = "history"
    applied = reason == "history"
    return proposed if applied else ordinary, dict(proposal, applied=applied, reason=reason)
