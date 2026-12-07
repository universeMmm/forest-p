"""Distribute initial weights through proven host slots during construction."""


CAPABILITY = "host_shared_init_v1"


def offer(nodes, layout, weight_bytes, min_bytes):
    if layout is None or weight_bytes < min_bytes:
        return None
    remote = [node for node in nodes if node != nodes[0]]
    if len(remote) > len(set(remote)):
        return [layout, weight_bytes]
    return None


def local_result_key(base, leader):
    return f"{base}/local/result-{leader}"


def receive(trainer, base, read_full):
    """Return the ordinary header and state, or the error to acknowledge."""
    rank = trainer.rank
    members = next((group for group in trainer._groups or () if rank in group), (rank,))
    leader = members[0]
    if rank != leader:
        return trainer._read_local(local_result_key(base, leader), leader,
                                   can_borrow=trainer._can_apply_weight_buffer)
    try:
        header, data = read_full()
    except Exception as exc:
        header, data = {"error": f"rank {rank} could not receive initial weights: {exc}"}, b""
    if len(members) > 1:
        error = trainer._publish_local(local_result_key(base, leader), header, data)
        if error is not None:
            return {"error": error}, b""
    return header, data
