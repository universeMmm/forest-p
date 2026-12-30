"""Offline checks for a physical Qwen job resumed after losing both SSH connections."""

from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _json
from benchmarks.qwen_link_quality import _phase
from benchmarks.qwen_queue_quality import validate_run
from benchmarks.qwen_ssh_quality import verify_runs as verify_shrink


def verify_runs(reference, restarted, hosts, *, single):
    """Compare a 32-step control to an explicit restart from step 16.

    Pass both host digests in original rank order, even for a single-host
    restart. The caller verifies the interrupted job, seed and files.
    """
    _require(type(single) is bool, "Specify the intended restart topology")
    if single:
        return verify_shrink(reference, restarted, hosts)

    try:
        _require(isinstance(hosts, (list, tuple)) and len(hosts) == 2 and hosts[0] != hosts[1],
                 "Expected two distinct hosts in rank order")
        for host in hosts:
            _hash(host, "host digest")
        control = {k: v for k, v in reference.items() if k not in ("adapter_export", "recovery")}
        validate_run(control, "pair", reference["contract"]["seed"])

        # _phase checks both the full history and the fresh worker shard
        # receipts via _verify_end. Only the suffix generates Store traffic.
        reports = dict(reference=reference, same=restarted)
        _phase(reports, "reference", hosts)
        result = _phase(reports, "same", hosts)
        _require(_json(restarted["contract"]) == _json(reference["contract"]), "Restart workload changed")
        for rank, worker in enumerate(restarted["workers"]):
            _require(worker["node_rank"] == rank, "Restarted node order changed")
            _require(worker["trajectory_sha256"] == reference["workers"][rank]["trajectory_sha256"],
                     "Different same-topology trajectory")
        return result
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed Qwen restart receipt ({exc})") from exc
