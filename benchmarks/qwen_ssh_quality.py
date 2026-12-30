"""Check a physical two-Mac Qwen control and its single-root SSH-loss takeover."""

from benchmarks.compare_qwen_cluster import _hash, _require
from benchmarks.qwen_cluster import _json
from benchmarks.qwen_link_quality import _phase
from benchmarks.qwen_queue_quality import validate_run


def verify_runs(reference, shrink, hosts):
    """Compare 32 uninterrupted updates to 16 committed and 16 resumed updates.

    Supply host digests in original rank order. The caller binds the control
    seed to the trial, verifies the interrupted checkpoint and checks files.
    This gate only compares the two completed training receipts.
    """
    try:
        _require(isinstance(hosts, (list, tuple)) and len(hosts) == 2 and hosts[0] != hosts[1],
                 "Expected two distinct hosts in rank order")
        for host in hosts:
            _hash(host, "host digest")

        # Only the control has all 32 sets of worker receipts. Validate the
        # fixed Qwen workload separately from restart and export metadata.
        control = {k: v for k, v in reference.items() if k not in ("adapter_export", "recovery")}
        validate_run(control, "pair", reference["contract"]["seed"])
        reports = dict(reference=reference, shrink=shrink)
        _phase(reports, "reference", hosts)
        result = _phase(reports, "shrink", hosts)

        # JSON types matter for checkpoint identity (e.g. 32.0 and 32 compare
        # equal in Python but give different workload keys).
        expected = dict(reference["contract"], devices=["mps"], mode="single")
        _require(_json(shrink["contract"]) == _json(expected), "Restart workload changed")
        _require(shrink["workers"][0]["node_rank"] == 0, "Original coordinator must take over")
        _require(reference["adapter_export"]["config_sha256"] == shrink["adapter_export"]["config_sha256"],
                 "PEFT configuration changed")
        return result
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed SSH recovery receipt ({exc})") from exc
