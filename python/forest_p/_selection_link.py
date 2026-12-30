"""Opt-in Store-path observations for rechecking device selection evidence."""

from statistics import median
from time import perf_counter_ns


_SIZE = 64 * 1024
_ROUNDS = 3
_FORMAT = dict(schema=1, method="store_round_trip", payload_bytes=_SIZE, rounds=_ROUNDS)
_METRICS = ("latency_seconds", "upload_seconds", "download_seconds")


def observe(scope, node_rank, num_nodes):
    """Run once on every host in the same fresh Store namespace.

    Only host zero returns the JSON-compatible summary. It measures complete
    request/response times on its own clock. Upload has a 64 KiB reply from
    the peer, download a 64 KiB request to it. Both include the reverse
    control message, the Store and host scheduling. These are round trips,
    not one-way transfer times or estimates of physical link bandwidth.

    A missing peer raises the Store's configured timeout. A failed exchange
    must abort selection on all hosts, just like a failed training probe.
    """
    if type(num_nodes) is not int or num_nodes < 1 or type(node_rank) is not int or not 0 <= node_rank < num_nodes:
        raise ValueError("Invalid link observation topology")
    report = dict(_FORMAT, num_nodes=num_nodes, peers=[])
    if num_nodes == 1:
        return report

    block = bytes(range(256)) * (_SIZE // 256)
    control = b"."
    # Warm up both connections, then interleave all three measurements.
    messages = [(control, control)] + [(control, control), (control, block), (block, control)] * _ROUNDS
    for peer in ([node_rank] if node_rank else range(1, num_nodes)):
        samples = {metric: [] for metric in _METRICS}
        for i, (request, reply) in enumerate(messages):
            stem = f"selection/link/{peer}/{i}"
            outgoing, incoming = stem + "/request", stem + "/response"
            if node_rank:
                if scope.get(outgoing) != request:
                    scope.set(incoming, b"error")
                    raise RuntimeError("Invalid Store link request")
                scope.set(incoming, reply)
                continue

            start = perf_counter_ns()
            scope.set(outgoing, request)
            response = scope.get(incoming)
            elapsed = max(1, perf_counter_ns() - start) * 1e-9
            # The response proves the peer finished reading the request.
            scope.delete_key(outgoing)
            scope.delete_key(incoming)
            if response != reply:
                raise RuntimeError(f"Invalid Store link response from node {peer}")
            if i:
                samples[_METRICS[(i - 1) % len(_METRICS)]].append(elapsed)
        if node_rank:
            return None
        report["peers"].append(dict(node_rank=peer, **{k: median(v) for k, v in samples.items()}))
    return report


def _valid(report):
    if not isinstance(report, dict):
        return False
    for key, expected in _FORMAT.items():
        if type(report.get(key)) is not type(expected) or report[key] != expected:
            return False
    count, peers = report.get("num_nodes"), report.get("peers")
    if type(count) is not int or not isinstance(peers, list) or count != len(peers) + 1:
        return False
    for rank, row in enumerate(peers, 1):
        if not isinstance(row, dict) or type(row.get("node_rank")) is not int or row["node_rank"] != rank:
            return False
        for metric in _METRICS:
            if type(row.get(metric)) not in (int, float) or not 0 < row[metric] < 1e20:
                return False
    return True


def changed(previous, current):
    """Reject incomparable evidence or a doubling/halving of at least 1 ms.

    The absolute floor avoids invalidating profiles on microsecond jitter.
    The caller keys records by the actual registered host roster.
    """
    if not _valid(previous) or not _valid(current) or previous["num_nodes"] != current["num_nodes"]:
        return True
    for old, new in zip(previous["peers"], current["peers"]):
        for metric in _METRICS:
            low, high = sorted((old[metric], new[metric]))
            if high >= 2 * low and high - low >= .001:
                return True
    return False
