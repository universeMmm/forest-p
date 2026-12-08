"""Load the shared settings used to start training on each host."""

from dataclasses import dataclass, field
from datetime import timedelta
import json
from pathlib import Path
import socket

from ._cluster_membership import _validate_topology


@dataclass(frozen=True)
class ClusterConfig:
    nodes: tuple[str, ...]
    prefix: str
    master_addr: str
    master_port: int | None
    timeout_seconds: float
    benchmark: dict = field(repr=False)

    def launch_kwargs(self, *, node_rank: int | None = None) -> dict:
        """Resolve this host and return arguments for forest_p.cluster.launch."""
        num_nodes = len(self.nodes)
        if node_rank is None and num_nodes == 1:
            node_rank = 0
        if node_rank is None:
            hostname = socket.gethostname()
            ranks = {host.casefold(): rank for rank, host in enumerate(self.nodes)}
            if hostname.casefold() not in ranks:
                raise ValueError(f"Local hostname {hostname!r} is absent from configured nodes: {', '.join(self.nodes)}")
            node_rank = ranks[hostname.casefold()]
        _validate_topology(num_nodes, node_rank)
        return dict(node_rank=node_rank, num_nodes=num_nodes, prefix=self.prefix,
                    master_addr=self.master_addr, master_port=self.master_port,
                    timeout_seconds=self.timeout_seconds)


def load_cluster_config(path: str | Path) -> ClusterConfig:
    """Read a JSON topology. List order determines node ranks and the Store host."""
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read cluster configuration {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Cluster configuration must be a JSON object")
    unknown = config.keys() - {"nodes", "prefix", "master_addr", "master_port", "timeout_seconds", "benchmark"}
    if unknown:
        raise ValueError(f"Unknown cluster configuration fields: {', '.join(sorted(unknown))}")

    nodes = config.get("nodes")
    if (not isinstance(nodes, list) or not nodes
            or any(not isinstance(host, str) or not host or any(ch.isspace() for ch in host) for host in nodes)):
        raise ValueError("nodes must be a nonempty list of hostnames")
    if len({host.casefold() for host in nodes}) != len(nodes):
        raise ValueError("nodes must contain distinct hostnames")

    prefix = config.get("prefix")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a nonempty job namespace")

    master_addr = config.get("master_addr", "127.0.0.1" if len(nodes) == 1 else None)
    if not isinstance(master_addr, str) or not master_addr or any(ch.isspace() for ch in master_addr):
        raise ValueError("master_addr must be a hostname or IP address")
    master_port = config.get("master_port")
    if master_port is not None or len(nodes) > 1:
        if type(master_port) is not int or not 1 <= master_port <= 65535:
            raise ValueError("master_port must be an integer from 1 to 65535")

    timeout_seconds = config.get("timeout_seconds", 360)
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds < timedelta.max.total_seconds():
        raise ValueError("timeout_seconds must be a finite positive number of seconds")
    benchmark = config.get("benchmark", {})
    if not isinstance(benchmark, dict):
        raise ValueError("benchmark must be a JSON object")
    return ClusterConfig(tuple(nodes), prefix, master_addr, master_port, timeout_seconds, benchmark)
