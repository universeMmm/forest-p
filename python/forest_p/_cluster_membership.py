"""Discover a host's training devices and assign global worker ranks."""

from dataclasses import dataclass, field
import json
import re
import socket
import sys

from ._detect import pytorch_status


_MANAGED_STORE_NODE = "managed_store_node_v2"
_CPU_WORKERS = "cpu_workers_v1"
_MAX_CPU_WORKERS = 256


@dataclass(frozen=True)
class ClusterRank:
    rank: int
    local_rank: int
    node_rank: int
    host: str
    device: str


@dataclass(frozen=True)
class ClusterMembership:
    num_nodes: int
    node_rank: int
    ranks: tuple[ClusterRank, ...]
    _native_libuv: bool = field(default=False, kw_only=True, repr=False, compare=False)
    selection: dict | None = field(default=None, kw_only=True, compare=False)

    @property
    def world_size(self):
        return len(self.ranks)

    @property
    def local_ranks(self):
        return tuple(lane for lane in self.ranks if lane.node_rank == self.node_rank)


def discover_local_devices() -> tuple[str, ...]:
    """Report visible PyTorch CUDA ordinals, MPS, then CPU, independently of LOCAL_RANK."""
    status = pytorch_status()
    if not status["available"]:
        return ("cpu",)
    # Startup already checked and imported the tensor adapter. A CPU-only build needs no CUDA calls.
    torch = sys.modules["torch"]
    devices = []
    if torch.version.cuda is not None:
        try:
            if torch.cuda.is_available():
                devices.extend(f"cuda:{i}" for i in range(torch.cuda.device_count()))
        except (AttributeError, OSError, RuntimeError, AssertionError):
            pass
    if status["mps_available"]:
        devices.append("mps")
    return (*devices, "cpu")


def _ordered(devices):
    if isinstance(devices, (str, bytes)):
        raise ValueError("Expected a collection of training devices")
    devices = tuple(devices)
    cuda = []
    for device in devices:
        if device in ("cpu", "mps"):
            continue
        if not isinstance(device, str) or not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
            raise ValueError(f"Invalid training device {device!r}")
        cuda.append((int(device[5:]), device))
    if "cpu" not in devices or len(set(devices)) != len(devices):
        raise ValueError("A node must register CPU once and each accelerator at most once")
    return [d for _, d in sorted(cuda)] + [d for d in ("mps", "cpu") if d in devices]


def _validate_topology(num_nodes, node_rank):
    if type(num_nodes) is not int or num_nodes < 1:
        raise ValueError("num_nodes must be a positive integer")
    if type(node_rank) is not int or not 0 <= node_rank < num_nodes:
        raise ValueError("node_rank must be an integer in [0, num_nodes)")


def _validate_cpu_workers(count):
    if type(count) is not int or not 1 <= count <= _MAX_CPU_WORKERS:
        raise ValueError(f"cpu_workers must be an integer in [1, {_MAX_CPU_WORKERS}]")


def _offer(num_nodes, node_rank, devices, host, cpu_workers):
    try:
        _validate_topology(num_nodes, node_rank)
        _validate_cpu_workers(cpu_workers)
        identity = socket.gethostname() if host is None else host
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("A node needs a nonempty host identifier")
        names = _ordered(discover_local_devices() if devices is None else devices)
        # Keep the v1 device list unchanged so one-CPU jobs can enroll older hosts.
        return dict(num_nodes=num_nodes, node_rank=node_rank, host=identity, devices=names,
                    **{_CPU_WORKERS: cpu_workers})
    except Exception as exc:
        # A node with a bad local configuration must still wake the rest of its rendezvous.
        return {"error": f"{type(exc).__name__}: {exc}"}


def _managed_listener(nodes):
    claims = [node[_MANAGED_STORE_NODE] for node in nodes if _MANAGED_STORE_NODE in node]
    if not claims:
        return 0
    owner = claims[0]
    if (type(owner) is not int or not 0 < owner < len(nodes) or len(claims) != len(nodes)
            or any(type(claim) is not int or claim != owner for claim in claims)
            or any(node.get("managed_store_v1") is not True for node in nodes)):
        raise ValueError("Nodes disagree on the managed Store node")
    return owner


def _worker_counts(nodes):
    counts = [node.get(_CPU_WORKERS, 1) for node in nodes]
    for count in counts:
        _validate_cpu_workers(count)
    if max(counts) > 1 and any(_CPU_WORKERS not in node for node in nodes):
        raise ValueError("Multi-CPU jobs require every node to support cpu_workers")
    return counts


def _check_selection(nodes):
    policy = nodes[0].get("selection_v1")
    if any(node.get("selection_v1") != policy for node in nodes):
        raise ValueError("Nodes disagree on automatic device selection")


def _layout(first, read):
    if "error" in first:
        raise ValueError(first["error"])
    count = first["num_nodes"]
    nodes = {}
    hosts = set()
    for ticket in range(1, count + 1):
        item = first if ticket == 1 else read(f"offer/{ticket}")
        if "error" in item:
            raise ValueError(item["error"])
        rank, host = item["node_rank"], item["host"]
        if item["num_nodes"] != count:
            raise ValueError("Nodes disagree on num_nodes")
        if rank in nodes or host in hosts:
            raise ValueError(f"Duplicate node rank or host identifier: {rank}, {host!r}")
        if item["devices"] != _ordered(item["devices"]):
            raise ValueError(f"Node {rank} offered a noncanonical device order")
        nodes[rank] = item
        hosts.add(host)
    ordered = [nodes[i] for i in range(count)]
    _managed_listener(ordered)
    _worker_counts(ordered)
    _check_selection(ordered)
    return ordered


def register_cluster(store, *, prefix: str, num_nodes: int, node_rank: int,
                     devices=None, host: str | None = None, cpu_workers=1, _managed_libuv=None,
                     _managed_store_node=0, _selection=None) -> ClusterMembership:
    """Call once on each host, before starting its device workers, using a fresh session prefix.

    The first arrival coordinates admission. All advertised nodes confirm the same ordered manifest.
    A disconnected participant is bounded by the Store's timeout. The Store retains one manifest,
    one terminal result and per-node admission records. Reuse a Store with a new prefix for retries.
    Host identifiers must be unique; supply explicit names if machines share a default hostname.
    A host may request multiple CPU workers. All nodes must support that option for such a job.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Cluster registration needs a fresh, nonempty prefix")
    stem = f"{prefix}/membership-v1/"
    def read(key):
        return json.loads(store.get(stem + key))
    def write(key, value):
        store.set(stem + key, json.dumps(value, allow_nan=False, separators=(",", ":")).encode())

    offer = _offer(num_nodes, node_rank, devices, host, cpu_workers)
    if _selection is not None and "error" not in offer:
        offer["selection_v1"] = _selection
    if type(_managed_libuv) is bool and "error" not in offer:
        offer["managed_store_v1"] = True
        if _managed_store_node:
            offer[_MANAGED_STORE_NODE] = _managed_store_node
        if node_rank == _managed_store_node:
            offer["owner_libuv"] = _managed_libuv
    ticket = store.add(stem + "arrivals", 1)
    if ticket == 1:
        write("offer/1", offer)
        try:
            nodes = _layout(offer, read)
            write("manifest", {"nodes": nodes})
        except Exception as exc:
            write("manifest", {"error": str(exc)})
    else:
        first = read("offer/1")
        if ticket <= first.get("num_nodes", 0):
            write(f"offer/{ticket}", offer)

    manifest = read("manifest")
    if "error" in manifest:
        raise ValueError(f"Cluster registration failed: {manifest['error']}")
    nodes = manifest["nodes"]
    listener = _managed_listener(nodes)
    if listener != _managed_store_node:
        raise ValueError("Nodes disagree on the managed Store node")
    # Check even when an older coordinator supplied the manifest. Withhold readiness
    # when it would otherwise commit a layout with just one CPU worker on each host.
    try:
        counts = _worker_counts(nodes)
        _check_selection(nodes)
        if ticket <= len(nodes) and (len(nodes) != num_nodes or nodes[node_rank] != offer):
            raise ValueError("Cluster manifest does not match the local worker offer")
    except ValueError as exc:
        raise ValueError(f"Cluster registration failed: {exc}") from exc
    if ticket <= len(nodes):
        store.set(stem + f"ready/{ticket}", b"1")
    if ticket == 1:
        try:
            for i in range(2, len(nodes) + 1):
                store.get(stem + f"ready/{i}")
            if store.add(stem + "arrivals", 0) != len(nodes):
                raise ValueError("More host registrations than declared nodes")
            write("committed", {})
        except Exception as exc:
            write("committed", {"error": str(exc)})
    result = read("committed")
    if "error" in result:
        raise ValueError(f"Cluster registration failed: {result['error']}")
    if ticket > len(nodes):
        raise ValueError("Cluster session is already registered; use a fresh prefix")
    lanes = []
    for entry, count in zip(nodes, counts, strict=True):
        devices = entry["devices"] + ["cpu"] * (count - 1)
        for local_rank, device in enumerate(devices):
            lanes.append(ClusterRank(len(lanes), local_rank, entry["node_rank"], entry["host"], device))
    native_libuv = (len(nodes) > 1 and nodes[listener].get("owner_libuv") is True
                    and all(node.get("managed_store_v1") is True for node in nodes)
                    and all("owner_libuv" not in node for i, node in enumerate(nodes) if i != listener))
    return ClusterMembership(len(nodes), node_rank, tuple(lanes), _native_libuv=native_libuv)
