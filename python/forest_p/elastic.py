"""One-time optional host admission before a fixed-membership cluster launch."""

from dataclasses import dataclass, replace
import json
import socket
import time
from uuid import uuid4

from . import cluster
from ._optional import require_torch


@dataclass(frozen=True)
class HostAdmission:
    """nodes maps compact cluster node ranks to the original physical IDs."""

    nodes: tuple[int, ...]
    physical_rank: int
    store_node_rank: int
    host: str

    @property
    def node_rank(self):
        """A late optional host has no compact rank and must not launch."""
        return self.nodes.index(self.physical_rank) if self.physical_rank in self.nodes else None

    @property
    def rank_map(self):
        return {physical: compact for compact, physical in enumerate(self.nodes)}


def _nodes(values):
    if (not isinstance(values, (tuple, list))
            or any(type(n) is not int or n < 0 for n in values) or len(set(values)) != len(values)):
        raise ValueError("Expected distinct nonnegative physical node IDs")
    return sorted(values)


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def register_hosts(store, *, prefix, node_rank, required, optional=(), root_node=None,
                   store_node_rank=None, host=None, optional_wait_seconds=1., timeout_seconds=300,
                   required_first=False):
    """Freeze a single roster with Store.compare_set. Use a fresh prefix per attempt.

    The grace period starts once all required hosts have registered. Helpers
    cannot reserve a seat while waiting for required hosts. They may time out
    locally without failing the job. The overall registration deadline caps
    the grace period. Blocking transport calls also depend on the Store timeout.
    No host can change a committed roster, even after a training failure.
    The default order is root then physical ID. Set required_first=True
    on all hosts before the first launch to place all other required nodes
    before optional ones. This permits dropping all helpers on a static
    checkpoint restart if the surviving workers are the original prefix.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("A fresh nonempty prefix is required")
    if type(required_first) is not bool:
        raise ValueError("required_first must be a boolean")
    required, optional = _nodes(required), _nodes(optional)
    if not required or set(required).intersection(optional):
        raise ValueError("Use disjoint lists with at least one required host")
    if type(node_rank) is not int or node_rank not in required + optional:
        raise ValueError("Unknown physical node_rank")
    root = required[0] if root_node is None else root_node
    owner = required[0] if store_node_rank is None else store_node_rank
    if any(type(n) is not int or n not in required for n in (root, owner)):
        raise ValueError("Both root_node and store_node_rank must be required hosts")
    if (type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds < 1e12
            or type(optional_wait_seconds) not in (int, float) or not 0 <= optional_wait_seconds < 1e12):
        raise ValueError("Use a positive timeout and a finite nonnegative optional wait")
    host = socket.gethostname() if host is None else host
    if not isinstance(host, str) or not host.strip():
        raise ValueError("A nonempty host identity is required")

    policy = dict(required=required, optional=optional, root=root, owner=owner, wait=optional_wait_seconds)
    if required_first:
        policy["required_first"] = True
    key = f"{prefix}/host-admission-v1"
    identity = [host, uuid4().hex]
    local = str(node_rank)
    deadline = time.monotonic() + timeout_seconds
    grace = None
    if node_rank in optional:
        # An early helper can go away before the job exists. It must not
        # establish a policy or leave any state for a future required host.
        while not store.check([key]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Optional host timed out before admission")
            time.sleep(min(.01, remaining))
        raw = store.get(key)
    else:
        raw = store.compare_set(key, b"", _encode(dict(policy=policy, members={}, closed=False)))
    while True:
        current = json.loads(raw)
        if "error" in current:
            error_type = TimeoutError if current.get("timeout") else ValueError
            raise error_type(current["error"])
        members = current["members"]
        present = set(map(int, members))
        missing = set(required) - present
        if current["closed"]:
            if current["policy"] != policy or missing or present - set(required + optional):
                raise ValueError("Committed roster differs from requested policy. Use a fresh prefix")
            if node_rank in present and members[local] != identity:
                raise ValueError("Host already registered. Use a fresh prefix")
            if required_first:
                nodes = (root, *sorted(set(required) - {root}), *sorted(present - set(required)))
            else:
                nodes = (root, *sorted(present - {root}))
            return HostAdmission(nodes, node_rank, nodes.index(owner), host)

        now = time.monotonic()
        if current["policy"] != policy:
            current = dict(error="Hosts disagree on required, optional, order, root, Store or wait settings")
        elif local in members and members[local] != identity:
            current = dict(error="Duplicate physical node rank")
        elif local not in members and any(value[0] == host for value in members.values()):
            current = dict(error="Duplicate host identity")
        elif now >= deadline and node_rank in optional:
            if local not in members:
                raise TimeoutError("Optional host timed out before admission")
            # Withdraw only our own uncommitted offer. A concurrent commit
            # wins if it happened first, in which case this host must launch.
            del members[local]
            updated = _encode(current)
            raw = store.compare_set(key, raw, updated)
            if raw == updated:
                raise TimeoutError("Optional host timed out before admission")
            continue
        elif now >= deadline and missing:
            current = dict(error=f"Timed out waiting for required hosts {sorted(missing)}", timeout=True)
        elif local not in members and (node_rank in required or not missing):
            members[local] = identity
            if len(members) == len(required) + len(optional) or (
                    not optional_wait_seconds and len(members) == len(required)):
                current["closed"] = True
        else:
            if not missing and grace is None:
                grace = min(deadline, now + optional_wait_seconds)
            if node_rank in required and grace is not None and now >= grace:
                current["closed"] = True
            else:
                wake = grace if grace is not None and node_rank in required else deadline
                time.sleep(max(0., min(.01, wake - now)))
                raw = store.get(key)
                continue
        # Claims, conflicts, timeout and final roster use the same conditional
        # write. A late arrival cannot replace a successful or failed decision.
        raw = store.compare_set(key, raw, _encode(current))


def launch(worker, *, store, prefix, node_rank, required, optional=(), root_node=None,
           store_node_rank=None, host=None, optional_wait_seconds=1., timeout_seconds=300,
           args=(), device_selection=None, cpu_workers=1, cpu_thread_budget=None,
           cuda_host_thread_budget=None, required_first=False):
    """Return (admission, membership) or (admission, None) for a late helper.

    Use a raw, externally held FileStore or TCPStore with no fixed world size.
    The caller must keep it alive on a required host for the entire job. All
    input node IDs, including policy.root_node and root cost indices, are
    physical. Workers see compact node ranks with the training root at 0.
    With required_first=True, other required hosts precede all helpers.
    Use fixed_devices for a stable worker per host across launches.
    fixed_ranks always refers to the post-admission worker roster.
    A committed participant's failure follows cluster.launch failure semantics.
    Retry from a checkpoint in a new namespace. No hot joining or removal.
    """
    dist = require_torch().distributed
    if not isinstance(store, (dist.FileStore, dist.TCPStore)):
        raise TypeError("Optional hosts require an external raw FileStore or TCPStore")
    if device_selection is not None:
        if not isinstance(device_selection, cluster.AutoDevices):
            raise TypeError("device_selection must be AutoDevices or None")
        if root_node is None:
            root_node = device_selection.root_node
        elif device_selection.root_node not in (None, root_node):
            raise ValueError("Conflicting physical root_node settings")
    admission = register_hosts(store, prefix=prefix, node_rank=node_rank, required=required, optional=optional,
                               root_node=root_node, store_node_rank=store_node_rank, host=host,
                               optional_wait_seconds=optional_wait_seconds, timeout_seconds=timeout_seconds,
                               required_first=required_first)
    if admission.node_rank is None:
        return admission, None
    if device_selection is not None:
        costs = device_selection.root_costs_seconds
        if costs and max(admission.nodes) >= len(costs):
            raise ValueError("Provide root costs indexed by original physical node ID")
        devices = device_selection.fixed_devices
        if devices and max(admission.nodes) >= len(devices):
            raise ValueError("Provide device names indexed by original physical node ID")
        device_selection = replace(device_selection, root_node=0,
                                   fixed_devices=tuple(devices[n] for n in admission.nodes) if devices else None,
                                   root_costs_seconds=tuple(costs[n] for n in admission.nodes) if costs else ())
    result = cluster.launch(
        worker, store=store, prefix=f"{prefix}/training-v1", host=admission.host, args=args,
        node_rank=admission.node_rank, num_nodes=len(admission.nodes), timeout_seconds=timeout_seconds,
        store_node_rank=admission.store_node_rank if isinstance(store, dist.TCPStore) else None,
        device_selection=device_selection, cpu_workers=cpu_workers, cpu_thread_budget=cpu_thread_budget,
        cuda_host_thread_budget=cuda_host_thread_budget)
    return admission, result
