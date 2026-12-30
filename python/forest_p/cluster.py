"""Launch the sample-parallel training workers on each participating host."""
from dataclasses import dataclass, field, replace
from datetime import timedelta
import json
import math
import multiprocessing
from multiprocessing.connection import wait
import os
import signal
import socket
import sys
import threading
import time

from ._cluster_config import load_cluster_config as load_cluster_config
from ._cluster_membership import ClusterMembership, ClusterRank, _validate_topology, register_cluster
from . import _device_selection
from ._device_selection import AutoDevices as AutoDevices
from ._optional import require_torch
from .hybrid import HybridTrainer, _cpu_capacity


@dataclass(frozen=True)
class _Endpoint:
    kind: str
    address: str
    port: int = 0

    def connect(self, dist, timeout):
        if self.kind == "tcp":
            return dist.TCPStore(self.address, self.port, None, False, timeout, wait_for_workers=False, use_libuv=False)
        store = dist.FileStore(self.address, -1)
        store.set_timeout(timeout)
        return store


class _WorkerCPUBudget:
    """Manage the intra-op team on a spawned worker's entry thread."""

    _thread_environment = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_PROC_BIND",
                           "TORCH_NUM_THREADS", "MKL_NUM_THREADS",
                           "MKL_DOMAIN_NUM_THREADS", "MKL_DYNAMIC", "GOMP_CPU_AFFINITY", "KMP_AFFINITY",
                           "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS")

    def __init__(self, torch, ceiling):
        self.torch = torch
        self.original = torch.get_num_threads()
        self.ceiling = min(ceiling, self.original)
        self.expected = self.original
        self.owner = threading.get_ident()
        self.active = not self._externally_configured()

    def _externally_configured(self):
        return any(os.environ.get(k) for k in self._thread_environment)

    def _owns(self):
        if not self.active or threading.get_ident() != self.owner:
            return False
        if self._externally_configured() or self.torch.get_num_threads() != self.expected:
            self.active = False
        return self.active

    def _set(self, value):
        if value != self.expected:
            self.torch.set_num_threads(value)
            self.expected = value

    def before_compute(self):
        if self._owns():
            available = self.ceiling if sys.platform == "win32" else _cpu_capacity(self.ceiling)
            # Unknown reads keep the last confirmed restriction. The first unknown
            # still honors the explicitly delegated ceiling.
            self._set(min(self.expected, self.ceiling) if available is None else available)

    def use_ceiling(self):
        if self._owns():
            self._set(self.ceiling)

    def close(self):
        if self._owns():
            self._set(self.original)
        self.active = False


def _cpu_worker_teams(workers, native_threads, ceiling):
    linux_affinity = sys.platform.startswith("linux") and hasattr(os, "sched_getaffinity")
    cpus = sorted(os.sched_getaffinity(0)) if linux_affinity else ()
    capacity = len(cpus) if linux_affinity else (getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    threads = min(max(workers, native_threads), capacity)
    if ceiling is not None:
        threads = min(threads, ceiling)
    if threads < workers:
        raise ValueError("Multiple CPU workers need at least one available CPU and one budgeted thread each")

    team_size, extra_threads = divmod(threads, workers)
    mask_size, extra_cpus = divmod(len(cpus), workers)
    teams = []
    start = 0
    for index in range(workers):
        stop = start + mask_size + (index < extra_cpus)
        teams.append((team_size + (index < extra_threads), tuple(cpus[start:stop])))
        start = stop
    return teams


def _pin_cpu_worker(cpus):
    # Pin the entry thread first. PyTorch or the launcher may already have started helpers.
    os.sched_setaffinity(0, cpus)
    main = os.getpid()
    for task in os.listdir("/proc/self/task"):
        tid = int(task)
        if tid != main:
            try:
                os.sched_setaffinity(tid, cpus)
            except ProcessLookupError:
                continue  # The worker thread exited after enumeration.


@dataclass
class ClusterContext:
    """Local worker identity and the global training pool committed by all hosts."""
    member: ClusterRank
    membership: ClusterMembership
    device: object
    store: object
    _cpu_thread_budget: object = field(default=None, kw_only=True, repr=False, compare=False)
    _retire_body_owner: int | None = field(default=None, kw_only=True, repr=False, compare=False)
    _retirement_flushes: list | None = field(default=None, kw_only=True, repr=False, compare=False)
    _trainers: int = field(default=0, init=False, repr=False)
    _first_batch: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _selection_steps: list = field(default_factory=list, init=False, repr=False, compare=False)
    _loop_timing: list = field(default_factory=list, init=False, repr=False, compare=False)

    def report_training_time(self, seconds, *, steps):
        """Optionally report one synchronized update interval for a custom worker.

        Call once on rank zero during the real job. Exclude setup and validation,
        and count only steps executed by this launch. TrainingJob does this itself.
        """
        if self.rank != 0 or "explanation" not in (self.membership.selection or {}):
            raise ValueError("report_training_time requires rank zero and explain_selection=True")
        if self._loop_timing:
            raise ValueError("Training time already reported")
        if (type(steps) is not int or not 0 <= steps <= 2**63 - 1
                or type(seconds) not in (float, int) or not 0 <= seconds < 1e20):
            raise ValueError("Expected finite non-negative training seconds and integer steps")
        self._loop_timing.extend((seconds, steps))

    @property
    def rank(self):
        return self.member.rank

    @property
    def local_rank(self):
        return self.member.local_rank

    @property
    def node_rank(self):
        return self.member.node_rank

    @property
    def world_size(self):
        return self.membership.world_size

    @property
    def devices(self):
        return self.membership.ranks

    def trainer(self, model, optimizer=None, *, dynamic=True, approximate_weights=False, approximate_gradients=False,
                first_batch_calibration=False, cuda_bulk_gradients=False, frozen_base=False, _restored_base=None):
        """Construct the same global collective on every worker, in the same call order.

        The optional approximate transport modes change training numerics. All
        participants must opt in and agree on supported grouped transport.
        First-batch calibration also requires unanimous opt-in and a deterministic,
        sample-separable FP32 callback. See HybridTrainer for the training contract.
        cuda_bulk_gradients only changes gradient installation on an eligible CUDA root.
        """
        prefix = f"training/{self._trainers}"
        self._trainers += 1
        nodes = tuple(lane.node_rank for lane in self.membership.ranks)
        if (not 0 <= self.rank < len(nodes) or self.member != self.membership.ranks[self.rank] or
                (self.membership.selection is None and set(nodes) != set(range(self.membership.num_nodes)))):
            nodes = ()  # Without a consistent membership, keep the public flat framing.
        options = {}
        if _restored_base is not None:
            options["_restored_base"] = _restored_base
        if self._trainers == 1 and self.membership.selection and "partition_hint" in self.membership.selection:
            options["_partition_context"] = self.membership
        trainer = HybridTrainer(model, optimizer, self.store, rank=self.rank, world_size=self.world_size,
                                device=self.device, prefix=prefix, dynamic=dynamic, _cluster_nodes=nodes,
                                _retire_body_owner=self._retire_body_owner, _native_libuv=self.membership._native_libuv,
                                approximate_weights=approximate_weights, approximate_gradients=approximate_gradients,
                                first_batch_calibration=first_batch_calibration, cuda_bulk_gradients=cuda_bulk_gradients,
                                frozen_base=frozen_base, **options)
        selection = self.membership.selection
        if self.rank == 0 and selection and ("history_key" in selection or "explanation" in selection
                                             or selection.get("source") == "checkpoint"):
            if "history_key" in selection:
                trainer._selection_trace = self._first_batch
            # Shared by successive trainers without retaining the model or
            # counting records restored from a previous process.
            if not self._selection_steps:
                self._selection_steps.append(0)
            trainer._selection_steps = self._selection_steps
        if self._cpu_thread_budget is not None:
            trainer._worker_cpu_budget = self._cpu_thread_budget
        if self._retirement_flushes is not None and trainer._retire_bodies is not None:
            # Retain only the Store cleanup, so dropping a trainer releases its model.
            self._retirement_flushes.append(trainer._retire_bodies.retire)
        return trainer


# These exact TCPStore constructor checks occur before native socket adoption.
# PyTorch 2.4 uses "build without" and "an listen fd" in its diagnostics.
_LIBUV_PRE_ADOPTION_ERRORS = frozenset((
    "use_libuv was requested but PyTorch was build without libuv support",
    "use_libuv was requested but PyTorch was built without libuv support",
    "use_libuv was requested but PyTorch was built without libuv support, run with USE_LIBUV=0 to disable it.",
    "The libuv TCPStore backend does not support initialization with an listen fd. "
    'Please switch to the legacy TCPStore by setting environment variable USE_LIBUV to "0".',
))


def _managed_server(dist, listener, address, port, timeout, prefer_libuv):
    if prefer_libuv:
        deadline = time.monotonic() + timeout.total_seconds()
        # Retain Python ownership *only* on an explicit pre-adoption rejection.
        # For every other result native code may have adopted or closed this fd.
        rejected = False
        try:
            return dist.TCPStore(address, port, None, True, timeout, wait_for_workers=False,
                                 use_libuv=True, master_listen_fd=listener.fileno())
        except RuntimeError as exc:
            rejected = str(exc) in _LIBUV_PRE_ADOPTION_ERRORS
            if not rejected:
                raise
        finally:
            if not rejected:
                listener.detach()
        remaining = deadline - time.monotonic()
        if remaining < .001:
            raise TimeoutError("Managed Store startup deadline expired")
        timeout = timedelta(seconds=remaining)
    return dist.TCPStore(address, port, None, True, timeout, wait_for_workers=False,
                         use_libuv=False, master_listen_fd=listener.detach())


def _open_store(dist, store, num_nodes, node_rank, address, port, timeout, *, managed_node_rank=0):
    if store is not None:
        if address is not None or port is not None:
            raise ValueError("Choose an existing Store or a rendezvous address")
        if isinstance(store, dist.FileStore):
            endpoint = _Endpoint("file", store.path)
        elif isinstance(store, dist.TCPStore):
            endpoint = _Endpoint("tcp", store.host, store.port)
        else:
            raise TypeError("Spawned workers need a reconnectable TCPStore or FileStore")
        # Each launch uses its own timeout, including concurrent jobs sharing a caller's Store.
        return endpoint.connect(dist, timeout), endpoint
    _validate_topology(num_nodes, node_rank)
    if num_nodes != 1 and (not address or not port):
        raise ValueError("Multi-host launch requires a shared Store or master_addr and master_port")
    address = address or "127.0.0.1"
    if node_rank == managed_node_rank:
        # Hold the listening socket throughout creation, including when using an ephemeral local port.
        family, socktype, proto, _, bind_address = socket.getaddrinfo(
            address, port or 0, type=socket.SOCK_STREAM)[0]
        with socket.socket(family, socktype, proto) as listener:
            if os.name == "posix":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            elif os.name == "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(bind_address)
            port = listener.getsockname()[1]
            server = _managed_server(dist, listener, address, port, timeout, os.name == "posix" and num_nodes > 1)
        return server, _Endpoint("tcp", address, port)
    endpoint = _Endpoint("tcp", address, port)
    return endpoint.connect(dist, timeout), endpoint


def _record_failure(scope, message, *, observer=None):
    try:
        scope.compare_set("failed", b"", message.encode("utf-8", errors="backslashreplace"))
        if observer is not None:
            scope.set(f"failure-read/{observer}", b"1")
    except Exception:
        # A disconnected Store must not replace the original local exception.
        pass


def _finish_worker(flushes, budget):
    actions = list(flushes or ())
    if budget is not None:
        actions.append(budget.close)
    first_error = None
    for action in actions:
        try:
            action()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _worker(entry, args, membership, member, endpoint, prefix, seconds, cpu_thread_budget=None,
            retire_body_owner=None, cpu_affinity=None, stage=""):
    torch = require_torch()
    dist = torch.distributed
    connection = endpoint.connect(dist, timedelta(seconds=seconds))
    scope = dist.PrefixStore(prefix, connection)
    try:
        device = torch.device(member.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if cpu_affinity:
            _pin_cpu_worker(cpu_affinity)
        budget = _WorkerCPUBudget(torch, cpu_thread_budget) if cpu_thread_budget is not None else None
        flushes = [] if retire_body_owner is not None and member.rank == 0 else None
        ctx = ClusterContext(member, membership, device, dist.PrefixStore(stage + "workers", scope),
                             _cpu_thread_budget=budget if device.type == "cpu" else None,
                             _retire_body_owner=retire_body_owner, _retirement_flushes=flushes)
        try:
            if budget is not None and (cpu_affinity is not None or device.type == "cuda" or sys.platform == "win32"):
                budget.use_ceiling()
            trace = (not stage and "explanation" in (membership.selection or {})
                     and membership.num_nodes == membership.world_size == 1)
            if trace:
                callback_start = time.perf_counter()
            entry(ctx, *args)
            if trace:
                scope.set("selection/callback", json.dumps([callback_start, time.perf_counter()]))
            if ctx._first_batch and not stage:
                scope.set("selection/first_batch", json.dumps(ctx._first_batch, allow_nan=False))
            if ctx._selection_steps and not stage:
                scope.set("selection/completed_steps", str(ctx._selection_steps[0]))
            elif ctx._loop_timing and not stage:
                scope.set("selection/completed_steps", str(ctx._loop_timing[1]))
            if ctx._loop_timing and not stage:
                scope.set("selection/loop", json.dumps(ctx._loop_timing, allow_nan=False))
        except BaseException:
            try:
                _finish_worker(flushes, budget)
            except BaseException:
                pass  # Preserve the originating worker failure in the shared error.
            raise
        _finish_worker(flushes, budget)
        returned = f"{stage}returned/{member.rank}"
        scope.set(returned, b"1")
        # Read back the marker before exiting so the launcher's connection can see it.
        scope.get(returned)
    except BaseException as exc:
        _record_failure(scope, f"node {member.node_rank}, rank {member.rank} ({member.device}): {type(exc).__name__}: {exc}")
        raise


def _check_failure(scope):
    if scope.check(["failed"]):
        raise RuntimeError(scope.get("failed").decode(errors="replace"))


def _wait_for_failure_readers(scope, node_rank, num_nodes, seconds):
    # Keep the managed listener alive while the other launchers read the first failure.
    peers = [f"failure-read/{i}" for i in range(num_nodes) if i != node_rank]
    try:
        # Older launchers and hosts lost with the worker cannot acknowledge.
        scope.wait(peers, timedelta(seconds=min(seconds, 5)))
    except Exception:
        # Preserve the job's original exception if a peer or the Store is already gone.
        pass


def _wait_for_hosts(scope, keys, seconds, check_termination):
    end = time.monotonic() + seconds
    while not scope.check(keys):
        check_termination()
        _check_failure(scope)
        if time.monotonic() >= end:
            raise TimeoutError("Timed out waiting for the other cluster hosts to finish")
        time.sleep(.1)
    check_termination()
    _check_failure(scope)


def _wait_for_training(scope, root, seconds, check_termination):
    """An unselected host may be serving the Store for a long-running job."""
    heartbeat = "selection/heartbeat"
    seen = None
    deadline = time.monotonic() + 2 * seconds
    while not scope.check([f"finished/{root}"]):
        check_termination()
        _check_failure(scope)
        value = scope.get(heartbeat) if scope.check([heartbeat]) else None
        if value != seen:
            seen = value
            deadline = time.monotonic() + 2 * seconds
        elif time.monotonic() >= deadline:
            raise TimeoutError(f"Lost training launcher heartbeat on node {root}")
        time.sleep(min(.25, seconds / 3))


class _PreviewStore:
    """Serial registration and policy exchange for exactly one host."""

    def __init__(self):
        self._data = {}

    def add(self, key, increment):
        value = int(self._data.get(key, b"0")) + increment
        self._data[key] = str(value).encode()
        return value

    def set(self, key, value):
        self._data[key] = value.encode() if isinstance(value, str) else bytes(value)

    def get(self, key):
        return self._data[key]

    def wait(self, keys):
        # Only this launcher can publish keys. Fail immediately on a missing one.
        for key in keys:
            self.get(key)


def _selection_settings(kind, store_node_rank, cpu_thread_budget, cuda_host_thread_budget):
    if store_node_rank is not None and kind != "tcp":
        raise ValueError("store_node_rank requires a TCPStore")
    for name, limit in (("cpu_thread_budget", cpu_thread_budget),
                        ("cuda_host_thread_budget", cuda_host_thread_budget)):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{name} must be a positive integer or None")
    return kind, store_node_rank, cpu_thread_budget, cuda_host_thread_budget


def preview_devices(device_selection, *, host=None, cpu_workers=1, cpu_thread_budget=None,
                    cuda_host_thread_budget=None, store_kind="tcp", store_node_rank=None) -> dict:
    """Inspect a single-host AutoDevices decision without running any workers.

    Match launch's host and thread settings. Use store_kind="file" for a
    FileStore, or the default "tcp" for a managed or caller-owned TCPStore.
    The kind identifies compatible timings. The preview never opens a Store
    endpoint, calls the probe, or writes training history or cached profiles.

    A pending probe has selected_ranks=None. Other results use the original
    roster's rank indices. A preview may sample CPU load or read a bound
    TrainingJob's resume checkpoint. A later launch rechecks the decision.
    """
    if not isinstance(device_selection, AutoDevices):
        raise TypeError("device_selection must be AutoDevices")
    if type(store_kind) is not str or store_kind not in ("tcp", "file"):
        raise ValueError("store_kind must be 'tcp' or 'file'")
    if store_node_rank is not None and (type(store_node_rank) is not int or store_node_rank != 0):
        raise ValueError("store_node_rank must be 0 or None for a single host")
    settings = _selection_settings(store_kind, store_node_rank, cpu_thread_budget, cuda_host_thread_budget)
    torch = require_torch()
    if not torch.distributed.is_available():
        raise RuntimeError("This PyTorch build does not include distributed Store support")
    scope = _PreviewStore()
    pool = register_cluster(scope, prefix="participants", num_nodes=1, node_rank=0, host=host,
                            cpu_workers=cpu_workers, _selection=device_selection.contract())

    def no_workers(*args, **kwargs):
        raise RuntimeError("Cannot start a worker during device preview")

    report = _device_selection.select(pool, device_selection, scope, no_workers, scope.wait, settings, preview=True)
    if cpu_workers > 1:
        # A budget fallback can legitimately use just one of many CPU workers.
        selected = report["selected_ranks"]
        groups = report["groups"] if selected is None else [selected]
        for group in groups:
            count = sum(pool.ranks[i].device == "cpu" for i in group)
            if count > 1:
                _cpu_worker_teams(count, torch.get_num_threads(), cpu_thread_budget)
    return report


def launch(worker, *, node_rank=0, num_nodes=1, prefix, args=(), store=None,
           master_addr=None, master_port=None, host=None, timeout_seconds=300, cpu_thread_budget=None,
           store_node_rank=None, cpu_workers=1, cuda_host_thread_budget=None, device_selection=None):
    """Start local workers for a single global training pool, once per participating host.

    Use a shared, fresh prefix. Pass the same reachable rendezvous address and port to each
    host, or an existing raw TCPStore or shared FileStore. The local default is a private
    loopback TCPStore. The worker must be an importable top-level function accepting
    (context, *args). Guard the launch call with if __name__ == "__main__" in scripts.
    Workers normally run in separate spawned processes. A failing worker stops the job on
    the participating hosts. Return this host's view of the active membership after completion.

    By default all registered devices participate. Pass AutoDevices to compare
    disposable training groups before starting the real worker. Only selected
    devices receive the real callback, with new consecutive global/local ranks.
    Physical node indices stay unchanged. AutoDevices(inline_single=True) lets
    a sole local winner run in the calling process on a single host.
    Adding local_single_trials=True also runs TrainingJob probes locally
    and limits the search to single devices. With
    explain_selection=True, a single local job also reports the time before,
    inside and after its worker callback. membership.selection reports the
    original roster and the decision. Set root_node=0 if only node 0 has data.
    Use preview_devices before a single-host job to inspect the current plan.

    With a managed TCPStore, store_node_rank selects the node that listens at master_addr
    and master_port. All launchers use the same value, with node 0 as the default. This
    keeps the existing device rank order. With a caller-owned TCPStore, the same argument
    identifies the existing listener, which the caller keeps alive until all launches finish.
    If the agreed Store node is a remote group, its representative can retire grouped data.

    cpu_thread_budget limits PyTorch intra-op threads for the local CPU worker on
    Windows and Linux. Linux also checks CPU affinity during context.trainer steps.
    cuda_host_thread_budget independently limits host threads in each CUDA process.
    Each limit is capped by the launching and spawned processes' PyTorch teams.
    Leave either unset for application-managed threads. A configured threading
    environment or a changed worker team takes precedence.
    Use this option only for a dedicated training worker with no concurrent tensor work.

    Set cpu_workers to start multiple CPU workers on this host. Each worker has its own
    rank and all report the device as CPU. Every host must support multiple CPU workers
    when any host requests them. The workers divide this host's intra-op thread budget.
    Linux workers also receive disjoint subsets of the launcher's effective CPU affinity.
    """
    if device_selection is not None and not isinstance(device_selection, AutoDevices):
        raise TypeError("device_selection must be AutoDevices or None")
    if not callable(worker) or not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Expected a worker function and a fresh, nonempty job prefix")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    # c10d stores timeouts in milliseconds; zero disables the deadline.
    timeout_seconds = max(timeout_seconds, .001)
    torch = require_torch()
    dist = torch.distributed
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include distributed Store support")
    if store_node_rank is not None and (type(store_node_rank) is not int or type(num_nodes) is not int
                                       or not 0 <= store_node_rank < num_nodes):
        raise ValueError("store_node_rank must be an integer in [0, num_nodes)")
    listener = store_node_rank if store is None and store_node_rank is not None else 0
    conn, endpoint = _open_store(dist, store, num_nodes, node_rank, master_addr, master_port,
                                 timedelta(seconds=timeout_seconds), managed_node_rank=listener)
    scope = dist.PrefixStore(prefix, conn)
    # Only the managed listener connection is a server object. Reconnected
    # clients report their own configured backend even when the server differs.
    owner_libuv = None
    if store is None and num_nodes > 1 and endpoint.kind == "tcp":
        owner_libuv = (node_rank == listener and os.name == "posix" and type(conn) is dist.TCPStore
                       and conn.port == endpoint.port
                       and getattr(conn, "libuvBackend", None) is True)
    spawn = multiprocessing.get_context("spawn")
    processes = []
    await_failure_readers = False
    previous_sigterm = None
    terminating = False
    history_started = None
    explain_started = None

    def request_termination(_signum, _frame):
        nonlocal terminating
        terminating = True

    def check_termination():
        if terminating:
            raise InterruptedError("received SIGTERM")

    try:
        membership = register_cluster(scope, prefix="participants", node_rank=node_rank, num_nodes=num_nodes, host=host,
                                      _managed_libuv=owner_libuv, _managed_store_node=listener, cpu_workers=cpu_workers,
                                      _selection=device_selection.contract() if device_selection else None)
        args = tuple(args)
        settings = _selection_settings(endpoint.kind, store_node_rank, cpu_thread_budget, cuda_host_thread_budget)
        ceiling = None
        if (cpu_thread_budget is not None and (sys.platform.startswith("linux") or sys.platform == "win32")
                and any(m.device == "cpu" for m in membership.local_ranks)):
            ceiling = min(cpu_thread_budget, torch.get_num_threads())
        cuda_ceiling = (min(cuda_host_thread_budget, torch.get_num_threads())
                        if cuda_host_thread_budget is not None else None)
        if (os.name == "posix" and threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
            # Defer cancellation until each started process is tracked by the cleanup loop.
            previous_sigterm = signal.signal(signal.SIGTERM, request_termination)

        def run_group(membership, phase=""):
            nonlocal previous_sigterm
            stage = phase + "/" if phase else ""
            send_heartbeat = (not phase and device_selection is not None
                              and membership.ranks[0].node_rank == node_rank
                              and len({m.node_rank for m in membership.ranks}) < num_nodes)
            next_heartbeat = 0.
            entry = _device_selection.measure_worker if phase else worker
            entry_args = (device_selection, *args) if phase else args
            retire_body_owner = None
            if store_node_rank is not None and store_node_rank != membership.ranks[0].node_rank:
                retire_body_owner = next((m.rank for m in membership.ranks if m.node_rank == store_node_rank), None)
            count = sum(m.device == "cpu" for m in membership.local_ranks)
            teams = iter(_cpu_worker_teams(count, torch.get_num_threads(), cpu_thread_budget)) if count > 1 else None
            for member in membership.local_ranks:
                check_termination()
                params = (entry, entry_args, membership, member, endpoint, prefix, timeout_seconds)
                local_budget = ceiling if member.device == "cpu" else None
                if member.device.startswith("cuda:"):
                    local_budget = cuda_ceiling
                cpus = None
                if teams is not None and member.device == "cpu":
                    local_budget, cpus = next(teams)
                if local_budget is not None or retire_body_owner is not None or stage:
                    params += (local_budget, retire_body_owner, cpus, stage)
                if (device_selection is not None and device_selection.inline_single
                        and (not phase or device_selection.local_single_trials)
                        and num_nodes == membership.world_size == 1):
                    # No children to reap during a local callback. Don't defer
                    # cancellation while a potentially long user function runs.
                    if previous_sigterm is not None:
                        signal.signal(signal.SIGTERM, previous_sigterm)
                        previous_sigterm = None
                        check_termination()
                    # The spawned-worker entry sets the CUDA device before
                    # invoking the callback. Preserve the launcher's device
                    # even if the callback fails before constructing a job.
                    if member.device.startswith("cuda:"):
                        with torch.cuda.device(member.device):
                            _worker(*params)
                    else:
                        _worker(*params)
                    return "inline"
                process = spawn.Process(target=_worker, args=params)
                process.start()
                processes.append(process)
            pending = list(zip(membership.local_ranks, processes, strict=True))
            while pending:
                check_termination()
                _check_failure(scope)
                if send_heartbeat and time.monotonic() >= next_heartbeat:
                    scope.add("selection/heartbeat", 1)
                    next_heartbeat = time.monotonic() + min(5., timeout_seconds / 3)
                running, returned = [], []
                failed = False
                for member, process in pending:
                    exitcode = process.exitcode
                    if exitcode is None:
                        running.append((member, process))
                    elif exitcode == 0:
                        returned.append(f"{stage}returned/{member.rank}")
                    else:
                        failed = True
                        break
                # A successful exit code alone does not show that the callback and cleanup returned.
                if failed or (returned and not scope.check(returned)):
                    _check_failure(scope)  # Prefer a worker error published after the poll began.
                    raise RuntimeError(f"A device worker on node {node_rank} exited unexpectedly")
                # Older Windows runtimes limit a single wait to fewer than 64 handles.
                # Every running worker and the shared failure key are checked at each timeout.
                pending = running
                if pending:
                    wait_for = pending[:60] if os.name == "nt" else pending
                    wait([p.sentinel for _, p in wait_for], timeout=min(.25, timeout_seconds / 3) if send_heartbeat else .25)
            check_termination()
            _check_failure(scope)
            for process in processes:
                process.join()
                process.close()
            processes.clear()
            return "spawn"

        check_training_load = False
        if device_selection is not None:
            def wait_for_selection(keys):
                _wait_for_hosts(scope, keys, timeout_seconds, check_termination)

            membership = _device_selection.select(
                membership, device_selection, scope, run_group, wait_for_selection, settings)
            # All launchers see the same coordinator receipt, even when the
            # history directory is configured on the coordinator alone.
            check_training_load = device_selection.check_cpu_load and "history_key" in membership.selection
            if node_rank == 0 and ("history_key" in membership.selection or device_selection.explain_selection):
                started = time.perf_counter()
                if "history_key" in membership.selection:
                    history_started = started
                if device_selection.explain_selection:
                    explain_started = started
        run_group(membership)
        if not membership.local_ranks:
            _wait_for_training(scope, membership.ranks[0].node_rank, timeout_seconds, check_termination)
        scope.set(f"finished/{node_rank}", b"1")
        _wait_for_hosts(scope, [f"finished/{i}" for i in range(num_nodes)], timeout_seconds, check_termination)
        history_finished = time.perf_counter() if check_training_load or explain_started is not None else None
        if check_training_load:
            current = _device_selection.observe_load(membership, scope, wait_for_selection, "finished")
            membership.selection["cpu_load"]["after_training"] = current
            if current["status"] != "clear":
                history_started = None
        # Once a launcher announces departure a remote listener may close
        # its managed TCPStore. Finish all successful-path reads first.
        batch = None
        completed = None
        if history_started is not None and scope.check(["selection/first_batch"]):
            batch = json.loads(scope.get("selection/first_batch"))
        restored = bool(membership.selection and membership.selection.get("source") == "checkpoint")
        if (history_started is not None or restored or explain_started is not None) and scope.check(["selection/completed_steps"]):
            completed = int(scope.get("selection/completed_steps"))
            if restored:
                membership = replace(membership, selection=dict(membership.selection, completed_steps=completed))
        if explain_started is not None:
            from ._selection_explanation import completed as complete_explanation
            timing = json.loads(scope.get("selection/loop")) if scope.check(["selection/loop"]) else None
            detail = complete_explanation(membership.selection["explanation"], history_finished - explain_started,
                                          timing, completed)
            # perf_counter is shared by processes on one host. Do not align
            # worker clocks from different hosts or persist their origins.
            if num_nodes == membership.world_size == 1 and scope.check(["selection/callback"]):
                entered, left = json.loads(scope.get("selection/callback"))
                if explain_started <= entered <= left <= history_finished:
                    detail["execution"] = dict(mode="inline" if device_selection.inline_single else "spawn",
                                               dispatch_seconds=entered - explain_started,
                                               callback_seconds=left - entered,
                                               return_seconds=history_finished - left)
            membership = replace(membership, selection=dict(membership.selection, explanation=detail))
        if node_rank != listener:
            scope.set(f"leaving/{node_rank}", b"1")
        elif num_nodes > 1:
            _wait_for_hosts(scope, [f"leaving/{i}" for i in range(num_nodes) if i != listener], timeout_seconds,
                            check_termination)
        if node_rank == 0 and device_selection is not None and device_selection.history_dir is not None:
            if completed is not None and (restored or completed != device_selection.steps):
                receipt = dict(status="skipped", reason="partial_training", full_calibration=False,
                               completed_steps=completed)
            elif history_started is None:
                receipt = _device_selection.skipped_history(membership.selection)
            elif device_selection.expected_steps is not None and completed is None:
                # A custom callback can finish without using ctx.trainer().
                # Neither the estimate nor the cap proves how far it got.
                receipt = dict(status="skipped", reason="unknown_completed_steps", full_calibration=False)
            else:
                receipt = _device_selection.record_result(device_selection, membership.selection, history_started,
                                                          first_batch=batch, finished=history_finished)
            membership = replace(membership, selection=dict(membership.selection, history_write=receipt))
        return membership
    except BaseException as exc:
        multiple_nodes = type(num_nodes) is int and num_nodes > 1
        await_failure_readers = store is None and node_rank == listener and multiple_nodes
        _record_failure(scope, f"node {node_rank}: {type(exc).__name__}: {exc}",
                        observer=node_rank if multiple_nodes and not await_failure_readers else None)
        if history_started is not None:
            _device_selection.record_result(device_selection, membership.selection, history_started, exc)
        raise
    finally:
        try:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=3)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
            if await_failure_readers:
                _wait_for_failure_readers(scope, node_rank, num_nodes, timeout_seconds)
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
                if terminating:
                    os.kill(os.getpid(), signal.SIGTERM)
