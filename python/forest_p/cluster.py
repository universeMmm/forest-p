"""Launch the sample-parallel training workers on each participating host."""
from dataclasses import dataclass, field
from datetime import timedelta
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
                first_batch_calibration=False, cuda_bulk_gradients=False):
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
                set(nodes) != set(range(self.membership.num_nodes))):
            nodes = ()  # Without a consistent membership, keep the public flat framing.
        trainer = HybridTrainer(model, optimizer, self.store, rank=self.rank, world_size=self.world_size,
                                device=self.device, prefix=prefix, dynamic=dynamic, _cluster_nodes=nodes,
                                _retire_body_owner=self._retire_body_owner, _native_libuv=self.membership._native_libuv,
                                approximate_weights=approximate_weights, approximate_gradients=approximate_gradients,
                                first_batch_calibration=first_batch_calibration, cuda_bulk_gradients=cuda_bulk_gradients)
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
            retire_body_owner=None, cpu_affinity=None):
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
        ctx = ClusterContext(member, membership, device, dist.PrefixStore("workers", scope),
                             _cpu_thread_budget=budget if device.type == "cpu" else None,
                             _retire_body_owner=retire_body_owner, _retirement_flushes=flushes)
        try:
            if budget is not None and (cpu_affinity is not None or device.type == "cuda" or sys.platform == "win32"):
                budget.use_ceiling()
            entry(ctx, *args)
        except BaseException:
            try:
                _finish_worker(flushes, budget)
            except BaseException:
                pass  # Preserve the originating worker failure in the shared error.
            raise
        _finish_worker(flushes, budget)
        returned = f"returned/{member.rank}"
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


def launch(worker, *, node_rank=0, num_nodes=1, prefix, args=(), store=None,
           master_addr=None, master_port=None, host=None, timeout_seconds=300, cpu_thread_budget=None,
           store_node_rank=None, cpu_workers=1, cuda_host_thread_budget=None):
    """Start local workers for a single global training pool, once per participating host.

    Use a shared, fresh prefix. Pass the same reachable rendezvous address and port to each
    host, or an existing raw TCPStore or shared FileStore. The local default is a private
    loopback TCPStore. The worker must be an importable top-level function accepting
    (context, *args). Guard the launch call with if __name__ == "__main__" in scripts.
    Each local worker is spawned in a separate process. A failing worker stops the job on
    the participating hosts. Return this host's view of the full membership after completion.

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

    def request_termination(_signum, _frame):
        nonlocal terminating
        terminating = True

    def check_termination():
        if terminating:
            raise InterruptedError("received SIGTERM")

    try:
        membership = register_cluster(scope, prefix="participants", node_rank=node_rank, num_nodes=num_nodes, host=host,
                                      _managed_libuv=owner_libuv, _managed_store_node=listener, cpu_workers=cpu_workers)
        args = tuple(args)
        retire_body_owner = None
        if store_node_rank is not None:
            if endpoint.kind != "tcp":
                raise ValueError("store_node_rank requires a TCPStore")
            if store_node_rank:
                retire_body_owner = next(lane.rank for lane in membership.ranks if lane.node_rank == store_node_rank)
        for name, limit in (("cpu_thread_budget", cpu_thread_budget),
                            ("cuda_host_thread_budget", cuda_host_thread_budget)):
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        ceiling = None
        if (cpu_thread_budget is not None and (sys.platform.startswith("linux") or sys.platform == "win32")
                and any(m.device == "cpu" for m in membership.local_ranks)):
            ceiling = min(cpu_thread_budget, torch.get_num_threads())
        cuda_ceiling = (min(cuda_host_thread_budget, torch.get_num_threads())
                        if cuda_host_thread_budget is not None else None)
        teams = iter(_cpu_worker_teams(cpu_workers, torch.get_num_threads(), cpu_thread_budget)) if cpu_workers > 1 else None
        if (os.name == "posix" and threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
            # Defer cancellation until each started process is tracked by the cleanup loop.
            previous_sigterm = signal.signal(signal.SIGTERM, request_termination)
        for member in membership.local_ranks:
            check_termination()
            params = (worker, args, membership, member, endpoint, prefix, timeout_seconds)
            local_budget = ceiling if member.device == "cpu" else None
            if member.device.startswith("cuda:"):
                local_budget = cuda_ceiling
            if teams is not None and member.device == "cpu":
                local_budget, cpus = next(teams)
                params += (local_budget, retire_body_owner, cpus)
            elif local_budget is not None or retire_body_owner is not None:
                params += (local_budget, retire_body_owner)
            process = spawn.Process(target=_worker, args=params)
            process.start()
            processes.append(process)
        pending = list(zip(membership.local_ranks, processes, strict=True))
        while pending:
            check_termination()
            _check_failure(scope)
            running, returned = [], []
            failed = False
            for member, process in pending:
                exitcode = process.exitcode
                if exitcode is None:
                    running.append((member, process))
                elif exitcode == 0:
                    returned.append(f"returned/{member.rank}")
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
                wait([p.sentinel for _, p in wait_for], timeout=.25)
        check_termination()
        _check_failure(scope)
        scope.set(f"finished/{node_rank}", b"1")
        _wait_for_hosts(scope, [f"finished/{i}" for i in range(num_nodes)], timeout_seconds, check_termination)
        if node_rank != listener:
            scope.set(f"leaving/{node_rank}", b"1")
        elif num_nodes > 1:
            _wait_for_hosts(scope, [f"leaving/{i}" for i in range(num_nodes) if i != listener], timeout_seconds,
                            check_termination)
        return membership
    except BaseException as exc:
        multiple_nodes = type(num_nodes) is int and num_nodes > 1
        await_failure_readers = store is None and node_rank == listener and multiple_nodes
        _record_failure(scope, f"node {node_rank}: {type(exc).__name__}: {exc}",
                        observer=node_rank if multiple_nodes and not await_failure_readers else None)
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
