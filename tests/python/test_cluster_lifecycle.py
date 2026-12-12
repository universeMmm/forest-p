"""Regression checks for shared Store ownership and cluster launch failure handling."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import errno
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from threading import Event, local
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from benchmarks._test_support import setUpModule, torch
from forest_p import cluster


def _write_rank(context, folder):
    Path(folder, str(context.rank)).touch()


def _write_thread_budget(context, folder):
    budget = context._cpu_thread_budget
    Path(folder, "budget").write_text(str(budget.ceiling if budget is not None else None))


def _write_cpu_team(context, folder):
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    Path(folder, f"team-{context.rank}").write_text(json.dumps({
        "local_rank": context.local_rank, "device": str(context.device),
        "ceiling": context._cpu_thread_budget.ceiling, "threads": torch.get_num_threads(),
        "affinity": affinity,
    }))


def _maybe_fail(context, fail):
    if fail and context.rank == 0:
        raise ValueError("planned worker failure")


def _exit_without_returning(context, folder):
    if context.rank == 0:
        context.store.get("sibling-ready")
        Path(folder, "exiting-early").touch()
        os._exit(0)
    context.store.set("sibling-ready", b"1")
    time.sleep(5)
    Path(folder, "sibling-finished").touch()


class CpuWorkerTeamsTests(unittest.TestCase):
    def test_uneven_linux_masks_remain_disjoint_with_a_thread_ceiling(self):
        affinity = Mock(return_value={11, 2, 17, 3, 8})
        with (patch.object(cluster, "os", SimpleNamespace(sched_getaffinity=affinity)),
              patch.object(cluster, "sys", SimpleNamespace(platform="linux"))):
            self.assertEqual(cluster._cpu_worker_teams(2, 12, None), [(3, (2, 3, 8)), (2, (11, 17))])
            self.assertEqual(cluster._cpu_worker_teams(2, 12, 4), [(2, (2, 3, 8)), (2, (11, 17))])
        self.assertEqual(affinity.call_args_list, [call(0), call(0)])

    def test_cpu_workers_reject_insufficient_affinity_or_thread_budget(self):
        for cpus, ceiling in (({6}, None), ({6, 9}, 1)):
            with self.subTest(cpus=cpus, ceiling=ceiling):
                fake_os = SimpleNamespace(sched_getaffinity=lambda _: cpus)
                with (patch.object(cluster, "os", fake_os),
                      patch.object(cluster, "sys", SimpleNamespace(platform="linux")),
                      self.assertRaisesRegex(ValueError, "one available CPU and one budgeted thread each")):
                    cluster._cpu_worker_teams(2, 8, ceiling)

    def test_pinning_continues_after_a_helper_exits(self):
        pin = Mock(side_effect=[None, ProcessLookupError(), None])
        fake_os = SimpleNamespace(sched_setaffinity=pin, getpid=lambda: 17,
                                  listdir=Mock(return_value=["17", "21", "25"]))
        with patch.object(cluster, "os", fake_os):
            cluster._pin_cpu_worker((3, 7))
        fake_os.listdir.assert_called_once_with("/proc/self/task")
        self.assertEqual(pin.call_args_list, [call(0, (3, 7)), call(21, (3, 7)), call(25, (3, 7))])


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed")
class ClusterLifecycleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.dist = torch.distributed

    def test_concurrent_launches_keep_independent_control_timeouts(self):
        owner = self.dist.FileStore(str(Path(self.folder, "shared")), -1)
        owner.set_timeout(timedelta(seconds=7))
        first, _ = cluster._open_store(self.dist, owner, 1, 0, None, None, timedelta(milliseconds=150))
        second, _ = cluster._open_store(self.dist, owner, 1, 0, None, None, timedelta(seconds=3))
        first.set("value", b"v")
        self.assertEqual(owner.get("value"), second.get("value"))
        self.assertEqual([s.timeout.total_seconds() for s in (owner, first, second)], [7, .15, 3])

    def test_first_failure_survives_other_exceptions(self):
        store = self.dist.FileStore(str(Path(self.folder, "errors")), -1)
        scope = self.dist.PrefixStore("first", store)
        cluster._record_failure(scope, "root cause")
        cluster._record_failure(scope, "secondary")
        with self.assertRaisesRegex(RuntimeError, "root cause"):
            cluster._check_failure(scope)

    @unittest.skipUnless(os.name == "posix", "POSIX signal delivery and exit status")
    def test_parent_sigterm_reaps_the_worker_and_preserves_custom_handlers(self):
        script = Path(self.folder, "launcher.py")
        script.write_text("""\
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import torch
from forest_p import cluster


def worker(context, root):
    (root / 'ready').write_text(str(os.getpid()))
    deadline = time.monotonic() + 15
    while not (root / 'release').exists() and time.monotonic() < deadline:
        time.sleep(.02)


if __name__ == '__main__':
    root = Path(sys.argv[1])

    def custom_handler(_signal, _frame):
        (root / 'handled').touch()
        (root / 'release').touch()

    if sys.argv[2] == 'custom':
        signal.signal(signal.SIGTERM, custom_handler)
    previous = signal.getsignal(signal.SIGTERM)
    store = torch.distributed.FileStore(str(root / 'store'), -1)
    with patch('forest_p._cluster_membership.discover_local_devices', return_value=('cpu',)):
        cluster.launch(worker, args=(root,), prefix='signal-test', store=store, timeout_seconds=10)
    assert signal.getsignal(signal.SIGTERM) is previous
""", encoding="utf-8")

        for handler, status in (("default", -signal.SIGTERM), ("custom", 0)):
            with self.subTest(handler=handler):
                root = Path(self.folder, handler)
                root.mkdir()
                store = self.dist.FileStore(str(root / "store"), -1)
                scope = self.dist.PrefixStore("signal-test", store)
                ready = root / "ready"
                command = [sys.executable, str(script), str(root), handler]
                log_path = root / "log"
                with log_path.open("w") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as parent:
                    try:
                        deadline = time.monotonic() + 12
                        while not ready.exists() or not ready.stat().st_size:
                            if parent.poll() is not None or time.monotonic() >= deadline:
                                self.fail(f"Cluster worker did not start\n{log_path.read_text()}")
                            time.sleep(.02)
                        worker_pid = int(ready.read_text())
                        os.kill(worker_pid, 0)
                        parent.send_signal(signal.SIGTERM)
                        self.assertEqual(parent.wait(timeout=6), status, log_path.read_text())
                        with self.assertRaises(ProcessLookupError):
                            os.kill(worker_pid, 0)
                        self.assertEqual((root / "handled").exists(), handler == "custom")
                        self.assertEqual(scope.check(["failed"]), handler == "default")
                        if handler == "default":
                            self.assertIn(b"node 0: InterruptedError: received SIGTERM", scope.get("failed"))
                    finally:
                        (root / "release").touch()
                        if parent.poll() is None:
                            try:
                                parent.wait(timeout=4)
                            except subprocess.TimeoutExpired:
                                parent.kill()
                                parent.wait()

    def test_worker_flushes_retirements_before_returning(self):
        for outcome in ("success", "tail failure", "callback failure"):
            with self.subTest(outcome=outcome):
                store = self.dist.FileStore(str(Path(self.folder, outcome)), -1)
                scope = self.dist.PrefixStore("cleanup", store)
                endpoint = cluster._Endpoint("file", store.path)
                lanes = (
                    cluster.ClusterRank(0, 0, 0, "root", "cpu"),
                    cluster.ClusterRank(1, 0, 1, "store", "cpu"),
                    cluster.ClusterRank(2, 0, 2, "peer", "cpu"),
                )
                membership = cluster.ClusterMembership(3, 0, lanes)
                flushed = []
                close_error = OSError("retirement failed")
                callback_error = ValueError("callback failed")

                def retire(session):
                    self.assertFalse(scope.check(["returned/0"]))
                    flushed.append(session)
                    if session == 0 and outcome != "success":
                        raise close_error

                sessions = [SimpleNamespace(_retire_bodies=SimpleNamespace(retire=lambda: retire(0))),
                            SimpleNamespace(_retire_bodies=SimpleNamespace(retire=lambda: retire(1)))]

                def worker(context):
                    for _ in sessions:
                        context.trainer(object())
                    if outcome == "callback failure":
                        raise callback_error

                wanted = {"success": None, "tail failure": close_error, "callback failure": callback_error}[outcome]
                worker_args = (worker, (), membership, lanes[0], endpoint, "cleanup", 5)
                with patch.object(cluster, "HybridTrainer", side_effect=sessions) as ctor:
                    if wanted is None:
                        cluster._worker(*worker_args, retire_body_owner=1)
                    else:
                        with self.assertRaises(type(wanted)) as caught:
                            cluster._worker(*worker_args, retire_body_owner=1)
                        self.assertIs(caught.exception, wanted)
                self.assertCountEqual(flushed, [0, 1])
                self.assertEqual([call.kwargs["_retire_body_owner"] for call in ctor.call_args_list], [1, 1])
                self.assertEqual(scope.check(["returned/0"]), wanted is None)
                if wanted is not None:
                    self.assertIn(str(wanted).encode(), scope.get("failed"))

    def test_managed_listener_waits_for_readers_only_on_worker_failure(self):
        store = self.dist.FileStore(str(Path(self.folder, "listener")), -1)
        endpoint = cluster._Endpoint("file", store.path)
        prefix_store = self.dist.PrefixStore
        lane = local()
        waiting = Event()
        reads = []
        waits = []

        def observe(prefix, connection):
            scope = prefix_store(prefix, connection)
            observed = Mock(wraps=scope)

            def get(key):
                if lane.rank == 1 and key == "failed":
                    self.assertTrue(waiting.wait(10), "listener did not wait for the peer")
                value = scope.get(key)
                if lane.rank == 1 and key == "failed":
                    reads.append(value.decode())
                return value

            def wait(keys, *args):
                if list(keys) != ["failure-read/1"]:
                    return scope.wait(keys, *args)
                waiting.set()
                scope.wait(keys, *args)
                waits.append((lane.rank, scope.check(keys)))

            observed.get.side_effect = get
            observed.wait.side_effect = wait
            return observed

        for fail in (False, True):
            prefix = f"job-{fail}"

            def launch(rank):
                lane.rank = rank
                try:
                    cluster.launch(_maybe_fail, args=(fail,), node_rank=rank, num_nodes=2, prefix=prefix,
                                   host=f"node-{rank}", master_addr="local", master_port=1, timeout_seconds=20)
                except RuntimeError as exc:
                    return str(exc)

            # Keep real CPU worker processes and the managed-listener branch. Substitute a file rendezvous.
            with (patch.object(cluster, "_open_store", return_value=(store, endpoint)),
                  patch.object(self.dist, "PrefixStore", side_effect=observe),
                  patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)),
                  ThreadPoolExecutor(2) as pool):
                errors = list(pool.map(launch, (0, 1)))
            scope = prefix_store(prefix, store)
            self.assertFalse(scope.check(["failure-read/0"]))
            self.assertEqual(scope.check(["failure-read/1"]), fail)
            self.assertEqual(scope.check(["failed"]), fail)
            if fail:
                self.assertIn("rank 0 (cpu): ValueError: planned worker failure", errors[0])
                self.assertEqual(errors[1], errors[0])
                self.assertEqual(reads, [errors[0]])
                self.assertEqual(waits, [(0, True)])
            else:
                self.assertEqual(errors, [None, None])
                self.assertFalse(waiting.is_set())

    def test_spawn_forwards_the_cpu_budget_on_linux_and_windows_and_preserves_the_parent(self):
        owner = self.dist.FileStore(str(Path(self.folder, "scope")), -1)
        previous = torch.get_num_threads()
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)):
            cluster.launch(_write_thread_budget, prefix="budget", store=owner,
                           args=(self.folder,), cpu_thread_budget=1, timeout_seconds=15)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                cluster.launch(_write_thread_budget, prefix="invalid", store=owner,
                               args=(self.folder,), cpu_thread_budget=0, timeout_seconds=15)
        expected = "1" if sys.platform.startswith("linux") or sys.platform == "win32" else "None"
        self.assertEqual(Path(self.folder, "budget").read_text(), expected)
        self.assertEqual(torch.get_num_threads(), previous)

    def test_windows_launch_limits_cuda_and_cpu_teams_independently(self):
        owner = self.dist.FileStore(str(Path(self.folder, "windows-teams")), -1)
        for label, options, env, expected in (
                ("split", dict(cpu_thread_budget=12, cuda_host_thread_budget=4), {}, [4, 12]),
                ("capped", dict(cpu_thread_budget=24, cuda_host_thread_budget=24), {}, [16, 16]),
                ("cpu-only", dict(cpu_thread_budget=8), {}, [16, 8]),
                ("cuda-only", dict(cuda_host_thread_budget=2), {}, [2, 16]),
                ("configured", dict(cpu_thread_budget=12, cuda_host_thread_budget=4), {"OMP_NUM_THREADS": "16"}, [16, 16]),
                ("default", {}, {}, [16, 16])):
            team = [16]
            observed = []

            def entry(context):
                if context.device.type == "cuda":
                    self.assertIsNone(context._cpu_thread_budget)
                elif context._cpu_thread_budget is not None:
                    context._cpu_thread_budget.before_compute()
                observed.append((str(context.device), team[0]))

            def inline_process(*, target, args):
                process = Mock(exitcode=0)
                process.is_alive.return_value = False
                process.start.side_effect = lambda: target(*args)
                return process

            with (self.subTest(label=label), patch.dict(os.environ, env, clear=True),
                  patch.object(cluster, "sys", SimpleNamespace(platform="win32")),
                  patch("forest_p._cluster_membership.discover_local_devices", return_value=("cuda:0", "cpu")),
                  patch.object(cluster.multiprocessing, "get_context", return_value=SimpleNamespace(Process=inline_process)),
                  patch.object(cluster, "_cpu_capacity", side_effect=AssertionError("Linux affinity probe")),
                  patch.object(torch.cuda, "set_device") as select,
                  patch.object(torch, "get_num_threads", lambda: team[0]),
                  patch.object(torch, "set_num_threads", lambda n: team.__setitem__(0, n))):
                cluster.launch(entry, prefix=label, store=owner, timeout_seconds=5, **options)
                select.assert_called_once_with(torch.device("cuda:0"))
                self.assertEqual(observed, [("cuda:0", expected[0]), ("cpu", expected[1])])
                self.assertEqual(team, [16])

    def test_invalid_cuda_team_rejected_before_spawn(self):
        owner = self.dist.FileStore(str(Path(self.folder, "invalid-cuda")), -1)
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cuda:0", "cpu")):
            for index, invalid in enumerate((0, -1, True, 2.5)):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "cuda_host_thread_budget"):
                    cluster.launch(_write_rank, prefix=f"invalid-{index}", store=owner,
                                   cuda_host_thread_budget=invalid, timeout_seconds=5)

    def test_public_launch_spawns_distinct_cpu_workers_with_a_shared_budget(self):
        parent_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        available = (len(parent_affinity) if parent_affinity is not None
                     else getattr(os, "process_cpu_count", os.cpu_count)())
        if not available or available < 2:
            self.skipTest("requires at least two available CPUs")
        owner = self.dist.FileStore(str(Path(self.folder, "cpu-teams")), -1)
        parent_threads = torch.get_num_threads()
        environment = {key: value for key, value in os.environ.items()
                       if key not in cluster._WorkerCPUBudget._thread_environment}
        with (patch.dict(os.environ, environment, clear=True),
              patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",))):
            membership = cluster.launch(_write_cpu_team, prefix="teams", store=owner, cpu_workers=2,
                                        cpu_thread_budget=2, args=(self.folder,), timeout_seconds=15)
        self.assertEqual([(lane.rank, lane.local_rank, lane.device) for lane in membership.local_ranks],
                         [(0, 0, "cpu"), (1, 1, "cpu")])
        teams = [json.loads(Path(self.folder, f"team-{rank}").read_text()) for rank in range(2)]
        self.assertEqual([(team["local_rank"], team["device"], team["ceiling"], team["threads"]) for team in teams],
                         [(0, "cpu", 1, 1), (1, "cpu", 1, 1)])
        self.assertEqual(torch.get_num_threads(), parent_threads)
        if parent_affinity is not None and sys.platform.startswith("linux"):
            left, right = (set(team["affinity"]) for team in teams)
            self.assertTrue(left and right and left.isdisjoint(right))
            self.assertEqual(left | right, parent_affinity)
            self.assertEqual(os.sched_getaffinity(0), parent_affinity)

    def test_worker_exit_without_return_marker_stops_a_live_sibling(self):
        available = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                     else getattr(os, "process_cpu_count", os.cpu_count)())
        if not available or available < 2:
            self.skipTest("requires at least two available CPUs")
        owner = self.dist.FileStore(str(Path(self.folder, "worker-exit")), -1)
        with (patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)),
              self.assertRaisesRegex(RuntimeError, "exited unexpectedly")):
            cluster.launch(_exit_without_returning, prefix="exit", store=owner, cpu_workers=2,
                           args=(self.folder,), timeout_seconds=15)
        self.assertTrue(Path(self.folder, "exiting-early").is_file())
        self.assertFalse(Path(self.folder, "sibling-finished").exists())

    def test_cpu_budget_preserves_the_application_team_and_restores_on_worker_exit(self):
        store = self.dist.FileStore(str(Path(self.folder, "training")), -1)
        endpoint = cluster._Endpoint("file", store.path)
        lane = cluster.ClusterRank(0, 0, 0, "local", "cpu")
        membership = cluster.ClusterMembership(1, 0, (lane,))
        for case in ("return", "error", "override", "environment"):
            with self.subTest(case=case):
                team = [8]
                calls = []
                def change(count):
                    calls.append(count)
                    team[0] = count
                def entry(context):
                    policy = context._cpu_thread_budget
                    policy.before_compute()
                    if case == "environment":
                        self.assertEqual(team[0], 8)
                        return
                    self.assertEqual(team[0], 2)
                    policy.before_compute()  # Unknown affinity retains the last valid team.
                    if case == "override":
                        torch.set_num_threads(3)
                        policy.before_compute()
                        self.assertEqual(team[0], 3)
                    if case == "error":
                        raise RuntimeError("training failed")
                settings = {"OMP_NUM_THREADS": "8"} if case == "environment" else {}
                with (patch.dict(os.environ, settings, clear=True),
                      patch.object(cluster, "sys", SimpleNamespace(platform="linux")),
                      patch.object(cluster, "_cpu_capacity", side_effect=[2, None]),
                      patch.object(torch, "get_num_threads", lambda: team[0]),
                      patch.object(torch, "set_num_threads", change)):
                    args = (entry, (), membership, lane, endpoint, case, 5, 4)
                    if case == "error":
                        with self.assertRaisesRegex(RuntimeError, "training failed"):
                            cluster._worker(*args)
                        self.assertIn(b"training failed", self.dist.PrefixStore(case, store).get("failed"))
                    else:
                        cluster._worker(*args)
                self.assertEqual(calls, [] if case == "environment" else [2, 3] if case == "override" else [2, 8])

    def test_missing_failure_reader_has_a_bounded_grace_period(self):
        for seconds, grace in ((.125, .125), (30, 5)):
            with self.subTest(seconds=seconds):
                scope = Mock()
                scope.wait.side_effect = RuntimeError("peer did not acknowledge")
                cluster._wait_for_failure_readers(scope, 0, 3, seconds)
                scope.wait.assert_called_once_with(["failure-read/1", "failure-read/2"], timedelta(seconds=grace))

    def test_each_lane_receives_all_generator_arguments(self):
        owner = self.dist.FileStore(str(Path(self.folder, "args")), -1)
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("mps", "cpu")):
            cluster.launch(_write_rank, prefix="args", store=owner, args=iter((self.folder,)), timeout_seconds=15)
        self.assertTrue(all(Path(self.folder, str(i)).is_file() for i in (0, 1)))

    def test_invalid_addressed_node_rank_does_not_dial(self):
        with patch.object(self.dist, "TCPStore", side_effect=AssertionError("unexpected dial")):
            with self.assertRaisesRegex(ValueError, "node_rank"):
                cluster.launch(_write_rank, node_rank=2, num_nodes=2, prefix="invalid",
                               master_addr="127.0.0.1", master_port=1)

    def test_invalid_member_reports_error_to_other_shared_store_participants(self):
        owner = self.dist.FileStore(str(Path(self.folder, "registration")), -1)
        def register(rank):
            with self.assertRaisesRegex(ValueError, "node_rank") as error:
                cluster.launch(_write_rank, num_nodes=2, node_rank=rank, store=owner, prefix="r",
                               host=f"node-{rank}", timeout_seconds=3)
            return str(error.exception)
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)):
            with ThreadPoolExecutor(2) as pool:
                first, invalid = pool.map(register, (0, 2))
        self.assertEqual(first, invalid)

    @unittest.skipUnless(os.name == "posix", "POSIX active-close restart semantics")
    def test_rebind_after_root_closes_tcpstore_with_live_peer(self):
        timeout = timedelta(seconds=3)
        try:
            server, endpoint = cluster._open_store(self.dist, None, 1, 0, "127.0.0.1", None, timeout)
        except OSError as error:
            if error.errno in (errno.EPERM, errno.EACCES):
                self.skipTest("Loopback binding is unavailable")
            raise
        client = endpoint.connect(self.dist, timeout)
        server.set("alive", b"first")
        self.assertEqual(client.get("alive"), b"first")
        del server
        gc.collect()
        del client
        gc.collect()
        next_server, _ = cluster._open_store(self.dist, None, 1, 0, endpoint.address, endpoint.port, timeout)
        self.assertFalse(next_server.check(["alive"]))
