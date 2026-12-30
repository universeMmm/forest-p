"""One-shot host admission, optional timeout, and compact rank mappings."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import elastic


class MemoryStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {}

    def get(self, key):
        with self.lock:
            return self.values[key]

    def check(self, keys):
        with self.lock:
            return all(key in self.values for key in keys)

    def compare_set(self, key, previous, updated):
        with self.lock:
            if self.values.get(key, b"") == previous:
                self.values[key] = updated
            return self.values[key]


class FakeTCPStore(MemoryStore):
    pass


FAKE_TORCH = SimpleNamespace(distributed=SimpleNamespace(TCPStore=FakeTCPStore, FileStore=MemoryStore))


def together(call, nodes):
    with ThreadPoolExecutor(len(nodes)) as pool:
        return [pool.submit(call, n) for n in nodes]


class HostAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()

    def admit(self, node, **kwargs):
        options = dict(prefix="test", node_rank=node, required=(1, 4), optional=(2, 7),
                       host=f"worker-{node}", root_node=4, store_node_rank=1,
                       optional_wait_seconds=.06, timeout_seconds=1.)
        return elastic.register_hosts(self.store, **(options | kwargs))

    def test_missing_optional_host_cannot_join_after_commit(self):
        views = [f.result() for f in together(self.admit, [2, 1, 4])]
        self.assertEqual([v.node_rank for v in views], [2, 1, 0])
        for view in views:
            self.assertEqual(view.nodes, (4, 1, 2))
            self.assertEqual(view.rank_map, {4: 0, 1: 1, 2: 2})
            self.assertEqual(view.store_node_rank, 1)
        before = self.store.values.copy()
        self.assertIsNone(self.admit(7).node_rank)
        with self.assertRaisesRegex(ValueError, "fresh prefix"):
            self.admit(4)
        self.assertEqual(self.store.values, before)

    def test_required_first_preserves_required_prefix_and_original_default(self):
        for enabled in (False, True):
            self.store = MemoryStore()

            def run(node):
                return self.admit(node, required=(4, 7), optional=(1, 2), store_node_rank=7,
                                  required_first=enabled, optional_wait_seconds=.4)

            for future in together(run, [1, 2, 4, 7]):
                view = future.result()
                self.assertEqual(view.nodes, (4, 7, 1, 2) if enabled else (4, 1, 2, 7))
                self.assertEqual(view.store_node_rank, 1 if enabled else 3)
                self.assertEqual(view.nodes[view.node_rank], view.physical_rank)

    def test_required_first_reorders_device_names_and_root_costs(self):
        policy = elastic.cluster.AutoDevices(None, steps=1, workload="trial", root_node=4,
                                             fixed_devices=("cpu", "cuda:2", "cpu", "cpu", "mps", "cpu"),
                                             root_costs_seconds=(1., 2., 3., 4., 5., 6.))
        store = FakeTCPStore()

        def run(node):
            return elastic.launch(int, store=store, prefix="reorder", node_rank=node, required=(4, 5),
                                  optional=(1,), required_first=True, store_node_rank=5, optional_wait_seconds=.5,
                                  device_selection=policy, host=f"node-{node}", timeout_seconds=2.)

        with (patch.object(elastic, "require_torch", return_value=FAKE_TORCH),
              patch.object(elastic.cluster, "launch", return_value="trained") as invoke):
            for future in together(run, [1, 4, 5]):
                self.assertEqual(future.result()[0].nodes, (4, 5, 1))
        self.assertEqual(invoke.call_count, 3)
        for call in invoke.call_args_list:
            self.assertEqual(call.kwargs["store_node_rank"], 1)
            selection = call.kwargs["device_selection"]
            self.assertEqual(selection.fixed_devices, ("mps", "cpu", "cuda:2"))
            self.assertEqual(selection.root_costs_seconds, (5., 6., 2.))

    def test_losing_commit_race_does_not_replace_a_closed_roster(self):
        pending, resume = threading.Event(), threading.Event()
        original = self.store.compare_set

        def delayed(key, previous, updated):
            request = json.loads(updated)
            if "2" in request.get("members", {}):
                pending.set()
                self.assertTrue(resume.wait(2))
            return original(key, previous, updated)

        self.store.compare_set = delayed
        with ThreadPoolExecutor(3) as pool:
            helper = pool.submit(self.admit, 2)
            one, four = [pool.submit(self.admit, n) for n in (1, 4)]
            try:
                self.assertTrue(pending.wait(1))
                self.assertEqual(one.result().nodes, (4, 1))
                self.assertEqual(four.result().nodes, (4, 1))
            finally:
                resume.set()
            self.assertIsNone(helper.result().node_rank)

    def test_required_timeout_is_shared_but_fresh_prefix_can_retry(self):
        pending = together(lambda n: self.admit(n, timeout_seconds=.04), [4, 7])
        with self.assertRaisesRegex(TimeoutError, "required hosts"):
            pending[0].result()
        with self.assertRaises(TimeoutError):
            pending[1].result()
        with self.assertRaisesRegex(TimeoutError, "required hosts"):
            self.admit(1)
        views = together(lambda n: self.admit(n, prefix="retry", optional_wait_seconds=0), [4, 1])
        self.assertTrue(all(f.result().nodes == (4, 1) for f in views))

    def test_early_helper_timeout_does_not_poison_primary_job(self):
        with self.assertRaisesRegex(TimeoutError, "Optional host"):
            self.admit(2, timeout_seconds=.02)
        self.assertFalse(self.store.values)
        for result in together(self.admit, (1, 4)):
            self.assertEqual(result.result().nodes, (4, 1))

    def test_optional_offer_withdraws_before_grace_closes(self):
        with ThreadPoolExecutor(2) as pool:
            main = pool.submit(self.admit, 4, required=(4,), store_node_rank=4, optional_wait_seconds=.15)
            with self.assertRaisesRegex(TimeoutError, "Optional host"):
                self.admit(2, required=(4,), store_node_rank=4, optional_wait_seconds=.15, timeout_seconds=.05)
            self.assertEqual(main.result().nodes, (4,))

    def test_duplicate_ranks_hosts_and_policy_conflicts_fail_together(self):
        for calls, message in (
            ([(1, {}), (1, {})], "Duplicate physical"),
            ([(4, {"host": "same"}), (1, {"host": "same"})], "Duplicate host"),
            ([(4, {}), (1, {"root_node": 1})], "disagree"),
            ([(4, {}), (1, {"optional": (3,)})], "disagree"),
            ([(4, {}), (1, {"required_first": True})], "disagree"),
        ):
            with self.subTest(message=message):
                self.store = MemoryStore()
                futures = together(lambda pair: self.admit(pair[0], **pair[1]), calls)
                for future in futures:
                    with self.assertRaisesRegex(ValueError, message):
                        future.result()

    def test_roles_must_be_required_and_ids_distinct(self):
        for kwargs in (dict(required=()), dict(required=(1, 4, 4)), dict(optional=(4, 7)),
                       dict(store_node_rank=2), dict(root_node=7), dict(optional_wait_seconds=-1),
                       dict(timeout_seconds=float("nan")), dict(prefix=""), dict(host=" "), dict(required_first=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.admit(4, **kwargs)
        self.assertFalse(self.store.values)

    def test_launch_maps_tcp_store_and_policy_then_excludes_late_helper(self):
        policy = elastic.cluster.AutoDevices(int, steps=1, workload="demo", root_node=4,
                                             fixed_devices=("cpu", "cuda:2", "cpu", "cpu", "mps"),
                                             root_costs_seconds=(7., 6., 5., 4., 3.))
        store = FakeTCPStore()

        def run(node):
            return elastic.launch(int, store=store, prefix="job", node_rank=node, required=(1, 4),
                                  optional=(2,), store_node_rank=1, optional_wait_seconds=0,
                                  device_selection=policy, host=f"node-{node}", timeout_seconds=1.)

        with (patch.object(elastic, "require_torch", return_value=FAKE_TORCH),
              patch.object(elastic.cluster, "launch", return_value="trained") as invoke):
            outcomes = [f.result() for f in together(run, [1, 4])]
            self.assertIsNone(run(2)[1])
        self.assertEqual([outcome[1] for outcome in outcomes], ["trained", "trained"])
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual({c.kwargs["node_rank"] for c in invoke.call_args_list}, {0, 1})
        for call in invoke.call_args_list:
            self.assertEqual(call.kwargs["prefix"], "job/training-v1")
            self.assertEqual(call.kwargs["num_nodes"], 2)
            self.assertEqual(call.kwargs["store_node_rank"], 1)
            self.assertEqual(call.kwargs["device_selection"].root_node, 0)
            self.assertEqual(call.kwargs["device_selection"].root_costs_seconds, (3., 6.))
            self.assertEqual(call.kwargs["device_selection"].fixed_devices, ("mps", "cuda:2"))

    def test_worker_failure_keeps_committed_prefix_closed(self):
        def run():
            return elastic.launch(int, store=self.store, prefix="job", node_rank=4, required=(4,))

        with (patch.object(elastic, "require_torch", return_value=FAKE_TORCH),
              patch.object(elastic.cluster, "launch", side_effect=RuntimeError("worker stopped")) as invoke):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                run()
            self.assertIsNone(invoke.call_args.kwargs["store_node_rank"])
            with self.assertRaisesRegex(ValueError, "fresh prefix"):
                run()
            invoke.assert_called_once()


class FileStoreAdmissionTests(unittest.TestCase):
    def test_spawned_cpu_training_with_a_missing_helper(self):
        from forest_p._optional import optional_torch
        torch, _ = optional_torch()
        if torch is None or not torch.distributed.is_available():
            self.skipTest("requires torch.distributed FileStore")
        from examples.optional_hosts import train
        with (tempfile.TemporaryDirectory() as tmp,
              patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",))):
            store = torch.distributed.FileStore(str(Path(tmp) / "join"), -1)

            def run(node):
                return elastic.launch(train, store=store, prefix="real", node_rank=node, required=(4,),
                                      optional=(2, 7), host=f"host-{node}", optional_wait_seconds=.3,
                                      timeout_seconds=30)

            for future in together(run, (2, 4)):
                hosts, membership = future.result()
                self.assertEqual(hosts.nodes, (4, 2))
                self.assertEqual(membership.world_size, 2)
                self.assertEqual(membership.ranks[0].host, "host-4")
            self.assertIsNone(run(7)[1])
