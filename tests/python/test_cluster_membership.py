"""Registration uses one host offer per node and an immutable global device inventory."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import timedelta
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import torch
from forest_p import _cluster_membership as cluster


class InventoryTests(unittest.TestCase):
    def test_cuda_then_mps_then_cpu_even_when_preferred_device_is_cpu(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 3
        backend = SimpleNamespace(version=SimpleNamespace(cuda="12.8"), cuda=cuda)
        status = dict(available=True, mps_available=True, selected_device="cpu")
        with patch.object(cluster, "pytorch_status", return_value=status), \
             patch.dict(sys.modules, torch=backend), patch.dict(os.environ, LOCAL_RANK="64"):
            self.assertEqual(cluster.discover_local_devices(), ("cuda:0", "cuda:1", "cuda:2", "mps", "cpu"))
            cuda.current_device.assert_not_called()
            cuda.is_available.side_effect = OSError("unavailable driver")
            self.assertEqual(cluster.discover_local_devices(), ("mps", "cpu"))

    def test_cpu_torch_build_does_not_initialize_cuda(self):
        cuda = Mock()
        backend = SimpleNamespace(version=SimpleNamespace(cuda=None), cuda=cuda)
        with patch.object(cluster, "pytorch_status", return_value=dict(available=True, mps_available=False)), \
             patch.dict(sys.modules, torch=backend):
            self.assertEqual(cluster.discover_local_devices(), ("cpu",))
            self.assertFalse(cuda.mock_calls)

    def test_base_only_install_and_registration(self):
        # No site-packages in this interpreter. Pure Python discovery and a CPU membership still work.
        program = """
import sys
sys.path.insert(0,sys.argv[1])
from forest_p._cluster_membership import discover_local_devices,register_cluster
assert discover_local_devices()==('cpu',) and 'torch' not in sys.modules
class Store:
    def __init__(self): self.data={}
    def get(self,key): return self.data[key]
    def set(self,key,value): self.data[key]=value
    def add(self,key,n):
        self.data[key]=int(self.data.get(key,0))+n
        return self.data[key]
m=register_cluster(Store(),prefix='fresh',node_rank=0,num_nodes=1)
assert m.world_size==1 and m.local_ranks[0].device=='cpu' and 'torch' not in sys.modules
"""
        with tempfile.TemporaryDirectory() as tmp:
            copytree(Path(cluster.__file__).resolve().parent, Path(tmp) / "forest_p")
            subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program, tmp], check=True, timeout=40)


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires a real PyTorch Store")
class RegistrationTests(unittest.TestCase):
    def stores(self, nodes):
        dist = torch.distributed
        if hasattr(dist, "HashStore"):
            store = dist.HashStore()
            store.set_timeout(timedelta(seconds=3))
            return [store]*nodes
        return self.files(nodes)

    def files(self, nodes):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        stores = [torch.distributed.FileStore(str(Path(folder.name) / "registry"), nodes) for _ in range(nodes)]
        for store in stores:
            store.set_timeout(timedelta(seconds=3))
        return stores

    def enroll(self, stores, offers, prefix="run"):
        with ThreadPoolExecutor(len(offers)) as pool:
            futures = [pool.submit(cluster.register_cluster, store, prefix=prefix, **offer)
                       for store, offer in zip(stores, offers)]
            return [f.exception(timeout=8) or f.result(timeout=1) for f in futures]

    def test_heterogeneous_layout_is_identical_in_arrival_independent_order(self):
        self.check_layout(self.stores(3))

    def test_independent_file_store_clients(self):
        self.check_layout(self.files(3))

    def check_layout(self, stores):
        devices = [("cpu", "cuda:1", "cuda:0"), ("mps", "cpu"), ("cuda:0", "cpu")]
        order = [2, 0, 1]
        offers = [dict(num_nodes=3,node_rank=i,host=f"host-{i}",devices=devices[i]) for i in order]
        memberships = self.enroll(stores, offers)
        expected = [(0,0,0,"cuda:0"),(1,1,0,"cuda:1"),(2,2,0,"cpu"),
                    (3,0,1,"mps"),(4,1,1,"cpu"),(5,0,2,"cuda:0"),(6,1,2,"cpu")]
        for i, view in zip(order, memberships):
            self.assertIsInstance(view, cluster.ClusterMembership)
            self.assertEqual(view.ranks, memberships[0].ranks)
            self.assertEqual((view.world_size, view.num_nodes, view.node_rank), (7, 3, i))
            self.assertEqual([(x.rank,x.local_rank,x.node_rank,x.device) for x in view.ranks], expected)
            self.assertTrue(all(x.node_rank == i and x.host == f"host-{i}" for x in view.local_ranks))
            with self.assertRaises(FrozenInstanceError):
                view.ranks[0].device = "cpu"
        with self.assertRaisesRegex(ValueError, "already registered"):
            cluster.register_cluster(stores[0], prefix="run", **offers[0])
        self.assertEqual(self.enroll(stores, offers, "fresh"), memberships)

    def test_two_cpu_workers_on_one_host_get_distinct_worker_ranks(self):
        offers = [dict(num_nodes=2, node_rank=0, host="mac", devices=["cpu", "mps"]),
                  dict(num_nodes=2, node_rank=1, host="ubuntu", devices=["cpu"], cpu_workers=2)]
        views = self.enroll(self.stores(2), offers)
        expected = (cluster.ClusterRank(0, 0, 0, "mac", "mps"), cluster.ClusterRank(1, 1, 0, "mac", "cpu"),
                    cluster.ClusterRank(2, 0, 1, "ubuntu", "cpu"), cluster.ClusterRank(3, 1, 1, "ubuntu", "cpu"))
        self.assertEqual([view.ranks for view in views], [expected, expected])
        self.assertEqual([view.local_ranks for view in views], [expected[:2], expected[2:]])

    def test_old_offer_retains_single_cpu_registration(self):
        offers = [dict(num_nodes=2, node_rank=0, host="legacy", devices=["cpu"]),
                  dict(num_nodes=2, node_rank=1, host="current", devices=["cpu"])]
        prepare_offer = cluster._offer

        def with_legacy_node(*args, **kwargs):
            offer = prepare_offer(*args, **kwargs)
            if offer["host"] == "legacy":
                del offer[cluster._CPU_WORKERS]
            return offer

        with patch.object(cluster, "_offer", side_effect=with_legacy_node):
            views = self.enroll(self.stores(2), offers)
            self.assertEqual([view.world_size for view in views], [2, 2])
            self.assertEqual(views[0].ranks, views[1].ranks)
            failures = self.enroll(self.stores(2), [offers[0], dict(offers[1], cpu_workers=2)])
        self.assertTrue(all(isinstance(error, ValueError) for error in failures))
        self.assertEqual({str(error) for error in failures},
                         {"Cluster registration failed: Multi-CPU jobs require every node to support cpu_workers"})

    def test_new_follower_refuses_a_legacy_manifest_for_multiple_workers(self):
        store = self.stores(1)[0]
        prefix = "legacy-coordinator"
        stem = f"{prefix}/membership-v1/"
        legacy = dict(num_nodes=2, node_rank=0, host="legacy", devices=["cpu"])
        modern = dict(num_nodes=2, node_rank=1, host="modern", devices=["cpu"], cpu_workers=2)
        offer = cluster._offer(2, 1, ["cpu"], "modern", 2)
        store.add(stem + "arrivals", 1)
        store.set(stem + "offer/1", json.dumps(legacy).encode())
        store.set(stem + "manifest", json.dumps({"nodes": [legacy, offer]}).encode())
        with self.assertRaisesRegex(ValueError, "every node to support cpu_workers"):
            cluster.register_cluster(store, prefix=prefix, **modern)
        self.assertFalse(store.check([stem + "ready/2"]))
        self.assertFalse(store.check([stem + "committed"]))

    def test_all_nodes_receive_configuration_errors(self):
        offers = [dict(num_nodes=3,node_rank=i,host=f"node{i}",devices=["cpu"]) for i in range(3)]
        for change, message in [
            (dict(node_rank=0), "Duplicate"), (dict(host="node0"), "Duplicate"),
            (dict(devices=["cpu","cuda:0","cuda:0"]), "at most once"),
            (dict(devices=["cuda:0"]), "CPU once"), (dict(devices="cpu"), "collection"),
            (dict(devices=["cpu","cuda:-1"]), "Invalid training device"),
            (dict(num_nodes=4), "disagree"), (dict(node_rank=4), "node_rank"),
            (dict(cpu_workers=0), "cpu_workers"), (dict(cpu_workers=True), "cpu_workers"),
            (dict(cpu_workers=cluster._MAX_CPU_WORKERS + 1), "cpu_workers"),
        ]:
            with self.subTest(change=change):
                modified = [*offers[:2], dict(offers[2], **change)]
                results = self.enroll(self.stores(3), modified)
                self.assertTrue(all(isinstance(e, ValueError) for e in results))
                self.assertEqual(len({str(e) for e in results}), 1)
                self.assertRegex(str(results[0]), message)

    def test_local_discovery_failure_reaches_other_node(self):
        with patch.object(cluster, "discover_local_devices", side_effect=RuntimeError("local enumeration failed")):
            failures = self.enroll(self.stores(2), [
                dict(num_nodes=2, node_rank=0, host="a", devices=["cpu"]),
                dict(num_nodes=2, node_rank=1, host="b"),
            ])
        self.assertTrue(all(isinstance(e, ValueError) for e in failures))
        self.assertEqual({str(e) for e in failures}, {"Cluster registration failed: RuntimeError: local enumeration failed"})

    def test_missing_member_uses_store_timeout(self):
        store = self.stores(1)[0]
        store.set_timeout(timedelta(milliseconds=100))
        with self.assertRaisesRegex(ValueError, "Cluster registration failed"):
            cluster.register_cluster(store, prefix="missing", num_nodes=2, node_rank=0, host="first", devices=["cpu"])
