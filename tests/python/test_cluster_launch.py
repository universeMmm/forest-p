"""End-to-end CPU checks for the public multiprocess cluster launcher."""

from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.cluster import launch


def _train(context, folder):
    torch.set_num_threads(1)
    if str(context.device) != "cpu":
        raise AssertionError("Expected a CPU worker")
    runs = []
    for iteration in range(2):
        model = torch.nn.Linear(1, 1, bias=False)
        initial = float(iteration + 1)
        with torch.no_grad():
            model.weight.fill_(initial if context.rank == 0 else -9.)
        optimizer = torch.optim.SGD(model.parameters(), lr=.125) if context.rank == 0 else None
        trainer = context.trainer(model, optimizer)
        try:
            if model.weight.item() != initial:
                raise AssertionError("Worker missed the new trainer's initial weights")
            steps = []
            for step, batch in enumerate((1, 1, 5, 0, 3)):
                used = []
                def loss(start, end):
                    used.extend(range(start, end))
                    x = torch.arange(start, end, dtype=torch.float32) + step + 1
                    return model(x[:, None]).mean()
                record = trainer.step(batch, loss, microbatch_size=2)
                steps.append(dict(used=used, counts=record["allocations"], weight=model.weight.item()))
            runs.append(steps)
        finally:
            trainer.close()
    Path(folder, f"worker-{context.rank}.json").write_text(json.dumps(dict(
        pid=os.getpid(), node=context.node_rank, local=context.local_rank,
        devices=[(v.rank, v.node_rank, v.host, v.device) for v in context.devices],
        world=context.world_size, runs=runs)))


def _fail(context, folder):
    # Both jobs must already have a live worker when rank zero fails.
    if context.rank == 1:
        context.store.set("waiting", b"1")
        try:
            context.store.get("never-published")
        finally:
            Path(folder, "wait-ended-without-termination").touch()
    else:
        context.store.get("waiting")
        raise RuntimeError("planned cluster worker failure")


def _host(node, folder, fail):
    torch.set_num_threads(1)
    store = torch.distributed.FileStore(str(Path(folder, "shared-store")), -1)
    store.set_timeout(timedelta(seconds=45))
    error = None
    members = None
    with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)):
        try:
            membership = launch(_fail if fail else _train, node_rank=node, num_nodes=2,
                                host=f"host-{node}", prefix="test", store=store, args=(folder,), timeout_seconds=45)
            members = [(r.rank, r.node_rank, r.host, r.device) for r in membership.ranks]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    Path(folder, f"host-{node}.json").write_text(json.dumps(dict(
        pid=os.getpid(), members=members, error=error,
        live_children=[p.pid for p in multiprocessing.active_children()])))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class ClusterLaunchTests(unittest.TestCase):
    def check_training(self, folder, hosts):
        workers = [json.loads(Path(folder, f"worker-{i}.json").read_text()) for i in range(hosts)]
        expected_members = [[i, i, f"host-{i}", "cpu"] for i in range(hosts)]
        self.assertEqual(len({w["pid"] for w in workers}), hosts)
        for rank, w in enumerate(workers):
            self.assertEqual((w["node"], w["local"], w["world"], w["devices"]), (rank, 0, hosts, expected_members))
        for iteration in range(2):
            weight = float(iteration + 1)
            for step, batch in enumerate((1, 1, 5, 0, 3)):
                rows = [w["runs"][iteration][step] for w in workers]
                self.assertEqual(sorted(x for row in rows for x in row["used"]), list(range(batch)))
                counts = [len(r["used"]) for r in rows]
                if hosts == 2 and step < 2:
                    self.assertEqual(counts, [1, 0] if step == 0 else [0, 1])
                if batch:
                    weight -= .125 * ((batch - 1) / 2 + step + 1)
                for row in rows:
                    self.assertEqual(row["counts"], counts)
                    self.assertAlmostEqual(row["weight"], weight, places=6)
        return workers

    def test_local_cpu_starts_a_separate_worker(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)):
            # FileStore also works on machines where test jobs cannot open a listening socket.
            store = torch.distributed.FileStore(str(Path(folder, "local")), -1)
            view = launch(_train, prefix="single", store=store, host="host-0", args=(folder,), timeout_seconds=30)
            self.assertEqual((view.world_size, view.local_ranks[0].device), (1, "cpu"))
            self.assertNotEqual(self.check_training(folder, 1)[0]["pid"], os.getpid())
            del store

    def run_hosts(self, folder, fail):
        ctx = multiprocessing.get_context("spawn")
        jobs = [ctx.Process(target=_host, args=(i, folder, fail)) for i in range(2)]
        try:
            for p in jobs:
                p.start()
            deadline = time.monotonic() + 70
            for p in jobs:
                p.join(max(0., deadline - time.monotonic()))
            self.assertTrue(all(p.exitcode == 0 for p in jobs), [p.exitcode for p in jobs])
        finally:
            for p in jobs:
                if p.is_alive():
                    p.terminate()
                if p.pid is not None:
                    p.join(timeout=3)
                    if p.is_alive():
                        p.kill()
                        p.join()
                p.close()
        result = [json.loads(Path(folder, f"host-{i}.json").read_text()) for i in range(2)]
        self.assertTrue(all(not h["live_children"] for h in result))
        return result

    def test_two_hosts_train_on_one_filestore(self):
        with tempfile.TemporaryDirectory() as folder:
            hosts = self.run_hosts(folder, fail=False)
            self.assertEqual([h["error"] for h in hosts], [None, None])
            workers = self.check_training(folder, 2)
            self.assertEqual(hosts[0]["members"], hosts[1]["members"])
            self.assertEqual(hosts[0]["members"], workers[0]["devices"])
            self.assertEqual(len({w["pid"] for w in hosts + workers}), 4)

    def test_worker_failure_stops_both_hosts_and_the_blocked_peer(self):
        with tempfile.TemporaryDirectory() as folder:
            hosts = self.run_hosts(folder, fail=True)
            for item in hosts:
                self.assertIn("planned cluster worker failure", item["error"])
            self.assertFalse(Path(folder, "wait-ended-without-termination").exists())
