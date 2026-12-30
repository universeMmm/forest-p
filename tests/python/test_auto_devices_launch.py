"""End-to-end device admission with real spawned CPU workers and a FileStore."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.cluster import AutoDevices, launch


@contextmanager
def _probe(ctx, folder):
    if (folder / "no-probes").exists():
        raise AssertionError("Unexpected device probe")
    indices = []

    def step(index):
        indices.append(index)
        # Only the second physical host running alone is fast. Distinguish
        # otherwise identical CPU devices without relying on machine speed.
        if ctx.node_rank != 1 or ctx.world_size != 1:
            time.sleep(.06)

    yield step
    (folder / f"probe-{os.getpid()}.json").write_text(json.dumps(
        dict(node=ctx.node_rank, world=ctx.world_size, indices=indices)))


@contextmanager
def _broken_probe(ctx, folder):
    def step(index):
        raise RuntimeError("intentional calibration failure")

    yield step


@contextmanager
def _group_probe(ctx, folder):
    def step(index):
        if ctx.world_size == 1:
            time.sleep(.05)

    yield step


def _train(ctx, folder, updates=1):
    receipt = folder / f"entry-{ctx.node_rank}-{os.getpid()}.json"
    receipt.touch()
    torch.set_num_threads(1)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=.25) if ctx.rank == 0 else None
    trainer = ctx.trainer(model, optimizer)
    try:
        for _ in range(updates):
            record = trainer.step(4, lambda start, stop: model.weight.square().mean())
    finally:
        trainer.close()
    receipt.write_text(json.dumps(dict(
        node=ctx.node_rank, rank=ctx.rank, local=ctx.local_rank, world=ctx.world_size,
        selected=ctx.membership.selection["selected_ranks"], source=ctx.membership.selection["source"],
        allocations=record["allocations"], weight=model.weight.item())))


def _finish_job(ctx, folder):
    _train(ctx, folder, updates=ctx.membership.selection["steps"])


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class AutoDevicesLaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        discovery = patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",))
        discovery.start()
        self.addCleanup(discovery.stop)

    def run_hosts(self, prefix, *, nodes=2, probe=_probe, cache=None, steps=1000, entry=_train, **policy):
        store = torch.distributed.FileStore(str(self.folder / "store"), -1)

        def host(node):
            selection = AutoDevices(probe=probe, steps=steps, workload="tiny", cache_dir=cache,
                                    repeats=3, min_gain=.05, **policy)
            return launch(entry, args=(self.folder,), device_selection=selection, prefix=prefix,
                          host=f"host-{node}", node_rank=node, num_nodes=nodes, store=store, timeout_seconds=30)

        with ThreadPoolExecutor(nodes) as pool:
            tasks = [pool.submit(host, node) for node in range(nodes)]
        return tasks

    def test_named_cpu_pair_excludes_other_registered_devices_without_probing(self):
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cuda:0", "cpu")):
            views = [f.result() for f in self.run_hosts("named", probe=None, fixed_devices=("cpu", "cpu"))]
        for view in views:
            self.assertEqual(view.selection["source"], "manual")
            self.assertEqual(view.selection["selected_ranks"], [1, 3])
            self.assertEqual([r.device for r in view.ranks], ["cpu", "cpu"])
            self.assertEqual(view.selection["plan"]["completed_candidates"], 0)
        self.assertEqual(len(list(self.folder.glob("entry-*"))), 2)

    def test_fast_remote_singleton_is_promoted_and_cache_skips_calibration(self):
        for prefix, source in (("first", "measured"), ("second", "cache")):
            views = [task.result() for task in self.run_hosts(prefix, cache=self.folder / "cache")]
            self.assertEqual(views[0].ranks, views[1].ranks)
            self.assertEqual(views[0].local_ranks, ())
            self.assertEqual(views[1].local_ranks, views[1].ranks)
            for view in views:
                self.assertEqual(view.world_size, 1)
                self.assertEqual(view.ranks[0].host, "host-1")
                self.assertEqual(list(view.selection["selected_ranks"]), [1])
                self.assertEqual(view.selection["baseline_rank"], 1)
                self.assertEqual(view.selection["source"], source)
                self.assertGreaterEqual(len(view.selection["candidates"]), 3)

            receipts = [json.loads(p.read_text()) for p in self.folder.glob("entry-*.json")]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0], dict(node=1, rank=0, local=0, world=1, selected=[1],
                                               source=source, allocations=[4], weight=.5))
            for path in self.folder.glob("entry-*.json"):
                path.unlink()
            (self.folder / "no-probes").touch()

        probes = [json.loads(p.read_text()) for p in self.folder.glob("probe-*.json")]
        self.assertEqual({(p["node"], p["world"]) for p in probes}, {(0, 1), (1, 1), (0, 2), (1, 2)})
        for p in probes:
            self.assertEqual(p["indices"], [0, 1, 2, 3])

    def test_calibration_failure_reaches_both_hosts_before_training(self):
        for task in self.run_hosts("broken", probe=_broken_probe):
            with self.assertRaisesRegex(RuntimeError, "intentional calibration failure"):
                task.result()
        self.assertFalse(list(self.folder.glob("entry-*.json")))

    def test_one_coordinator_stops_both_hosts_before_the_second_trial(self):
        from forest_p import _device_selection as selection

        admit = selection._admit_trial
        cache = self.folder / "guard-cache"

        def controlled_elapsed(plan, elapsed, remaining):
            # Control only the coordinator's budget clock. Leave less than one
            # measured trial after the first real worker finishes, without
            # exhausting the budget. The admission rule and Store are real.
            rows = plan["probe_timing"]
            elapsed = plan["budget_seconds"] - min(rows[0]["wall_seconds"], 1.) if rows else 0.
            return admit(plan, elapsed, remaining)

        with patch.object(selection, "_admit_trial", side_effect=controlled_elapsed) as checks:
            owner, helper = [t.result() for t in self.run_hosts(
                "guard", cache=cache, guard_probe_budget=True, probe_budget_seconds=60.,
                root_costs_seconds=(1., 0.), max_probe_fraction=None)]
        self.assertEqual([call.args[2] for call in checks.call_args_list], [3, 2])
        self.assertEqual(owner.selection, helper.selection)
        row = owner.selection
        self.assertEqual(row["source"], "budget")
        self.assertEqual(row["reason"], "estimated_probe_over_budget")
        self.assertEqual(row["candidates"], [])
        self.assertFalse(row["cache_written"])
        self.assertFalse(list(cache.glob("*.json")))
        plan = row["plan"]
        self.assertEqual((plan["completed_candidates"], plan["candidate_count"]), (1, 3))
        trial, = plan["probe_timing"]
        self.assertEqual(trial["ranks"], [0])
        first, second = plan["budget_guard"]["checks"]
        self.assertEqual((first["decision"], second["decision"]), ("run", "estimated_over_budget"))
        self.assertLess(second["elapsed_seconds"], plan["budget_seconds"])
        self.assertEqual(second["estimated_seconds"], 2 * trial["wall_seconds"])
        # Node 0 ran the sole trial. Node 1 is the lower-cost fallback and
        # executes the only training callback, independent of the trial ranking.
        probes = [json.loads(p.read_text()) for p in self.folder.glob("probe-*.json")]
        self.assertEqual(probes, [dict(node=0, world=1, indices=[0, 1, 2, 3])])
        receipts = [json.loads(p.read_text()) for p in self.folder.glob("entry-*.json")]
        self.assertEqual(receipts, [dict(node=1, rank=0, local=0, world=1, selected=[1],
                                         source="budget", allocations=[4], weight=.5)])

    @unittest.skipUnless(find_spec("sqlite3"), "requires local history")
    def test_one_complete_calibration_skips_first_trial_on_both_hosts(self):
        options = dict(max_probe_fraction=None, history_dir=self.folder / "prior",
                       guard_probe_budget=True, entry=_finish_job)
        first, peer = [t.result() for t in self.run_hosts(
            "save-cost", steps=4, probe_budget_seconds=60., **options)]
        self.assertEqual(first.selection["source"], "measured")
        self.assertTrue(first.selection["history_write"]["full_calibration"])
        self.assertEqual(first.selection["calibration_seconds"], peer.selection["calibration_seconds"])
        cost = first.selection["calibration_seconds"]
        (self.folder / "no-probes").touch()
        later = [t.result() for t in self.run_hosts("skip", steps=5, probe_budget_seconds=cost / 2, **options)]
        for view in later:
            decision = view.selection
            self.assertEqual(decision["reason"], "historical_probe_over_budget")
            self.assertEqual(decision["plan"]["completed_candidates"], 0)
            self.assertEqual(decision["plan"]["probe_history"]["minimum_seconds"], cost)
            self.assertEqual(decision["selected_ranks"], [0])
        entries = [json.loads(p.read_text()) for p in self.folder.glob("entry-*.json")]
        self.assertEqual(sorted(e["source"] for e in entries), ["budget", "measured"])
        self.assertEqual({e["source"]: e["weight"] for e in entries}, {"measured": .5**4, "budget": .5**5})

    def test_guard_protocol_mismatch_rejects_both_hosts_before_probing(self):
        store = torch.distributed.FileStore(str(self.folder / "store"), -1)

        def host(node):
            policy = AutoDevices(_probe, steps=1000, workload="tiny", probe_budget_seconds=60.,
                                 guard_probe_budget=node == 0, max_probe_fraction=None)
            return launch(_train, args=(self.folder,), device_selection=policy, prefix="guard-mismatch",
                          host=f"host-{node}", node_rank=node, num_nodes=2, store=store, timeout_seconds=30)

        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(host, node) for node in range(2)]
        for task in tasks:
            with self.assertRaisesRegex(ValueError, "Nodes disagree on automatic device selection"):
                task.result()
        self.assertFalse(list(self.folder.glob("probe-*.json")))
        self.assertFalse(list(self.folder.glob("entry-*.json")))

    def test_faster_group_runs_real_synchronized_update_on_both_hosts(self):
        views = [task.result() for task in self.run_hosts("pair", probe=_group_probe)]
        for view in views:
            self.assertEqual(view.selection["selected_ranks"], [0, 1])
            self.assertEqual(view.selection["reason"], "measured_group_gain")
        receipts = [json.loads(p.read_text()) for p in self.folder.glob("entry-*.json")]
        self.assertEqual(sorted(row["rank"] for row in receipts), [0, 1])
        for row in receipts:
            self.assertEqual(row["weight"], .5)
            self.assertEqual(sum(row["allocations"]), 4)

    def test_explicit_remote_choice_records_real_first_partition(self):
        from forest_p import _selection_history

        (self.folder / "no-probes").touch()
        for task in self.run_hosts("explicit", fixed_ranks=(1,), steps=1, history_dir=self.folder, check_links=True):
            view = task.result()
            info = view.selection
            self.assertEqual(info["source"], "manual")
            self.assertEqual(info["link"]["num_nodes"], 2)
            self.assertEqual(info["selected_ranks"], [1])
            if view.node_rank == 0:
                self.assertEqual(info["history_write"], dict(status="recorded", reason="committed",
                                                              full_calibration=False))
            else:
                self.assertNotIn("history_write", info)
            record = _selection_history.inspect(self.folder, info["history_key"], 1, [(1,)])
            observed, = record["observations"]
            self.assertEqual(observed["runs"], 1)
            self.assertEqual(observed["first_batch"]["allocations"], [4])

    def test_remote_short_run_never_becomes_a_full_duration_sample(self):
        (self.folder / "no-probes").touch()
        owner, helper = [t.result() for t in self.run_hosts("partial", fixed_ranks=(1,), history_dir=self.folder)]
        self.assertFalse(owner.local_ranks)
        self.assertEqual(owner.selection, dict(helper.selection, history_write=dict(
            status="skipped", reason="partial_training", completed_steps=1, full_calibration=False)))
        self.assertFalse(list(self.folder.glob("*.sqlite3")))

    def test_three_launchers_wait_for_final_link_before_cpu_sampling(self):
        from threading import Event
        from forest_p import _selection_link

        done = Event()
        observe_link = _selection_link.observe
        sampled = []

        def measure(scope, node, count):
            result = observe_link(scope, node, count)
            if not node:
                done.set()
            return result

        def sample():
            sampled.append(done.is_set())
            return dict(status="clear", busy_fractions=[.2] * 3, logical_cpus=8, seconds=.12)

        with (patch.object(_selection_link, "observe", side_effect=measure),
              patch("forest_p._cpu_load.observe", side_effect=sample)):
            views = [f.result() for f in self.run_hosts("links-first", nodes=3, check_links=True,
                     check_cpu_load=True, fixed_ranks=(1,), history_dir=self.folder)]
        self.assertEqual(sampled, [True] * 6)
        for view in views:
            self.assertEqual(view.selection["link"]["num_nodes"], 3)
            self.assertEqual(view.selection["cpu_load"]["after_training"]["status"], "clear")

    def test_single_device_runs_training_directly(self):
        (self.folder / "no-probes").touch()
        view = self.run_hosts("single", nodes=1)[0].result()
        self.assertEqual(view.selection["source"], "only_device")
        self.assertEqual(list(view.selection["selected_ranks"]), [0])
        receipts = [json.loads(p.read_text()) for p in self.folder.glob("entry-*.json")]
        self.assertEqual(receipts, [dict(node=0, rank=0, local=0, world=1, selected=[0],
                                         source="only_device", allocations=[4], weight=.5)])

    def test_load_decision_includes_idle_hosts_before_training_and_publication(self):
        from forest_p import _selection_history

        (self.folder / "no-probes").touch()
        clear = dict(status="clear", logical_cpus=8, busy_fractions=[.1] * 3, seconds=.12)
        busy = dict(status="busy", logical_cpus=8, busy_fractions=[.8] * 3, seconds=.12)
        # Real FileStore and CPU workers. The two logical launchers share
        # this process, so control only the readings at each barrier.
        with patch("forest_p._cpu_load.observe", side_effect=[clear, clear, clear, busy]) as observe:
            views = [t.result() for t in self.run_hosts("load-finish", fixed_ranks=(1,),
                                                        history_dir=self.folder, check_cpu_load=True)]
        self.assertEqual(observe.call_count, 4)
        self.assertEqual(views[0].selection, dict(views[1].selection, history_write=dict(
            status="skipped", reason="cpu_after_training_busy", full_calibration=False)))
        self.assertEqual(views[0].local_ranks, ())
        row = views[0].selection
        self.assertEqual(row["cpu_load"]["after_training"]["status"], "busy")
        self.assertEqual(row["source"], "manual")
        self.assertEqual(_selection_history.inspect(self.folder, row["history_key"], 1000, [(1,)])["observations"], [])
        with patch("forest_p._cpu_load.observe", return_value=busy) as observe:
            views = [t.result() for t in self.run_hosts("load-busy", history_dir=self.folder, check_cpu_load=True)]
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(views[0].selection, dict(views[1].selection, history_write=dict(
            status="skipped", reason="cpu_start_busy", full_calibration=False)))
        self.assertEqual(views[0].selection["source"], "load")
        self.assertEqual(views[0].selection["selected_ranks"], [0])
        self.assertNotIn("history_key", views[0].selection)
