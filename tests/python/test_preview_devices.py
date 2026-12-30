"""Single-host selection previews. Only control FileStore launches run CPU workers."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _device_selection as selection
from forest_p import _selection_history as history
from forest_p import cluster
from forest_p.cluster import AutoDevices, preview_devices
from forest_p.training import Checkpoints, TrainingJob


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires distributed Store")
class PreviewDevicesTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        discovery = patch("forest_p._cluster_membership.discover_local_devices", return_value=("cuda:0", "cpu"))
        self.discover = discovery.start()
        self.addCleanup(discovery.stop)
        self.forbidden = Mock(side_effect=AssertionError("unexpected probe, worker, or write"))
        self.policy = AutoDevices(self.forbidden, 512, "copy", cache_dir=self.root / "cache",
                                  history_dir=self.root / "history", inline_single=True)

    def snapshot(self):
        return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in self.root.rglob("*")
                if path.is_file()}

    def test_inline_precision_isolates_cache_and_history_without_touching_the_old_files(self):
        def preview(policy=self.policy):
            return preview_devices(policy, host="local", store_kind="file")

        with patch.object(selection, "_read", wraps=selection._read) as read:
            cold = preview()
        path = read.call_args.args[0]
        rows = [dict(ranks=g, step_seconds=[t] * 4, setup_seconds=.1)
                for g, t in zip(cold["groups"], (.2, .01, .1), strict=True)]
        self.assertTrue(selection._write(path, rows))
        self.assertEqual(preview()["source"], "cache")
        before = self.snapshot()
        spawned = replace(self.policy, inline_single=False)
        child_key = preview(spawned)["history_key"]
        keys = [cold["history_key"]]
        for mode in (torch.autocast("cpu", dtype=torch.bfloat16),
                     torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
                     patch.object(torch, "get_default_dtype", return_value=(
                         torch.float64 if torch.get_default_dtype() != torch.float64 else torch.float32)),
                     patch.object(torch, "get_float32_matmul_precision", return_value=(
                         "high" if torch.get_float32_matmul_precision() != "high" else "highest"))):
            with mode:
                result = preview()
                self.assertEqual(result["source"], "pending")
                keys.append(result["history_key"])
                self.assertEqual(preview(spawned)["history_key"], child_key)
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(preview()["source"], "cache")
        self.assertEqual(self.snapshot(), before)

    def test_cold_probe_is_pending_without_launch_or_writes(self):
        with patch.multiple(cluster, _open_store=self.forbidden, _worker=self.forbidden), \
                patch.multiple(selection, _write=self.forbidden, record_result=self.forbidden):
            result = preview_devices(self.policy, host="private-host")
        self.assertTrue(result["preview"])
        self.assertEqual(result["source"], "pending")
        self.assertEqual(result["action"], "probe")
        self.assertIsNone(result["selected_ranks"])
        self.assertEqual(result["groups"], [[0], [1], [0, 1]])
        self.assertEqual(result["fallback_ranks"], [0])
        self.assertEqual(result["plan"]["completed_candidates"], 0)
        self.assertFalse(result["cache_written"])
        self.assertGreaterEqual(result["preview_seconds"], 0.)
        self.assertNotIn("private-host", json.dumps(result, allow_nan=False))
        self.forbidden.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cache_and_runtime_key_match_file_launch(self):
        settings = dict(host="local", cpu_thread_budget=1, cuda_host_thread_budget=2)
        with patch.object(selection, "_read", wraps=selection._read) as read:
            cold = preview_devices(self.policy, store_kind="file", **settings)
        path = read.call_args.args[0]
        # Deliberately make CPU fastest. The CUDA rank is a simulated offer only.
        rows = [dict(ranks=g, step_seconds=[t] * 4, setup_seconds=.1)
                for g, t in zip(cold["groups"], (.2, .01, .1), strict=True)]
        self.assertTrue(selection._write(path, rows))
        before = self.snapshot()
        warm = preview_devices(self.policy, store_kind="file", **settings)
        self.assertEqual((warm["source"], warm["action"], warm["selected_ranks"]), ("cache", "reuse", [1]))
        self.assertEqual(warm["estimate"]["profile_source"], "cache")
        self.assertEqual(len(warm["estimate"]["candidates"]), 3)
        self.assertFalse(warm["cache_written"])
        self.assertEqual(self.snapshot(), before)
        for change in (dict(store_kind="tcp"), dict(host="other"), dict(cpu_thread_budget=2),
                       dict(cuda_host_thread_budget=1)):
            with self.subTest(**change):
                changed = preview_devices(self.policy, **(dict(store_kind="file", **settings) | change))
                self.assertNotEqual(changed["history_key"], warm["history_key"])
                self.assertEqual(changed["source"], "pending")
        seen = []
        actual = cluster.launch(lambda ctx: seen.append(ctx.device.type), prefix="control",
                                store=torch.distributed.FileStore(str(self.root / "store"), -1),
                                device_selection=self.policy, **settings)
        self.assertEqual(seen, ["cpu"])
        for key in ("roster", "history_key", "selected_ranks", "source", "action"):
            self.assertEqual(actual.selection[key], warm[key])
        self.assertNotIn("preview", actual.selection)
        self.assertTrue(self.policy.history_dir.exists())
        before = self.snapshot()
        preview_devices(self.policy, store_kind="file", **settings)
        self.assertEqual(self.snapshot(), before)
        self.forbidden.assert_not_called()

    def test_history_reuse_and_failure_barrier_are_read_only(self):
        policy = replace(self.policy, cache_dir=None)
        key = preview_devices(policy)["history_key"]
        for _ in range(3):
            for ranks, seconds in (([0], 20.), ([0, 1], 12.)):
                self.assertTrue(history.record(policy.history_dir, key, policy.steps, ranks,
                                               source="manual", elapsed_seconds=seconds))
        before = self.snapshot()
        reuse = preview_devices(policy)
        self.assertEqual((reuse["source"], reuse["selected_ranks"]), ("history", [0, 1]))
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(history.record(policy.history_dir, key, policy.steps, [0, 1], source="manual",
                                       elapsed_seconds=.1, error=RuntimeError()))
        before = self.snapshot()
        retry = preview_devices(policy)
        self.assertEqual(retry["source"], "pending")
        self.assertEqual(retry["history"]["reason"], "recent_failure")
        self.assertEqual(self.snapshot(), before)
        self.forbidden.assert_not_called()

    def test_busy_cpu_guard_bypasses_cache_and_history(self):
        busy = dict(status="busy", logical_cpus=8, busy_fractions=[.8] * 3, seconds=.2)
        policy = replace(self.policy, check_cpu_load=True)
        with patch("forest_p._cpu_load.observe", return_value=busy), \
                patch.object(selection, "_read", self.forbidden), \
                patch("forest_p._selection_history._connect", self.forbidden):
            result = preview_devices(policy)
            forced = preview_devices(replace(policy, max_probe_fraction=None))
        self.assertEqual((result["source"], result["reason"], result["selected_ranks"]), ("load", "cpu_busy", [0]))
        self.assertEqual(result["cpu_load"]["hosts"], [busy])
        self.assertNotIn("history_key", result)
        self.assertEqual(forced["source"], "pending")
        self.assertIsNone(forced["selected_ranks"])
        self.forbidden.assert_not_called()

    def test_explicit_choices_and_unavailable_groups(self):
        for options in (dict(fixed_ranks=(1,)), dict(fixed_devices=("cpu",), probe=None)):
            with self.subTest(**options):
                direct = preview_devices(replace(self.policy, **options))
                self.assertEqual((direct["source"], direct["selected_ranks"]), ("manual", [1]))
        with self.assertRaisesRegex(ValueError, "fixed_ranks"):
            preview_devices(replace(self.policy, fixed_ranks=(0, 1), max_candidates=2))
        self.discover.return_value = ("cpu",)
        with self.assertRaisesRegex(ValueError, "accelerator_primary"):
            preview_devices(replace(self.policy, accelerator_primary=True))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cpu_only_and_multiple_workers_respect_effective_team_size(self):
        self.discover.return_value = ("cpu",)
        only = preview_devices(self.policy)
        self.assertEqual((only["source"], only["selected_ranks"]), ("only_device", [0]))
        self.assertFalse(only["cache_written"])
        settings = dict(cpu_workers=2, cpu_thread_budget=1)
        for policy in (self.policy, replace(self.policy, fixed_ranks=(0, 1))):
            with self.assertRaisesRegex(ValueError, "budgeted thread"):
                preview_devices(policy, **settings)
        direct = preview_devices(replace(self.policy, probe_budget_seconds=0.), **settings)
        self.assertEqual([r["device"] for r in direct["roster"]], ["cpu", "cpu"])
        self.assertEqual((direct["source"], direct["selected_ranks"]), ("budget", [0]))
        self.assertEqual(direct["reason"], "seconds_budget_exceeded")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_launcher_settings(self):
        with self.assertRaisesRegex(TypeError, "AutoDevices"):
            preview_devices(None)
        for options in (dict(store_kind="hash"), dict(store_node_rank=True), dict(store_node_rank=1),
                        dict(store_kind="file", store_node_rank=0), dict(cpu_workers=0), dict(host=""),
                        dict(cpu_thread_budget=0), dict(cuda_host_thread_budget=True)):
            with self.subTest(**options), self.assertRaises(ValueError):
                preview_devices(self.policy, **options)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_bound_resume_reads_saved_cpu_topology_before_search(self):
        job = TrainingJob(
            lambda: torch.nn.Linear(1, 1), lambda m: torch.optim.SGD(m.parameters(), lr=.01),
            lambda step, start, end, device: torch.ones(end - start, 1, device=device),
            lambda m, batch: m(batch).square().mean(), steps=2, batch_size=2, dynamic=False,
            checkpoints=Checkpoints(self.root / "saved", "resume", interval=1))
        control = AutoDevices(None, 2, "copy", fixed_devices=("cpu",), inline_single=True)
        cluster.launch(lambda ctx: job.run(ctx), prefix="save", host="local", device_selection=control,
                       store=torch.distributed.FileStore(str(self.root / "store"), -1))
        before = self.snapshot()
        resume = replace(job, steps=5, checkpoints=replace(job.checkpoints, resume=True))
        policy = replace(self.policy, probe=resume.probe, steps=5, check_cpu_load=True)
        with patch.multiple(selection, _shortlist=self.forbidden, _read=self.forbidden, observe_load=self.forbidden), \
                patch.object(cluster, "_worker", self.forbidden):
            report = preview_devices(policy, host="local", store_kind="file")
            with self.assertRaisesRegex(ValueError, "total"):
                preview_devices(replace(policy, steps=3), host="local")
            with self.assertRaisesRegex(ValueError, "accelerator_primary"):
                preview_devices(replace(policy, accelerator_primary=True), host="local")
        self.assertEqual(report["source"], "checkpoint")
        self.assertEqual(report["selected_ranks"], [1])
        self.assertEqual(report["checkpoint_cursor_hint"], 2)
        self.assertNotIn("history_key", report)
        self.assertEqual(self.snapshot(), before)
        self.forbidden.assert_not_called()
