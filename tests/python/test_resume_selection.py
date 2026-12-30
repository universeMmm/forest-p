"""Single-host automatic routing from real CPU snapshots and synthetic device rosters."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _device_selection as selection
from forest_p._training_checkpoint import _resume_group
from forest_p.cluster import AutoDevices, ClusterContext, ClusterMembership, ClusterRank
from forest_p.training import Checkpoints, TrainingJob


def _pool(*devices, host="local"):
    return ClusterMembership(1, 0, tuple(ClusterRank(i, i, 0, host, name) for i, name in enumerate(devices)))


def _context():
    pool = _pool("cpu")
    return ClusterContext(pool.ranks[0], pool, torch.device("cpu"), local_test_store(timeout=5))


def _rewrite(path, edit):
    data = torch.load(path, map_location="cpu", weights_only=True)
    edit(data)
    torch.save(data, path)
    head = path.name.rsplit("-", 1)[0]
    return path.rename(path.with_name(head + "-" + sha256(path.read_bytes()).hexdigest() + ".pt"))


class ResumeSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.spec = Checkpoints(self.root, "copy", interval=2)
        self.pool = _pool("mps", "cpu")
        # Mask the second batch so the cursor differs from the optimizer count.
        self.job = TrainingJob(
            lambda: torch.nn.Linear(1, 1), lambda m: torch.optim.SGD(m.parameters(), lr=.01, momentum=.9),
            lambda step, start, end, device: (torch.ones(end - start, 1, device=device), step != 1),
            lambda m, batch: (m(batch[0]).square().sum() * int(batch[1]), len(batch[0]) * int(batch[1])),
            batch_size=3, microbatch_size=2, steps=4, normalization="tokens", dynamic=False, checkpoints=self.spec)
        self.resume = replace(self.job, steps=5, checkpoints=replace(self.spec, resume=True))

    def test_bound_probe_bypasses_search_and_never_reads_or_writes_timings(self):
        self.job.run(_context())
        job = replace(self.resume, steps=512)
        history, cache = self.root / "history", self.root / "cache"
        policy = AutoDevices(job.probe, steps=512, workload="copy", cache_dir=cache, history_dir=history,
                             guard_probe_budget=True, probe_budget_seconds=60, probe_payback="median",
                             max_candidates=2, check_cpu_load=True, require_calibration_agreement=True)
        forbidden = Mock(side_effect=AssertionError("unexpected search or timing access"))
        # Ordinary candidate search rejects this budget with three singletons.
        pool = _pool("cuda:0", "mps", "cpu")
        with patch.multiple(selection, _shortlist=forbidden, _read=forbidden, _write=forbidden, observe_load=forbidden), \
                patch("forest_p._selection_history._connect", forbidden):
            result = selection.select(pool, policy, None, forbidden, forbidden, ())
        forbidden.assert_not_called()
        self.assertFalse(history.exists() or cache.exists())
        self.assertEqual(result.ranks, _pool("cpu").ranks)
        report = result.selection
        self.assertEqual(report["source"], "checkpoint")
        self.assertEqual(report["action"], "direct")
        self.assertEqual(report["selected_ranks"], [2])
        self.assertEqual(report["steps"], 512)
        self.assertEqual(report["checkpoint_cursor_hint"], 4)
        self.assertFalse(report["cache_written"])
        self.assertNotIn("history_key", report)
        self.assertEqual(report["plan"]["completed_candidates"], 0)
        self.assertEqual(report["plan"]["probe_steps"], 0)
        self.assertEqual(report["plan"]["skip_reason"], "resume_topology")

    def test_explicit_constraints_still_apply_and_budget_is_total_steps(self):
        self.job.run(_context())
        policy = AutoDevices(self.resume.probe, steps=5, workload="copy")
        for options, reason in ((dict(steps=1), "total"), (dict(accelerator_primary=True), "accelerator_primary"),
                                (dict(root_node=1), "topology"), (dict(root_costs_seconds=(1., 2.)), "topology")):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, reason):
                selection.select(self.pool, replace(policy, **options), None, None, None, ())

    def test_completed_job_still_routes_to_saved_device_without_any_probes(self):
        self.job.run(_context())
        job = replace(self.resume, steps=4)
        policy = AutoDevices(job.probe, steps=4, workload="copy", max_probe_fraction=None)
        for pool in (self.pool, _pool("cpu")):
            result = selection.select(pool, policy, None, None, None, ())
            self.assertEqual(result.ranks, _pool("cpu").ranks)
            self.assertEqual(result.selection["source"], "checkpoint")
            self.assertEqual(result.selection["checkpoint_cursor_hint"], 4)

    def test_compact_local_rank_routes_without_building_model_or_mutating_checkpoints(self):
        report = self.job.run(_context()).report
        self.assertEqual(report["optimizer_steps"], 3)
        before = {p: p.read_bytes() for p in self.spec.folder.iterdir()}
        factory = Mock(side_effect=AssertionError("routing constructed a model"))
        with patch.object(torch, "load", wraps=torch.load) as loads:
            for steps in (4, 5, 512):
                job = replace(self.resume, steps=steps, model_factory=factory)
                self.assertEqual(_resume_group(job, self.pool), ((1,), 4))
                self.assertEqual(_resume_group(job, _pool("cpu")), ((0,), 4))
        factory.assert_not_called()
        self.assertTrue(loads.called)
        for call in loads.call_args_list:
            self.assertIs(call.kwargs["weights_only"], True)
            self.assertEqual(call.kwargs["map_location"], "cpu")
        self.assertEqual(before, {p: p.read_bytes() for p in self.spec.folder.iterdir()})

    def test_preview_does_not_replace_worker_schema_validation(self):
        self.job.run(_context())
        changed = replace(self.resume, model_factory=lambda: torch.nn.Linear(1, 2))
        self.assertEqual(_resume_group(changed, self.pool), ((1,), 4))
        with self.assertRaisesRegex(ValueError, "model"):
            changed.run(_context())

    def test_missing_namespace_not_created_and_wrong_launch_kinds_rejected(self):
        for job, pool in ((self.job, self.pool), (replace(self.resume, checkpoints=None), self.pool),
                          (self.resume, replace(self.pool, num_nodes=2)),
                          (replace(self.resume, checkpoints=replace(self.resume.checkpoints, allow_shrink=True)),
                           self.pool)):
            with self.assertRaisesRegex(ValueError, "unchanged topology"):
                _resume_group(job, pool)
        with self.assertRaisesRegex(ValueError, "No intact checkpoint"):
            _resume_group(self.resume, self.pool)
        self.assertFalse(self.spec.folder.exists())

    def test_incompatible_intact_generation_cannot_be_bypassed_by_using_older_one(self):
        self.job.run(_context())
        for options in (dict(steps=2), dict(seed=17), dict(batch_size=2), dict(microbatch_size=1)):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, "configuration differs"):
                _resume_group(replace(self.resume, **options), self.pool)
        for pool in (_pool("mps"), _pool("cpu", "cpu"), _pool("cpu", host="renamed")):
            with self.subTest(pool=pool), self.assertRaisesRegex(ValueError, "topology"):
                _resume_group(self.resume, pool)

    def test_standalone_snapshot_cannot_be_relabelled_as_cluster(self):
        self.job.run(device="cpu")
        with self.assertRaisesRegex(ValueError, "cluster checkpoint topology"):
            _resume_group(self.resume, self.pool)

    def test_subset_of_multiple_devices_keeps_saved_order_and_rejects_missing_helper(self):
        self.job.run(_context())

        def pair(data):
            # Only exercise roster matching here. No accelerator is required.
            config = data["config"]
            config["topology"] = [(0, 0, "local", "mps"), (0, 1, "local", "cpu")]
            config["rank_settings"] *= 2
            data["initial_topology"] = config["topology"]
            data["rng"] *= 2
            for i, row in enumerate(data["history"]):
                row["allocations"] = [2, 1] if i % 2 == 0 else [1, 2]

        _rewrite(max(self.spec.folder.glob("*.pt")), pair)
        self.assertEqual(_resume_group(self.resume, _pool("cuda:0", "mps", "cpu")), ((1, 2), 4))
        for pool in (_pool("mps"), _pool("cpu", "mps")):
            with self.assertRaisesRegex(ValueError, "topology"):
                _resume_group(self.resume, pool)

    def test_bad_digest_and_nonfinite_snapshot_fall_back_like_the_worker(self):
        self.job.run(_context())
        older, latest = sorted(self.spec.folder.glob("*.pt"))
        saved = latest.read_bytes()
        latest.write_bytes(b"damaged")
        self.assertEqual(_resume_group(self.resume, self.pool), ((1,), 2))
        latest.write_bytes(saved)
        latest = _rewrite(latest, lambda data: data["model"]["weight"].fill_(float("nan")))
        self.assertEqual(_resume_group(self.resume, self.pool), ((1,), 2))
        actual = self.resume.run(_context()).report
        self.assertEqual(actual["resumed_from_step"], 2)
        self.assertEqual(actual["optimizer_steps"], 4)
        self.assertTrue(older.is_file() and latest.is_file())

    def test_cursor_and_history_must_agree_with_generation_name(self):
        self.job.run(_context())
        latest = max(self.spec.folder.glob("*.pt"))
        latest = _rewrite(latest, lambda data: data.update(cursor=3))
        with self.assertRaisesRegex(ValueError, "cursor"):
            _resume_group(self.resume, self.pool)

        def short_history(data):
            data.update(cursor=4)
            data["history"].pop()

        _rewrite(latest, short_history)
        with self.assertRaisesRegex(ValueError, "cursor"):
            _resume_group(self.resume, self.pool)
        with self.assertRaisesRegex(ValueError, "cursor"):
            self.resume.run(_context())
