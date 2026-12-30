"""Evidence from real launch receipts can reduce probes and rebalance a pair."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _device_selection as selection
from forest_p import _selection_history as history
from forest_p import _history_partition as hints
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank


class AdaptiveTests(unittest.TestCase):
    def test_avoid_new_mps_tail_on_either_rank(self):
        for device, caps, base, proposal in (
                (["mps", "cpu"], [16, 8], [48, 16], [40, 24]),
                (["cpu", "mps:0"], [8, 16], [16, 48], [23, 41])):
            counts, outcome = hints.decide(dict(reference=base, allocations=proposal), base, caps, device)
            self.assertEqual(counts, base)
            self.assertFalse(outcome["applied"])
            self.assertEqual(outcome["reason"], "new_mps_tail")
        hint = dict(reference=[96, 32], allocations=[80, 48])
        self.assertTrue(hints.decide(hint, [96, 32], [16, 8], ["mps", "cpu"])[1]["applied"])

    def test_reject_failed_direction_even_when_size_changes(self):
        a = dict(allocations=[48, 16], times_s=[.18, .02])
        b = dict(reference=[48, 16], allocations=[41, 23], times_s=[.2, .04])
        c = dict(b, allocations=[40, 24])
        self.assertEqual(history._partition([a, a, a, b, c], .05)["reason"], "partition_not_faster")
        for other in (dict(b, allocations=[49, 15]), dict(b, times_s=[.22, 0])):
            self.assertEqual(history._partition([a, a, a, other, c], .05)["allocations"], [40, 24])

    def test_named_devices_are_selected_by_node_without_reordering_cuda_ordinals(self):
        roster = (ClusterRank(0, 0, 0, "A", "mps"), ClusterRank(1, 1, 0, "A", "cpu"),
                  ClusterRank(2, 0, 1, "B", "cuda:0"), ClusterRank(3, 1, 1, "B", "cuda:2"),
                  ClusterRank(4, 2, 1, "B", "cpu"))
        pool = ClusterMembership(2, 0, roster)
        policy = AutoDevices(None, steps=3, workload="manual", fixed_devices=("cpu", "cuda:2"))
        self.assertEqual(policy.contract()["fixed_devices"], ["cpu", "cuda:2"])
        self.assertEqual(selection._named_group(pool, policy.fixed_devices, None), (1, 3))
        self.assertEqual(selection._named_group(pool, policy.fixed_devices, 1), (3, 1))
        for value in ((), ("cpu", "cuda"), ("mps", "cuda:01"), "mps", (1,)):
            with self.assertRaises(ValueError):
                replace(policy, fixed_devices=value)
        with self.assertRaises(ValueError):
            replace(policy, fixed_ranks=(0,))
        for devices in (("mps",), ("mps", "cuda:1")):
            with self.assertRaises(ValueError):
                selection._named_group(pool, devices, None)
        extra = replace(pool, ranks=(*roster, ClusterRank(5, 3, 1, "B", "cpu")))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            selection._named_group(extra, ("cpu", "cpu"), None)

    def test_no_hint_without_explicit_history(self):
        policy = AutoDevices(Mock(), steps=128, workload="test")
        for value in (True, 1, "yes"):
            with self.assertRaises(ValueError):
                replace(policy, reuse_first_batch=value)
        self.assertFalse(policy.contract()["reuse_first_batch"])

    def test_timing_variation_and_transfer_cap(self):
        a = dict(allocations=[48, 16], times_s=[.18, .02])
        b = dict(allocations=[48, 16], times_s=[.02, .18])
        self.assertEqual(history._partition([a, a], .05)["reason"], "insufficient_batches")
        self.assertEqual(history._partition([a, a, b], .05)["reason"], "unstable_bottleneck")
        self.assertEqual(history._partition([a, a, a], .05)["allocations"], [40, 24])
        self.assertEqual(history._partition([b, b, b], .05)["allocations"], [56, 8])
        for t in ([0., .12], [.11, .11], [.12, .119]):
            self.assertNotIn("allocations", history._partition([dict(a, times_s=t)] * 3, .05))
        self.assertNotIn("allocations", history._partition([a, a, dict(a, allocations=[32, 32])], .05))


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class IntegratedPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.pool = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "mps"), ClusterRank(1, 1, 0, "A", "cpu")))
        self.policy = AutoDevices(Mock(), steps=128, workload="model-v1", history_dir=self.path, repeats=5)
        self.clock = 0.
        self.trials = 0

    def choose(self, **changes):
        values = {}
        def put(key, value):
            values[key] = value.encode() if isinstance(value, str) else value
        def probe(candidate, phase):
            self.trials += 1
            step = {(0,): .10, (1,): .21, (0, 1): .099}[tuple(candidate.selection["selected_ranks"])]
            for rank in range(candidate.world_size):
                put(f"{phase}/workers/elapsed/{rank}", json.dumps([step] * 6))
            self.clock += 2.
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        policy = replace(self.policy, **changes)
        with patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}), \
                patch.object(selection.time, "perf_counter", side_effect=lambda: self.clock):
            picked = selection.select(self.pool, policy, SimpleNamespace(set=put, get=values.__getitem__),
                                      probe, lambda _: None, ()).selection
        json.dumps(picked, allow_nan=False)
        return picked

    def finish(self, selection_info, **kwargs):
        with patch.object(selection.time, "perf_counter", return_value=14.):
            selection.record_result(self.policy, selection_info, 0., **kwargs)

    def test_measured_cost_veto_cannot_override_explicit_settings_or_leak_across_environments(self):
        for _ in range(2):
            sample = self.choose(max_probe_fraction=None)
            self.assertEqual(sample["source"], "measured")
            self.finish(sample)
        self.assertEqual(self.trials, 6)
        learned = self.choose(steps=512)
        self.assertEqual((learned["source"], learned["reason"]), ("budget", "estimated_cost_exceeds_savings"))
        self.assertEqual((learned["plan"]["cost_source"], learned["plan"]["cost_prior"]["runs"]), ("history", 2))
        self.assertEqual(self.trials, 6)
        self.assertEqual(self.choose(steps=512, probe_budget_seconds=0.)["reason"], "seconds_budget_exceeded")
        self.assertEqual(self.choose(steps=512, max_probe_fraction=None)["source"], "measured")
        self.assertEqual(self.choose(steps=512, probe_cost_seconds=2., saving_per_run_seconds=3.)["source"], "measured")
        self.assertEqual(self.choose(steps=512, local_workload="wifi")["source"], "measured")
        self.assertEqual(self.choose(steps=512, fixed_ranks=(0, 1))["source"], "manual")
        self.assertEqual(self.choose(steps=512, cache_dir=self.path / "new")["source"], "budget")
        cold = self.choose(steps=512, cache_dir=self.path / "calibrate", max_probe_fraction=None)
        self.assertTrue(cold["cache_written"])
        self.assertEqual(self.choose(steps=512, cache_dir=self.path / "calibrate")["source"], "cache")
        self.finish(sample, error=TimeoutError())
        self.assertEqual(self.choose(steps=512)["source"], "measured")

    def test_first_partition_abstains_after_two_unsuccessful_attempts(self):
        pair = dict(fixed_ranks=(0, 1))
        enabled = dict(pair, reuse_first_batch=True)
        for t in (.120, .119, .121):
            row = self.choose(**enabled)
            self.assertNotIn("partition_hint", row)
            self.finish(row, first_batch=dict(allocations=[48, 16], times_s=[t, .06]))
        self.assertNotIn("partition_hint", self.choose(**pair))
        for _ in range(2):
            row = self.choose(**enabled)
            hint = row["partition_hint"]
            self.assertEqual(hint, dict(ranks=[0, 1], reference=[48, 16], allocations=[40, 24], runs=3))
            self.finish(row, first_batch=dict(allocations=hint["allocations"], times_s=[.135, .095],
                                              partition_applied=True))
        result = self.choose(**enabled)
        self.assertEqual(result["partition_reason"], "partition_not_faster")
        self.assertNotIn("partition_hint", result)
        self.assertEqual(result["history"]["observations"][0]["runs"], 3)
        self.finish(result, error=RuntimeError())
        self.assertEqual(self.choose(**enabled)["partition_reason"], "recent_failure")

    def test_rejected_hint_matching_actual_counts_does_not_become_feedback(self):
        options = dict(fixed_ranks=(0, 1), reuse_first_batch=True)
        for _ in range(3):
            self.finish(self.choose(**options), first_batch=dict(allocations=[48, 16], times_s=[.12, .06]))
        row = self.choose(**options)
        self.finish(row, first_batch=dict(allocations=row["partition_hint"]["allocations"],
                                          times_s=[.13, .12], partition_applied=False))
        updated = self.choose(**options)
        self.assertNotIn("partition_hint", updated)
        self.assertEqual(updated["partition_reason"], "incompatible_batches")
