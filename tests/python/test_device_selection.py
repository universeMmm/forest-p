"""Device choice, cache and launcher failure cases independent of local hardware."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _device_selection as selection
from forest_p._cluster_membership import ClusterMembership, ClusterRank, _check_selection
from forest_p.cluster import AutoDevices, _wait_for_training


def profile(ranks, seconds, setup=.1):
    return dict(ranks=ranks, setup_seconds=setup, step_seconds=[seconds] * 4)


class DeviceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.policy = AutoDevices(probe=Mock(), steps=100, workload="model")
        self.rows = [profile([0], .1), profile([1], .3), profile([0, 1], .08, setup=1.)]
        self.pool = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "a", "mps"),
                                             ClusterRank(1, 1, 0, "a", "cpu")))

    def test_reuse_profile_with_different_job_lengths(self):
        short = selection._score(replace(self.policy, steps=10), self.rows)
        self.assertEqual(short["selected_ranks"], [0])
        long = selection._score(self.policy, self.rows)
        self.assertEqual(long["baseline_rank"], 0)
        self.assertEqual(long["selected_ranks"], [0, 1])
        self.assertAlmostEqual(long["projected_saving_seconds"], 1.1)

    def test_noisy_or_marginal_gain_stays_on_fastest_singleton(self):
        for warm in ([.098, .098, .098], [.04, .08, .12]):
            self.rows[-1].update(setup_seconds=.1, step_seconds=[.1, *warm])
            self.assertEqual(selection._score(self.policy, self.rows)["selected_ranks"], [0])
        self.rows[1] = profile([1], .01)
        self.assertEqual(selection._score(self.policy, self.rows)["selected_ranks"], [1])

    def test_invalid_policies_are_rejected_before_launch(self):
        for change in (dict(steps=0), dict(steps=True), dict(workload=""), dict(repeats=2),
                       dict(expected_runs=0), dict(expected_runs=True), dict(probe_budget_seconds=-1),
                       dict(probe_cost_seconds=float("nan")), dict(saving_per_run_seconds=1.2),
                       dict(max_candidates=1), dict(root_costs_seconds=(None,)),
                       dict(probe=None), dict(min_gain=float("nan")), dict(max_probe_fraction=0),
                       dict(max_age_seconds=float("inf")), dict(inline_single="yes"), dict(root_node=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.policy, **change)

    def test_preflight_is_independent_of_the_measurement_winner(self):
        policy = replace(self.policy, steps=320, repeats=5, cache_dir="cache")
        self.assertEqual(selection._probe_plan(policy, 3)["skip_reason"], "insufficient_amortization")
        self.assertIsNone(selection._probe_plan(replace(policy, expected_runs=2), 3)["skip_reason"])
        policy = replace(policy, probe_cost_seconds=6., saving_per_run_seconds=1.2)
        self.assertEqual(selection._probe_plan(replace(policy, expected_runs=5), 3)["skip_reason"],
                         "estimated_cost_exceeds_savings")
        self.assertIsNone(selection._probe_plan(replace(policy, expected_runs=6), 3)["skip_reason"])
        uncached = replace(policy, cache_dir=None, expected_runs=6)
        plan = selection._probe_plan(uncached, 3)
        self.assertEqual((plan["effective_runs"], plan["skip_reason"]), (1, "estimated_cost_exceeds_savings"))
        self.assertIsNone(selection._probe_plan(replace(uncached, max_probe_fraction=None), 3)["skip_reason"])
        uncached = replace(uncached, probe_cost_seconds=None, saving_per_run_seconds=None)
        self.assertEqual(selection._probe_plan(uncached, 3)["skip_reason"], "insufficient_amortization")
        for budget in (0., 5.9):
            forced = replace(policy, max_probe_fraction=None, probe_budget_seconds=budget)
            self.assertEqual(selection._probe_plan(forced, 3)["skip_reason"], "seconds_budget_exceeded")

    def test_pinned_mac_can_add_just_one_remote_cpu(self):
        pool = ClusterMembership(3, 0, (*self.pool.ranks, ClusterRank(2, 0, 1, "b", "cuda:0"),
                                        ClusterRank(3, 1, 1, "b", "cpu"), ClusterRank(4, 0, 2, "c", "cpu")))
        policy = replace(self.policy, root_node=0)
        groups, default, pruned = selection._shortlist(pool, policy)
        self.assertIn((0, 4), groups)
        self.assertIn((0, 2), groups)
        self.assertNotIn((2,), groups)
        self.assertEqual((default, pruned), ((0,), 0))
        small, _, removed = selection._shortlist(pool, replace(policy, max_candidates=3))
        self.assertEqual(small, [(0,), (1,), (0, 1)])
        self.assertEqual(removed, len(groups) - 3)
        with self.assertRaisesRegex(ValueError, "single devices"):
            selection._shortlist(pool, replace(self.policy, max_candidates=2))

    def test_external_data_cost_can_reverse_the_fastest_root(self):
        pool = ClusterMembership(2, 0, (*self.pool.ranks, ClusterRank(2, 0, 1, "b", "cuda:0")))
        rows = [profile([0], .1), profile([2], .05)]
        self.assertEqual(selection._score(self.policy, rows, pool)["selected_ranks"], [2])
        policy = replace(self.policy, root_costs_seconds=(0., 6.))
        self.assertEqual(selection._score(policy, rows, pool)["selected_ranks"], [0])

    def test_link_reference_is_stable_until_a_material_change(self):
        def observation(seconds):
            return dict(schema=1, method="store_round_trip", num_nodes=2, payload_bytes=65536, rounds=3,
                        peers=[dict(node_rank=1, latency_seconds=seconds, upload_seconds=.02, download_seconds=.03)])

        with tempfile.TemporaryDirectory() as tmp:
            policy = replace(self.policy, history_dir=tmp)
            first, reason = selection._link_version(policy, "test", observation(.01))
            self.assertEqual(reason, "new")
            self.assertEqual(selection._link_version(policy, "test", observation(.012)), (first, "stable"))
            second, reason = selection._link_version(policy, "test", observation(.021))
            self.assertNotEqual(first, second)
            self.assertEqual(reason, "changed")

    def test_observed_manual_runs_can_inform_next_job_and_drift_invalidates(self):
        store = {}
        def set_value(key, value):
            store[key] = value.encode() if isinstance(value, str) else value

        scope = SimpleNamespace(set=set_value, get=store.__getitem__)
        torch = SimpleNamespace(get_num_threads=lambda: 3, version=SimpleNamespace(git_version="x"))
        now = [0.]
        def run(policy, seconds):
            selected = selection.select(self.pool, policy, scope, self.fail, lambda keys: None, ()).selection
            selection.record_result(policy, selected, now[0] - seconds)
            return selected

        with tempfile.TemporaryDirectory() as tmp, patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}), \
                patch.object(selection.time, "perf_counter", side_effect=lambda: now[0]):
            policy = replace(self.policy, history_dir=tmp, probe_budget_seconds=0.)
            for _ in range(3):
                self.assertEqual(run(replace(policy, fixed_ranks=(0,)), 10.)["source"], "manual")
                run(replace(policy, fixed_ranks=(0, 1)), 8.)
            for _ in range(2):
                result = run(policy, 20.)
                self.assertEqual(result["source"], "history")
                self.assertEqual(result["selected_ranks"], [0, 1])
            self.assertEqual(run(policy, 10.)["history"]["reason"], "prediction_drift")
            self.assertEqual(run(replace(policy, local_workload="other"), 10.)["source"], "budget")

    def test_seconds_limit_stops_between_groups_without_publishing_partial_timings(self):
        store = {}
        def set_value(key, value):
            store[key] = value.encode() if isinstance(value, str) else value

        scope = SimpleNamespace(set=set_value, get=store.__getitem__)
        torch = SimpleNamespace(get_num_threads=lambda: 3, version=SimpleNamespace(git_version="x"))
        now = [0.]
        def run(candidate, phase):
            self.assertEqual(phase, "selection/trial/0")
            set_value(phase + "/workers/elapsed/0", "[0.1,0.2,0.3,0.4]")
            now[0] += 2.

        with tempfile.TemporaryDirectory() as tmp, patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}), \
                patch.object(selection.time, "perf_counter", side_effect=lambda: now[0]):
            policy = replace(self.policy, steps=1000, cache_dir=tmp, probe_budget_seconds=1.)
            chosen = selection.select(self.pool, policy, scope, run, lambda keys: None, ())
            self.assertEqual(chosen.selection["reason"], "seconds_budget_exhausted")
            self.assertEqual(chosen.selection["plan"]["completed_candidates"], 1)
            self.assertEqual(chosen.selection["plan"]["overrun_seconds"], 1.)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_paired_benchmark_rejects_changed_data_and_quality(self):
        from benchmarks.compare_device_selection import verify

        original = dict(fixture_identity={"initial_weights": "abc"}, source_sha256={}, workload_config={},
                        optimizer={}, seed=1, precision="float32", steps=1, batch=2, tokens=3,
                        sequence_lengths=[3], validation={"loss": 1.})
        self.assertEqual(verify(original, dict(original), .01), 0.)
        for change in (dict(fixture_identity={}), dict(seed=2), dict(tokens=4),
                       dict(validation={"loss": 1.02}), dict(validation={"loss": float("nan")})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(original, original | change, .01)

    def test_pin_data_owner_and_preserve_device_ordinal(self):
        pool = ClusterMembership(2, 1, (*self.pool.ranks, ClusterRank(2, 0, 1, "b", "cuda:2"),
                                        ClusterRank(3, 1, 1, "b", "cuda:7"), ClusterRank(4, 2, 1, "b", "cpu")))
        groups = selection._candidates(pool, 1)
        self.assertTrue(all(pool.ranks[g[0]].node_rank == 1 for g in groups))
        self.assertIn((2, 3, 0), groups)
        self.assertIn((3,), groups)
        view = selection._subset(pool, [3], {})
        self.assertEqual(view.local_ranks, (ClusterRank(0, 0, 1, "b", "cuda:7"),))
        with self.assertRaisesRegex(ValueError, "root_node"):
            selection._candidates(pool, 2)

    def test_global_policy_must_match_but_local_settings_can_differ(self):
        host = dict(selection_v1=self.policy.contract())
        other = replace(self.policy, local_workload="2 threads")
        _check_selection([host, dict(selection_v1=other.contract())])
        for mismatch in ({}, dict(selection_v1=replace(other, steps=200).contract())):
            with self.assertRaisesRegex(ValueError, "automatic device selection"):
                _check_selection([host, mismatch])

    def test_cache_is_validated_and_expired(self):
        groups = selection._candidates(self.pool, None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache" / "data.json"
            self.assertTrue(selection._write(path, self.rows))
            self.assertEqual(selection._read(path, self.policy, groups), self.rows)
            with patch.object(selection.time, "time", return_value=json.loads(path.read_text())["time"] + 3601):
                self.assertIsNone(selection._read(path, self.policy, groups))
            self.rows[0]["step_seconds"][-1] = -1.
            selection._write(path, self.rows)
            self.assertIsNone(selection._read(path, self.policy, groups))
            path.write_text("{")
            self.assertIsNone(selection._read(path, self.policy, groups))

    def test_budget_never_invokes_probe_or_caches_a_guess(self):
        store = {}
        def set_value(key, value):
            store[key] = value.encode() if isinstance(value, str) else value

        scope = SimpleNamespace(set=set_value, get=store.__getitem__)
        torch = SimpleNamespace(get_num_threads=lambda: 3, version=SimpleNamespace(git_version="x"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}):
            policy = replace(self.policy, steps=5, cache_dir=tmp)
            chosen = selection.select(self.pool, policy, scope, self.fail, lambda keys: None, ())
            self.assertEqual(chosen.selection["source"], "budget")
            self.assertEqual(chosen.selection["selected_ranks"], [0])
            self.assertIsNone(chosen.selection["baseline_rank"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_idle_launcher_detects_a_stalled_training_host(self):
        scope = Mock()
        scope.check.side_effect = lambda keys: keys == ["selection/heartbeat"]
        scope.get.return_value = b"1"
        with self.assertRaisesRegex(TimeoutError, "heartbeat on node 1"):
            _wait_for_training(scope, 1, .01, lambda: None)
