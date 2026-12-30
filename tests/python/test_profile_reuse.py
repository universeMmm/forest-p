"""Reproject raw probe observations without replaying the user's workload."""

from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _device_selection as selection
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank


ROOT = Path(__file__).resolve().parents[2]
POOL = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "mps"), ClusterRank(1, 1, 0, "A", "cpu")))


def raw(row):
    return dict(candidates=[{k: p[k] for k in ("ranks", "setup_seconds", "step_seconds")}
                            for p in row["candidates"]])


def trial(mps=.10, cpu=.23, pair=.09, deviation=0.):
    rows = []
    for ranks, t in (([0], mps), ([1], cpu), ([0, 1], pair)):
        rows.append(dict(ranks=ranks, step_seconds=[t, t - deviation, t, t + deviation],
                         setup_seconds=.1 if len(ranks) == 1 else 1.9))
    return 128, dict(candidates=rows)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.policy = AutoDevices(Mock(), steps=512, workload="test", history_dir="unused", reuse_calibrations=True)

    def score(self, trials, steps=512, observations=(), **kwargs):
        policy = replace(self.policy, steps=steps, **kwargs)
        return selection._rescore_profiles(policy, POOL, trials, observations)

    def test_opt_in_requires_history_and_is_part_of_launcher_contract(self):
        for changes in (dict(history_dir=None), dict(reuse_calibrations=1), dict(reuse_calibrations="yes")):
            with self.assertRaisesRegex(ValueError, "reuse_calibrations"):
                replace(self.policy, **changes)
        self.assertTrue(self.policy.contract()["reuse_calibrations"])
        self.assertFalse(AutoDevices(Mock(), steps=512, workload="test").contract()["reuse_calibrations"])

    def test_prior_128_step_calibrations_can_choose_a_different_group_at_512_steps(self):
        data = json.loads((ROOT / "benchmarks/adaptive-m5.json").read_bytes())
        cases = data["decoder"]["probe_cost"]["cases"][:2]
        trials = [(c["steps"], raw(c["runs"]["collect"])) for c in cases]
        for steps, ranks in ((128, [0]), (320, [0]), (512, [0, 1])):
            result, report = self.score(trials, steps, repeats=5)
            self.assertEqual(report["reason"], "accepted")
            self.assertEqual(report["source_steps"], [128, 128])
            self.assertEqual(result["selected_ranks"], ranks)
        self.assertAlmostEqual(result["projected_saving_seconds"], 2.673536, places=5)
        self.assertLess(report["required_saving_seconds"], result["projected_saving_seconds"])

    def test_prior_320_step_calibrations_cannot_decide_on_split_vote_or_noise(self):
        data = json.loads((ROOT / "benchmarks/selection-320-m5.json").read_bytes())
        trials = [(320, raw(c["selection"])) for c in data["experiments"]]
        for steps, why in ((320, "profile_disagreement"), (512, "uncertain_profile_gain")):
            result, report = self.score(trials, steps, repeats=5)
            self.assertIsNone(result)
            self.assertEqual(report["reason"], why)

    def test_reject_drift_and_unstable_single_device_ranking(self):
        for cases, reason in (([trial()], "insufficient_profiles"),
                              ([trial(), trial(cpu=.09)], "profile_disagreement"),
                              ([trial(), trial(mps=.13)], "projection_drift"),
                              ([trial(), trial(pair=.06)], "projection_drift")):
            result, evidence = self.score(cases)
            self.assertIsNone(result)
            self.assertEqual(evidence["reason"], reason)

    def test_two_noisy_votes_do_not_switch_to_marginally_faster_cpu(self):
        trials = [trial(.101, .10, .12, .04), trial(.102, .101, .12, .04)]
        result, evidence = self.score(trials, steps=100, min_gain=0.)
        self.assertIsNone(result)
        self.assertEqual(evidence["trial_winners"], [[1], [1]])
        self.assertEqual(evidence["reason"], "uncertain_single_gain")
        self.assertGreater(evidence["required_single_saving_seconds"], 7.)
        stable, _ = self.score([trial(cpu=.06)] * 2)
        self.assertEqual(stable["selected_ranks"], [1])

    def test_reapply_current_threshold_and_data_transfer_cost(self):
        trials = [trial()] * 2
        self.assertEqual(self.score(trials, min_gain=.15)[0]["selected_ranks"], [0])
        result, _ = self.score(trials, root_costs_seconds=(100.,))
        self.assertEqual(result["selected_ranks"], [0])
        self.assertAlmostEqual(result["candidates"][0]["projected_seconds"], 151.3)
        other = replace(POOL, num_nodes=2, ranks=(POOL.ranks[0], replace(POOL.ranks[1], node_rank=1)))
        policy = replace(self.policy, root_costs_seconds=(0., 200.))
        result, _ = selection._rescore_profiles(policy, other, [trial(cpu=.06)] * 2, [])
        self.assertEqual(result["selected_ranks"], [0, 1])
        self.assertEqual(result["candidates"][1]["root_cost_seconds"], 200.)

    def test_same_budget_contrary_training_samples_can_veto_but_not_elect(self):
        observed = [dict(ranks=[0], median_seconds=42., runs=1),
                    dict(ranks=[0, 1], median_seconds=51., runs=1)]
        result, evidence = self.score([trial()] * 2, observations=observed)
        self.assertIsNone(result)
        self.assertEqual(evidence["reason"], "contrary_training_times")
        self.assertEqual(self.score([trial()] * 2, observations=observed[:1])[1]["reason"], "accepted")

    def test_helper_environment_contributes_even_if_only_coordinator_has_a_cache(self):
        pool = replace(POOL, num_nodes=2, node_rank=1, ranks=(
            POOL.ranks[0], ClusterRank(1, 0, 1, "B", "cuda:0"), ClusterRank(2, 1, 1, "B", "cpu")))
        policy = AutoDevices(Mock(), steps=512, workload="test")
        self.assertEqual(policy.contract(), replace(policy, cache_dir="coordinator").contract())
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        signatures = []
        for visible in ("0", "1", "0"):
            values = {"selection/mode": b"cache", "selection/decision": b'{"selected_ranks":[0]}'}
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}), \
                    patch.object(selection, "require_torch", return_value=torch), \
                    patch.object(selection, "detect_environment", return_value={}):
                selection.select(pool, policy, SimpleNamespace(set=values.__setitem__, get=values.__getitem__),
                                 self.fail, lambda keys: None, ())
            signatures.append(values["selection/host/1"])
        self.assertEqual(signatures[0], signatures[2])
        self.assertNotEqual(signatures[0], signatures[1])

    def test_agreement_contract_is_explicit_and_storage_is_local_to_coordinator(self):
        regular = AutoDevices(Mock(), steps=512, workload="test")
        for flag in (None, 0, 1, "true"):
            with self.assertRaisesRegex(ValueError, "require_calibration_agreement"):
                replace(regular, require_calibration_agreement=flag)
        helper = replace(regular, require_calibration_agreement=True)
        owner = replace(helper, cache_dir="cache", history_dir="history")
        self.assertNotIn("require_calibration_agreement", regular.contract())
        self.assertEqual(owner.contract(), helper.contract())
        self.assertTrue(owner.contract()["require_calibration_agreement"])
        self.assertNotIn("history", str(owner.contract()))


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ProfileLauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.policy = AutoDevices(Mock(), steps=512, workload="private-tag", history_dir=self.folder,
                                  reuse_calibrations=True, probe_budget_seconds=0.)
        self.trials = 0

    def choose(self, **changes):
        values = {}
        now = 0.
        def put(key, value):
            values[key] = value.encode() if isinstance(value, str) else value
        def probe(candidate, phase):
            nonlocal now
            self.trials += 1
            ranks = candidate.selection["selected_ranks"]
            data = next(p for p in trial()[1]["candidates"] if p["ranks"] == ranks)
            for i in range(len(ranks)):
                put(f"{phase}/workers/elapsed/{i}", json.dumps(data["step_seconds"]))
            now += data["setup_seconds"] + sum(data["step_seconds"])
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        policy = replace(self.policy, **changes)
        with patch.object(selection, "require_torch", return_value=torch), \
                patch.object(selection, "detect_environment", return_value={}), \
                patch.object(selection.time, "perf_counter", side_effect=lambda: now):
            result = selection.select(POOL, policy, SimpleNamespace(set=put, get=values.__getitem__),
                                      probe, lambda _: None, ()).selection
        self.assertNotIn("private-tag", json.dumps(result, allow_nan=False))
        return result

    def record(self, row, elapsed, **kwargs):
        with patch.object(selection.time, "perf_counter", return_value=elapsed):
            selection.record_result(replace(self.policy, steps=row["steps"]), row, 0., **kwargs)

    def collect(self, **changes):
        row = self.choose(steps=128, max_probe_fraction=None, probe_budget_seconds=None, **changes)
        self.assertEqual((row["source"], row["selected_ranks"]), ("measured", [0]))
        self.record(row, 13.)

    def test_reuse_does_not_trigger_probes_write_cache_or_count_itself(self):
        self.assertEqual(self.choose()["source"], "budget")
        self.collect()
        self.assertEqual(self.choose()["plan"]["profile_reuse"]["reason"], "insufficient_profiles")
        self.collect()
        self.assertEqual(self.choose(reuse_calibrations=False)["source"], "budget")
        cache = self.folder / "empty"
        for _ in range(4):
            selected = self.choose(cache_dir=cache)
            self.assertEqual((selected["source"], selected["action"], selected["selected_ranks"]),
                             ("profiles", "reuse", [0, 1]))
            self.assertEqual(selected["history"]["observations"], [])
            self.assertEqual(selected["plan"]["profile_reuse"]["runs"], 2)
            self.assertEqual(selected["plan"]["completed_candidates"], 0)
            self.assertFalse(selected["cache_written"])
            self.record(selected, 48.)
        self.assertFalse(cache.exists())
        self.assertEqual(self.choose(steps=128)["selected_ranks"], [0])
        self.assertEqual(self.trials, 6)

    def test_precedence_and_explicit_cost(self):
        cache = self.folder / "cache"
        self.collect()
        self.collect(cache_dir=cache)
        self.assertEqual(self.choose(cache_dir=cache)["source"], "cache")
        self.assertEqual(self.choose(fixed_ranks=(1,), cache_dir=cache)["source"], "manual")
        for opts in (dict(max_probe_fraction=None), dict(probe_cost_seconds=1.)):
            row = self.choose(**opts)
            self.assertEqual(row["source"], "budget")
            self.assertEqual(row["plan"]["profile_reuse"]["reason"], "explicit_probe_policy")
            self.assertEqual(self.choose(probe_budget_seconds=None, **opts)["source"], "measured")
        for _ in range(3):
            self.record(self.choose(fixed_ranks=(0,)), 40.)
            self.record(self.choose(fixed_ranks=(0, 1)), 53.)
        row = self.choose(cache_dir=cache)
        self.assertEqual((row["source"], row["selected_ranks"]), ("history", [0]))

    def strict(self, **changes):
        settings = dict(cache_dir=self.folder / "cache", require_calibration_agreement=True,
                        reuse_calibrations=False)
        return self.choose(**dict(settings, **changes))

    def test_strict_rejects_an_unconfigured_coordinator(self):
        with self.assertRaisesRegex(ValueError, "requires history_dir on node 0"):
            self.strict(history_dir=None)

    def test_strict_and_ordinary_profiles_expire_together_despite_fresh_cache(self):
        with patch.object(selection.time, "time", return_value=1000.):
            self.collect()
            self.collect(cache_dir=self.folder / "cache")
            # Both commits are new, but calibration preceded 13 s of training.
            for choose in (self.choose, self.strict):
                self.assertEqual(choose(max_age_seconds=13.)["source"], "profiles")
                expired = choose(max_age_seconds=12.99)
                self.assertEqual(expired["source"], "budget")
                self.assertEqual(expired["plan"]["profile_reuse"]["reason"], "insufficient_profiles")
            self.assertEqual(self.strict(max_age_seconds=12.99)["plan"]["profile_reuse"]["cache_status"],
                             "unverified")
            self.assertEqual(self.trials, 6)

    def test_replay_dev17_conflict_with_a_real_cache_copy_and_history(self):
        # Replay timings only. Never use another device's evidence in a live job.
        from forest_p import _selection_history as storage

        data = json.loads((ROOT / "benchmarks/cpu-switch-m5.json").read_bytes())
        with patch.object(selection, "_read", return_value=None) as lookup:
            key = self.strict(repeats=5, steps=768)["history_key"]
        path = lookup.call_args.args[0]
        for index, case in enumerate(data["cases"][:2]):
            self.assertEqual(case["seed"], 53801 + index)
            row = case["runs"]["collect"]
            decision = row["device_selection"]
            profile = raw(decision)
            self.assertTrue(storage.record(self.folder, key, 128, decision["selected_ranks"],
                                           source="measured", elapsed_seconds=row["training_s"],
                                           calibration=dict(profile, seconds=row["selection_s"])))
        cache = self.folder / "cache"
        self.assertTrue(selection._write(path, profile["candidates"], cpu_clear=True))
        old = self.choose(cache_dir=cache, repeats=5, steps=768)
        new = self.strict(repeats=5, steps=768)
        self.assertEqual((old["source"], old["selected_ranks"]), ("cache", [0, 1]))
        self.assertEqual((new["source"], new["selected_ranks"]), ("budget", [0]))
        self.assertEqual(new["plan"]["profile_reuse"]["reason"], "profile_disagreement")

    def test_replay_agreeing_calibrations_preserves_both_single_and_joint_recommendations(self):
        from forest_p import _selection_history as storage

        archive = json.loads((ROOT / "benchmarks/adaptive-m5.json").read_bytes())
        with patch.object(selection, "_read", return_value=None) as lookup:
            key = self.strict(repeats=5)["history_key"]
        path = lookup.call_args.args[0]
        for case in archive["decoder"]["probe_cost"]["cases"][:2]:
            row = case["runs"]["collect"]
            self.assertEqual(row["devices"], ["mps"])
            profile = raw(row)
            self.assertTrue(storage.record(self.folder, key, case["steps"], [0], source="measured",
                                           elapsed_seconds=row["training_s"],
                                           calibration=dict(profile, seconds=row["selection_s"])))
        self.assertTrue(selection._write(path, profile["candidates"]))
        for steps, expected in ((320, [0]), (512, [0, 1])):
            result = self.strict(repeats=5, steps=steps)
            self.assertEqual((result["source"], result["selected_ranks"]), ("profiles", expected))
            evidence = result["plan"]["profile_reuse"]
            self.assertEqual(evidence["cache_status"], "matched")
            self.assertEqual(evidence["trial_winners"], [expected, expected])
            self.assertEqual(evidence["reason"], "accepted")
        self.assertEqual(self.trials, 0)

    def test_cache_and_its_single_completed_run_are_one_measurement(self):
        cache = self.folder / "cache"
        self.collect(cache_dir=cache)
        self.assertEqual(self.choose(cache_dir=cache)["source"], "cache")
        guarded = self.strict()
        self.assertEqual(guarded["source"], "budget")
        self.assertEqual(guarded["plan"]["profile_reuse"]["reason"], "insufficient_profiles")
        self.assertEqual(guarded["plan"]["completed_candidates"], 0)
        self.collect()
        for reuse in (False, True):
            row = self.strict(reuse_calibrations=reuse)
            self.assertEqual((row["source"], row["selected_ranks"]), ("profiles", [0, 1]))
            info = row["plan"]["profile_reuse"]
            self.assertEqual((info["runs"], info["cache_status"]), (2, "matched"))
            self.assertEqual(info["cache_selected_ranks"], [0, 1])
            self.assertEqual(info["cache_baseline_rank"], 0)
            self.assertFalse(row["cache_written"])
            self.assertEqual(row["history"]["observations"], [])
            self.record(row, 48.)
        self.assertEqual(self.trials, 6)
        self.assertEqual(self.strict(cache_dir=None)["plan"]["profile_reuse"]["cache_status"], "miss")

    def test_disagreement_vetoes_a_valid_joint_cache_even_with_both_flags(self):
        with patch(__name__ + ".trial", return_value=trial(pair=.105)):
            self.collect()
        cache = self.folder / "cache"
        self.collect(cache_dir=cache)
        for reuse in (False, True):
            candidate = self.choose(cache_dir=cache, reuse_calibrations=reuse)
            self.assertEqual((candidate["source"], candidate["selected_ranks"]), ("cache", [0, 1]))
            guarded = self.strict(reuse_calibrations=reuse)
            self.assertEqual((guarded["source"], guarded["selected_ranks"]), ("budget", [0]))
            info = guarded["plan"]["profile_reuse"]
            self.assertEqual(info["reason"], "profile_disagreement")
            self.assertEqual(info["trial_winners"], [[0], [0, 1]])
            self.assertEqual(info["cache_status"], "matched")
        self.assertEqual(self.trials, 6)

    def test_unrelated_cache_with_same_winner_is_not_confirmation(self):
        self.collect()
        cache = self.folder / "cache"
        self.collect(cache_dir=cache)
        path, = cache.glob("*.json")
        data = json.loads(path.read_bytes())
        data["profiles"][0]["setup_seconds"] += .001
        path.write_text(json.dumps(data))
        self.assertEqual(self.choose(cache_dir=cache)["selected_ranks"], [0, 1])
        guarded = self.strict()
        self.assertEqual(guarded["source"], "budget")
        info = guarded["plan"]["profile_reuse"]
        self.assertEqual((info["reason"], info["cache_status"]), ("cache_not_in_history", "unverified"))
        self.assertEqual(json.loads(path.read_bytes()), data)

    def test_strict_path_respects_manual_load_independent_training_and_estimates(self):
        self.collect()
        self.collect(cache_dir=self.folder / "cache")
        self.assertEqual(self.strict(fixed_ranks=(1,))["source"], "manual")
        for settings in (dict(max_probe_fraction=None), dict(probe_cost_seconds=.005)):
            row = self.strict(**settings)
            self.assertEqual((row["source"], row["plan"]["profile_reuse"]["reason"]),
                             ("budget", "explicit_probe_policy"))
        for _ in range(3):
            self.record(self.choose(fixed_ranks=(0,)), 40.)
            self.record(self.choose(fixed_ranks=(0, 1)), 56.)
        winner = self.strict()
        self.assertEqual((winner["source"], winner["selected_ranks"]), ("history", [0]))
        self.assertEqual(self.trials, 6)

    def test_underrepresented_cached_combination_cannot_win_by_veto(self):
        self.collect(cache_dir=self.folder / "cache")
        for _ in range(3):
            self.record(self.choose(fixed_ranks=(0,)), 50.)
            self.record(self.choose(fixed_ranks=(1,)), 40.)
        self.assertEqual(self.strict(cache_dir=None)["selected_ranks"], [1])
        report = self.strict()
        self.assertEqual(report["history"]["reason"], "insufficient_cached_winner_history")
        self.assertEqual((report["source"], report["selected_ranks"]), ("budget", [0]))
        self.assertEqual(report["plan"]["profile_reuse"]["cache_selected_ranks"], [0, 1])

    def test_strict_path_isolates_expired_or_incompatible_evidence(self):
        self.collect()
        self.collect(cache_dir=self.folder / "cache")
        for change in (dict(root_costs_seconds=(.5,)), dict(repeats=5), dict(workload="other"),
                       dict(local_workload="changed"), dict(max_age_seconds=1.e-8)):
            row = self.strict(**change)
            self.assertEqual(row["source"], "budget")
            self.assertEqual(row["plan"]["profile_reuse"]["reason"], "insufficient_profiles")
            self.assertFalse(row["cache_written"])
        self.assertEqual(self.strict()["source"], "profiles")

    def test_rejection_honors_budget_and_does_not_count_future_unconfirmed_savings(self):
        self.collect(cache_dir=self.folder / "cache")
        row = self.strict(expected_runs=12, steps=5, probe_budget_seconds=None)
        self.assertEqual((row["source"], row["plan"]["effective_runs"]), ("budget", 1))
        row = self.strict(probe_budget_seconds=None)
        self.assertEqual((row["source"], row["plan"]["completed_candidates"]), ("measured", 3))
        self.assertTrue(row["cache_written"])
        self.assertEqual(self.strict()["source"], "budget")  # No completed training yet.
        self.record(row, 48.)
        self.assertEqual(self.strict()["source"], "profiles")

    def test_same_budget_partial_evidence_and_profile_failures_veto_agreement(self):
        self.collect()
        self.collect(cache_dir=self.folder / "cache")
        for _ in range(3):
            self.record(self.choose(fixed_ranks=(0,)), 43.)
        for elapsed in (59., 60.):
            row = self.strict()
            self.assertEqual(row["source"], "profiles")
            self.record(row, elapsed)
        veto = self.strict()
        self.assertEqual(veto["source"], "budget")
        self.assertEqual(veto["plan"]["profile_reuse"]["reason"], "contrary_training_times")
        self.record(veto, 1., error=TimeoutError())
        self.assertEqual(self.strict()["plan"]["profile_reuse"]["reason"], "recent_failure")
        self.assertEqual(self.strict(steps=511)["source"], "budget")
        self.collect()
        self.assertEqual(self.strict(steps=511)["source"], "budget")
        self.collect()
        self.assertEqual(self.strict(steps=511)["source"], "profiles")

    def test_strict_confirmation_uses_one_snapshot_and_refuses_unavailable_storage(self):
        import sqlite3
        from forest_p import _selection_history as storage

        self.collect()
        self.collect(cache_dir=self.folder / "cache")
        with patch.object(storage, "_connect", wraps=storage._connect) as connect:
            self.assertEqual(self.strict()["source"], "profiles")
            self.assertEqual(connect.call_count, 1)
        for guard in (patch.dict("sys.modules", {"sqlite3": None}),
                      patch.object(storage, "_connect", side_effect=sqlite3.OperationalError("db locked"))):
            with guard:
                row = self.strict()
                self.assertEqual(row["source"], "budget")
                self.assertEqual(row["plan"]["profile_reuse"]["reason"], "history_unavailable")
        with patch.object(storage.time, "time", return_value=1.):
            row = self.strict()
            self.assertEqual(row["source"], "budget")
            self.assertEqual(row["plan"]["profile_reuse"]["reason"], "history_clock_rollback")
        self.assertEqual(self.trials, 6)

    def test_environment_change_isolates_existing_cache_and_calibrations(self):
        cache = self.folder / "cache"
        self.collect()
        self.collect(cache_dir=cache)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "12345"}):
            self.assertEqual(self.choose(cache_dir=cache)["source"], "budget")
        for settings in (dict(local_workload="wireless"), dict(workload="other"), dict(inline_single=True),
                         dict(root_costs_seconds=(1.,)), dict(max_candidates=2), dict(repeats=5)):
            self.assertEqual(self.choose(**settings)["source"], "budget")
        self.assertEqual(self.choose()["source"], "profiles")

    def test_invalidate_profile_estimates_after_drift_or_recent_failure(self):
        self.collect()
        self.collect()
        for _ in range(2):
            row = self.choose()
            self.assertEqual(row["source"], "profiles")
            self.record(row, 90.)
        self.assertEqual(self.choose()["plan"]["profile_reuse"]["reason"], "prediction_drift")
        self.record(row, 1., error=TimeoutError())
        self.assertEqual(self.choose()["plan"]["profile_reuse"]["reason"], "recent_failure")
        self.assertEqual(self.choose()["source"], "budget")

    def test_applied_partition_feedback_can_veto_but_cannot_become_a_control(self):
        self.collect()
        self.collect()
        for _ in range(3):
            control = self.choose(fixed_ranks=(0, 1))
            self.record(control, 48., first_batch=dict(allocations=[16, 16], times_s=[.4, 1.]))
        for applied in (False, True, True):
            row = self.choose(reuse_first_batch=True)
            self.assertEqual(row["source"], "profiles")
            self.assertEqual(row["partition_hint"]["allocations"], [20, 12])
            self.record(row, 48., first_batch=dict(allocations=[20, 12], times_s=[1.1, 1.2],
                                                   partition_applied=applied))
        row = self.choose(reuse_first_batch=True)
        self.assertNotIn("partition_hint", row)
        self.assertEqual(row["partition_reason"], "partition_not_faster")
        self.assertEqual(row["history"]["observations"][0]["runs"], 3)
        self.assertEqual(row["plan"]["profile_reuse"]["runs"], 2)

    def test_missing_optional_storage_leaves_zero_budget_safe(self):
        self.collect()
        self.collect()
        with patch.dict("sys.modules", {"sqlite3": None}):
            row = self.choose()
            self.assertEqual(row["source"], "budget")
            self.assertTrue(row["history"]["invalidate"])
            self.assertEqual(row["history"]["reason"], "history_unavailable")
            self.assertEqual(row["plan"]["profile_reuse"]["reason"], "history_unavailable")
            self.assertEqual(self.trials, 6)
        # Losing the SQLite module doesn't erase the independent measurements.
        self.assertEqual(self.choose()["source"], "profiles")
        self.assertEqual(self.trials, 6)

    def test_repeated_subthreshold_misses_can_veto_their_own_group_only(self):
        self.collect()
        self.collect()
        for _ in range(3):
            self.record(self.choose(fixed_ranks=(0,)), 43.)
        for elapsed in (60., 44., 59., 60.):
            row = self.choose()
            self.assertEqual(row["source"], "profiles")
            self.record(row, elapsed)
        veto = self.choose()
        self.assertEqual(veto["source"], "budget")
        self.assertEqual(veto["plan"]["profile_reuse"]["reason"], "contrary_training_times")
        self.assertEqual(veto["plan"]["profile_reuse"]["feedback"]["last_seconds"], [59., 60.])
        self.assertEqual(len(veto["history"]["observations"]), 1)
        self.assertIsNone(veto["history"]["recommended_ranks"])
        # A different projected winner isn't vetoed. Recalibration at this
        # budget also starts a new window for the previous group.
        self.assertEqual(self.choose(min_gain=.12)["source"], "profiles")
        self.assertEqual(self.choose(fixed_ranks=(0, 1))["source"], "manual")
        self.record(self.choose(max_probe_fraction=None, probe_budget_seconds=None), 48.)
        self.assertNotIn("profile_vetoes", self.choose()["history"])
