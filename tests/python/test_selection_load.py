"""Exercise CPU load policy using mock hosts, probes and a temporary evidence store."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _device_selection as selection, _selection_history as history, cluster
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank


LOCAL = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "mps"), ClusterRank(1, 1, 0, "A", "cpu")))
REMOTE = ClusterMembership(2, 0, LOCAL.ranks + (ClusterRank(2, 0, 1, "B", "cuda:0"),
                                               ClusterRank(3, 1, 1, "B", "cpu")))


def report(status):
    if status == "unavailable":
        return dict(status=status, logical_cpus=0, busy_fractions=[], seconds=.12)
    fraction = {"clear": .2, "busy": .8, "uncertain": .45}[status]
    return dict(status=status, logical_cpus=8, busy_fractions=[fraction] * 3, seconds=.12)


class Scope(dict):
    def set(self, key, value):
        self[key] = value.encode() if isinstance(value, str) else value

    def check(self, keys):
        return all(key in self for key in keys)


class SelectionLoadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache, self.history = Path(tmp.name) / "cache", Path(tmp.name) / "history"
        self.policy = AutoDevices(Mock(), steps=512, workload="private-model",
                                  cache_dir=self.cache, history_dir=self.history)
        self.clock = 0.
        self.samples = []
        self.trials = []
        dist = SimpleNamespace(is_available=lambda: True, PrefixStore=lambda _, store: store)
        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"), distributed=dist)
        for guard in (patch.object(selection, "require_torch", return_value=stub),
                      patch.object(cluster, "require_torch", return_value=stub),
                      patch.object(selection, "detect_environment", return_value={}),
                      patch.object(selection.time, "perf_counter", lambda: self.clock),
                      patch.object(_cpu_load, "observe", side_effect=self.sample)):
            guard.start()
            self.addCleanup(guard.stop)

    def sample(self):
        self.clock += .12
        return report(self.samples.pop(0))

    def choose(self, start="clear", after="clear", *, peer=None, checked=True, **settings):
        scope = Scope()
        self.samples = [start, after]
        self.trials = []
        pool = LOCAL if peer is None else REMOTE
        if peer is not None:
            scope.set("selection/host/1", "remote-signature")
            for phase in ("start", "after_probe"):
                value = report(peer) if isinstance(peer, str) else peer
                scope.set(f"selection/cpu_load/{phase}/1", json.dumps(value))
        policy = replace(self.policy, check_cpu_load=checked, **settings)

        def wait(keys):
            self.assertTrue(scope.check(keys), keys)

        row = selection.select(pool, policy, scope, self.probe(scope, policy, peer), wait, ()).selection
        self.assertNotIn("private-model", json.dumps(row, allow_nan=False))
        return row

    def probe(self, scope, policy, peer=None):
        def probe(candidate, phase):
            ranks = candidate.selection["selected_ranks"]
            self.trials.append(ranks)
            step = .05 if len(ranks) > 1 else .1 if ranks == [0] else .2
            durations = [step] * (policy.repeats + 1)
            for rank in range(len(ranks)):
                scope.set(f"{phase}/workers/elapsed/{rank}", json.dumps(durations))
            cost = .5 + sum(durations)
            self.clock += cost
            if policy.inline_single and len(ranks) == 1:
                scope.set(f"{phase}/workers/runtime/0", str(cost))
            if peer is not None:
                scope.set(f"{phase}/host/1", str(cost))
        return probe

    def launch_local(self, *, pool=LOCAL, completed=None, **settings):
        scope = Scope()
        policy = replace(self.policy, inline_single=True, min_gain=.75, **settings)
        select = selection.select

        def simulate_probes(pool, policy, scope, run, wait, local_settings):
            return select(pool, policy, scope, self.probe(scope, policy), wait, local_settings)

        def worker(entry, args, membership, *rest):
            self.assertNotIn("history_write", membership.selection)
            self.clock += 7.
            if completed is not None:
                scope.set("selection/completed_steps", str(completed))

        with (patch.object(cluster, "_open_store", return_value=(scope, SimpleNamespace(kind="file"))),
              patch.object(cluster, "register_cluster", return_value=pool),
              patch.object(selection, "select", side_effect=simulate_probes),
              patch.object(cluster, "_worker", side_effect=worker) as callback,
              patch.object(cluster.multiprocessing, "get_context", return_value=SimpleNamespace(Process=self.fail)),
              patch.object(cluster.signal, "getsignal", return_value=None)):
            result = cluster.launch(self.fail, prefix="local", device_selection=policy, timeout_seconds=.1)
        callback.assert_called_once()
        self.assertNotIn("history_write", callback.call_args.args[2].selection)
        return result.selection

    def record(self, row, seconds=26.):
        policy = replace(self.policy, steps=row["steps"], check_cpu_load="cpu_load" in row)
        selection.record_result(policy, row, 0., finished=seconds)

    def test_load_checks_are_opt_in_and_part_of_the_contract(self):
        self.assertFalse(self.policy.contract()["check_cpu_load"])
        self.assertTrue(replace(self.policy, check_cpu_load=True).contract()["check_cpu_load"])
        for bad in (None, 1, "yes"):
            with self.assertRaisesRegex(ValueError, "check_cpu_load"):
                replace(self.policy, check_cpu_load=bad)
        row = self.choose(checked=False)
        self.assertNotIn("cpu_load", row)
        self.assertEqual(self.samples, ["clear", "clear"])
        self.assertEqual(row["source"], "measured")

    def test_clear_probe_marks_cache_and_old_unmarked_profiles_are_ignored(self):
        self.choose(checked=False)
        path, = self.cache.glob("*.json")
        self.assertNotIn("cpu_load", json.loads(path.read_bytes()))
        self.assertEqual(self.choose(probe_budget_seconds=0.)["source"], "budget")
        row = self.choose()
        self.assertEqual(row["source"], "measured")
        self.assertEqual(self.trials, [[0], [1], [0, 1]])
        self.assertEqual(self.samples, [])
        self.assertEqual(row["cpu_load"]["after_probe"]["status"], "clear")
        self.assertTrue(row["cache_written"])
        self.assertEqual(json.loads(path.read_bytes())["cpu_load"], "clear-v1")
        reused = self.choose(probe_budget_seconds=0.)
        self.assertEqual((reused["source"], reused["selected_ranks"]), ("cache", [0, 1]))
        self.assertEqual(self.trials, [])
        self.assertEqual(self.samples, ["clear"])

    def test_busy_uncertain_and_unavailable_bypass_a_valid_cache_and_history(self):
        self.record(self.choose())
        path, = self.cache.glob("*.json")
        before = path.read_bytes()
        for status in ("busy", "uncertain", "unavailable"):
            with self.subTest(status=status), patch.object(history, "inspect") as inspect, \
                    patch.object(history, "record") as record:
                row = self.choose(status, reuse_calibrations=True)
                self.assertEqual((row["source"], row["action"], row["reason"]), ("load", "direct", "cpu_" + status))
                self.assertEqual(row["selected_ranks"], [0])
                self.assertNotIn("history_key", row)
                self.assertFalse(self.trials)
                self.record(row)
                inspect.assert_not_called()
                record.assert_not_called()
                self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.choose()["source"], "cache")

    def test_strict_agreement_cannot_override_cpu_load_or_change_explicit_devices(self):
        self.record(self.choose())
        self.record(self.choose(cache_dir=None))
        opts = dict(require_calibration_agreement=True, probe_budget_seconds=0.)
        self.assertEqual(self.choose(**opts)["source"], "profiles")
        with patch.object(history, "inspect_with_calibrations", side_effect=AssertionError):
            for state in ("busy", "uncertain", "unavailable"):
                row = self.choose(state, **opts)
                self.assertEqual((row["source"], row["selected_ranks"]), ("load", [0]))
                self.assertNotIn("history_key", row)
                self.assertNotIn("profile_reuse", row["plan"])
                self.assertEqual(self.choose(state, fixed_ranks=(1,), **opts)["source"], "manual")
                self.assertEqual(self.trials, [])

    def test_manual_and_explicit_probe_precedence_under_load(self):
        for manual in (dict(fixed_ranks=(1,)), dict(fixed_devices=("cpu",), probe=None)):
            row = self.choose("busy", max_probe_fraction=None, **manual)
            self.assertEqual((row["source"], row["selected_ranks"]), ("manual", [1]))
            self.assertFalse(self.trials)
            self.record(row)
        forced = self.choose("busy", max_probe_fraction=None)
        self.assertEqual((forced["source"], forced["selected_ranks"]), ("measured", [0, 1]))
        self.assertEqual(len(self.trials), 3)
        self.record(forced)
        self.assertFalse(forced["cache_written"])
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.history.exists())
        self.assertEqual(self.choose("busy", max_probe_fraction=None, probe_budget_seconds=0.)["source"], "load")
        self.assertFalse(self.trials)

    def test_load_change_after_probe_prevents_cache_and_history_publication(self):
        for fraction, source, ranks in ((.25, "load", [0]), (None, "measured", [0, 1])):
            row = self.choose(after="uncertain", max_probe_fraction=fraction)
            self.assertEqual((row["source"], row["selected_ranks"]), (source, ranks))
            self.assertEqual(row["cpu_load"]["after_probe"]["status"], "uncertain")
            self.assertEqual(row["plan"]["completed_candidates"], 3)
            self.assertFalse(row["cache_written"])
            self.assertNotIn("history_key", row)
            self.record(row)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.history.exists())

    @unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
    def test_checked_and_unchecked_training_measurements_remain_independent(self):
        for checked, solo, pair in ((False, 55., 35.), (True, 35., 55.)):
            before = self.choose(checked=checked, probe_budget_seconds=0.)
            self.assertEqual(before["source"], "budget")
            self.assertEqual(before["history"]["observations"], [])
            for _ in range(3):
                self.record(self.choose(checked=checked, fixed_ranks=(0,)), solo)
                self.record(self.choose(checked=checked, fixed_ranks=(0, 1)), pair)
        checked = self.choose()
        unchecked = self.choose(checked=False)
        self.assertNotEqual(checked["history_key"], unchecked["history_key"])
        self.assertEqual((checked["source"], checked["selected_ranks"]), ("history", [0]))
        self.assertEqual((unchecked["source"], unchecked["selected_ranks"]), ("history", [0, 1]))
        self.assertEqual(self.choose("busy")["source"], "load")

    @unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
    def test_checked_profiles_need_two_clear_trials_and_a_clear_current_host(self):
        replay = dict(cache_dir=None, probe_budget_seconds=0., reuse_calibrations=True)
        for checked in (False, True):
            for _ in range(2):
                self.record(self.choose(checked=checked, cache_dir=None, max_probe_fraction=None, steps=128), 7.)
            row = self.choose(**replay)
            self.assertEqual(row["source"], "profiles" if checked else "budget")
        self.assertEqual(row["plan"]["profile_reuse"]["runs"], 2)
        self.assertEqual(row["selected_ranks"], [0, 1])
        self.assertEqual(self.choose("unavailable", **replay)["source"], "load")
        self.assertEqual(self.choose("busy", **replay)["source"], "load")
        self.assertEqual(self.choose(**replay)["source"], "profiles")

    def test_multi_host_fallback_respects_root_and_transfer_costs(self):
        row = self.choose("busy", peer="clear")
        self.assertEqual(row["cpu_load"]["hosts"], [report("busy"), report("clear")])
        self.assertEqual(row["selected_ranks"], [2])
        self.assertEqual(self.choose("busy", peer="clear", root_node=0)["selected_ranks"], [0])
        self.assertEqual(self.choose("busy", peer="clear", root_costs_seconds=(0., 5.))["selected_ranks"], [0])
        self.assertEqual(self.choose(peer="busy", root_node=1)["selected_ranks"], [2])
        peer_busy = self.choose(peer="busy")
        self.assertEqual((peer_busy["source"], peer_busy["selected_ranks"]), ("load", [0]))
        self.assertEqual(self.choose("uncertain", peer="unavailable")["reason"], "cpu_unavailable")
        self.assertEqual(self.choose("unavailable", peer="busy")["reason"], "cpu_busy")
        with self.assertRaisesRegex(ValueError, "Invalid CPU load"):
            self.choose(peer=dict(report("busy"), status="clear"))

    def test_busy_host_budget_exhaustion_preserves_the_clear_fallback(self):
        for seconds, completed, reason in ((0., 0, "seconds_budget_exceeded"),
                                           (.1, 0, "seconds_budget_exhausted"),
                                           (.5, 1, "seconds_budget_exhausted")):
            with self.subTest(seconds=seconds):
                row = self.choose("busy", peer="clear", max_probe_fraction=None, probe_budget_seconds=seconds)
                self.assertEqual((row["source"], row["selected_ranks"]), ("load", [2]))
                self.assertEqual(row["plan"]["skip_reason"], reason)
                self.assertEqual(row["plan"]["completed_candidates"], completed)
                self.assertFalse(row["cache_written"])
                self.assertNotIn("history_key", row)

    def test_partial_calibration_rechecks_load_and_changes_fallback_host(self):
        for fraction in (None, .25):
            row = self.choose(after="busy", peer="clear", min_gain=0., max_probe_fraction=fraction,
                              probe_budget_seconds=.5)
            self.assertEqual(row["plan"]["skip_reason"], "seconds_budget_exhausted")
            self.assertEqual(row["plan"]["completed_candidates"], 1)
            self.assertEqual(row["cpu_load"]["after_probe"]["status"], "busy")
            self.assertEqual((row["source"], row["selected_ranks"]), ("load", [2]))
            self.assertFalse(row["cache_written"])
            self.assertNotIn("history_key", row)

    def test_estimated_overrun_still_respects_new_load_and_never_publishes_incomplete_profiles(self):
        for start in ("clear", "busy"):
            row = self.choose(start, "busy", peer="clear", max_probe_fraction=None,
                              guard_probe_budget=True, probe_budget_seconds=2.)
            self.assertEqual((row["source"], row["selected_ranks"]), ("load", [2]))
            self.assertEqual(row["plan"]["skip_reason"], "estimated_probe_over_budget")
            self.assertEqual(row["plan"]["completed_candidates"], 1)
            self.assertEqual(row["plan"]["budget_guard"]["checks"][-1]["decision"], "estimated_over_budget")
            self.assertEqual("after_probe" in row["cpu_load"], start == "clear")
            self.assertNotIn("history_key", row)
            self.assertFalse(row["cache_written"])
            self.assertEqual(row["candidates"], [])

    def test_coordinator_finishes_store_reads_before_remote_listener_can_close(self):
        policy = replace(self.policy, check_cpu_load=True, fixed_ranks=(2,))
        for start in ("clear", "busy"):
            scope = Scope()
            scope.set("selection/host/1", "remote-signature")
            for phase in ("start", "finished"):
                scope.set(f"selection/cpu_load/{phase}/1", json.dumps(report("clear")))
            scope.set("finished/1", "1")
            scope.set("selection/first_batch", json.dumps({"allocations": [4]}))
            scope.set("selection/completed_steps", str(policy.steps))
            self.samples = [start, "clear"]
            reads = []

            def get(key):
                self.assertNotIn("leaving/0", scope)
                reads.append(key)
                return Scope.get(scope, key)

            def check(keys):
                self.assertNotIn("leaving/0", scope)
                if start != "clear":
                    self.assertNotIn("selection/first_batch", keys)
                    self.assertNotIn("selection/completed_steps", keys)
                return Scope.check(scope, keys)

            scope.get = get
            scope.check = check
            with (patch.object(cluster, "_open_store", return_value=(scope, SimpleNamespace(kind="tcp"))),
                  patch.object(cluster, "register_cluster", return_value=REMOTE),
                  patch.object(cluster.multiprocessing, "get_context", return_value=SimpleNamespace(Process=self.fail)),
                  patch.object(cluster.signal, "getsignal", return_value=None),
                  patch.object(selection, "record_result") as record):
                cluster.launch(self.fail, prefix="remote", device_selection=policy, timeout_seconds=.1,
                               num_nodes=2, store_node_rank=1)
            self.assertIn("leaving/0", scope)
            if start == "clear":
                record.assert_called_once()
                self.assertEqual(record.call_args.kwargs["first_batch"], {"allocations": [4]})
                self.assertIn("selection/completed_steps", reads)
            else:
                self.assertNotIn("selection/first_batch", reads)
                self.assertNotIn("selection/completed_steps", reads)
                record.assert_not_called()

    def test_history_receipt_is_opt_in_and_explains_launches_without_evidence(self):
        row = self.launch_local(fixed_ranks=(0,), history_dir=None)
        self.assertNotIn("history_write", row)
        only = self.launch_local(pool=replace(LOCAL, ranks=LOCAL.ranks[:1]))
        self.assertEqual(only["history_write"], dict(status="skipped", reason="only_device", full_calibration=False))
        for samples, reason in ((["busy"], "cpu_start_busy"),
                                (["clear", "uncertain"], "cpu_after_probe_uncertain")):
            self.samples = samples
            row = self.launch_local(check_cpu_load=True, max_probe_fraction=None)
            self.assertEqual(row["source"], "measured")
            self.assertEqual(row["history_write"], dict(status="skipped", reason=reason, full_calibration=False))
            self.assertFalse(row["cache_written"])
        self.assertFalse(self.history.exists())

    def test_partial_training_never_confirms_a_completed_probe(self):
        for completed in (0, 511, 513):
            row = self.launch_local(completed=completed, cache_dir=None)
            self.assertEqual(row["source"], "measured")
            self.assertEqual(row["history_write"], dict(status="skipped", reason="partial_training",
                                                         completed_steps=completed, full_calibration=False))
        self.assertFalse(self.history.exists())

    def test_forecast_is_never_a_completion_receipt(self):
        for expected in (48, 512):
            row = self.launch_local(expected_steps=expected, cache_dir=None)
            self.assertEqual(row["history_write"], dict(status="skipped", reason="unknown_completed_steps",
                                                         full_calibration=False))
        row = self.launch_local(expected_steps=48, completed=48, cache_dir=None)
        self.assertEqual(row["history_write"]["reason"], "partial_training")
        self.assertFalse(self.history.exists())
        row = self.launch_local(expected_steps=48, completed=512, cache_dir=None)
        self.assertEqual(row["history_write"]["status"], "recorded")
        self.assertEqual(row["steps"], 512)
        self.assertEqual(history.inspect(self.history, row["history_key"], 48, ((0,),))["observations"], [])
        self.assertEqual(history.inspect(self.history, row["history_key"], 512, ((0,),))["observations"][0]["runs"], 1)

    def test_corrupt_history_does_not_turn_a_cache_write_into_a_commit(self):
        self.history.mkdir()
        path = self.history / history._FILE
        path.touch(mode=0o600)
        path.write_bytes(b"invalid sqlite database")
        row = self.launch_local(completed=512)
        self.assertTrue(row["cache_written"])
        self.assertEqual(row["history_write"], dict(status="failed", reason="storage_error", full_calibration=False))
        self.assertEqual(path.read_bytes(), b"invalid sqlite database")

    @unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
    def test_receipt_distinguishes_completed_training_from_a_reusable_calibration(self):
        for steps, budget, count, full in ((512, .5, 1, False), (3, None, 3, False), (512, None, 3, True)):
            row = self.launch_local(steps=steps, completed=steps, cache_dir=None,
                                    max_probe_fraction=None, probe_budget_seconds=budget)
            self.assertEqual(row["plan"]["completed_candidates"], count)
            self.assertEqual(row["history_write"], dict(status="recorded", reason="committed", full_calibration=full))

    @unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
    def test_launcher_discards_busy_training_and_excludes_final_sampling_from_elapsed(self):
        for after in ("busy", "clear"):
            self.samples = ["clear", after]
            row = self.launch_local(check_cpu_load=True, fixed_ranks=(0,))
            self.assertEqual(row["cpu_load"]["after_training"]["status"], after)
            evidence = history.inspect(self.history, row["history_key"], 512, [(0,)])
            if after == "busy":
                self.assertEqual(row["history_write"], dict(status="skipped", reason="cpu_after_training_busy",
                                                             full_calibration=False))
                self.assertFalse(self.history.exists())
                self.assertEqual(evidence["observations"], [])
            else:
                self.assertEqual(row["history_write"], dict(status="recorded", reason="committed",
                                                             full_calibration=False))
                self.assertEqual(evidence["observations"][0]["runs"], 1)
                self.assertAlmostEqual(evidence["observations"][0]["median_seconds"], 7.)
