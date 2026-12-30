"""A named single-host TrainingJob can supply controls, never extra probes."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as selection, _selection_history as history
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank
from forest_p.training import Checkpoints, TrainingJob


LOCAL = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "mps"), ClusterRank(1, 1, 0, "A", "cpu")))


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class NamedHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=32, batch_size=7)
        self.policy = AutoDevices(self.job.probe, self.job.steps, "copy", history_dir=self.folder,
                                  probe_budget_seconds=0., inline_single=True, explain_selection=True)
        torch = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        for guard in (patch.object(selection, "require_torch", return_value=torch),
                      patch.object(selection, "detect_environment", return_value={}),
                      patch("forest_p._experiment_context.context_key", return_value="stable")):
            guard.start()
            self.addCleanup(guard.stop)

    def choose(self, device=None, *, pool=LOCAL, preview=False, **options):
        if device is not None:
            options["fixed_devices"] = (device,)
        policy = replace(self.policy, **options)
        values = {"selection/host/1": b"remote"}

        def put(key, value):
            values[key] = value.encode() if isinstance(value, str) else value

        def no_trial(*_):
            self.fail("Manual and zero-budget choices must not probe")

        result = selection.select(pool, policy, SimpleNamespace(set=put, get=values.__getitem__),
                                  no_trial, lambda keys: self.assertTrue(all(k in values for k in keys)),
                                  (), preview=preview)
        return result if preview else result.selection

    def record(self, row, seconds, error=None):
        receipt = selection.record_result(self.policy, row, 0., finished=seconds, error=error)
        self.assertEqual(receipt, dict(status="recorded", reason="committed", full_calibration=False))

    def controls(self):
        for _ in range(3):
            cpu, mps = self.choose("cpu"), self.choose()
            self.assertEqual((cpu["source"], cpu["selected_ranks"]), ("manual", [1]))
            self.assertEqual((mps["source"], mps["selected_ranks"]), ("budget", [0]))
            self.assertEqual(cpu["history_key"], mps["history_key"])
            self.record(cpu, 2.)
            self.record(mps, 8.)

    def test_manual_controls_and_budget_fallback_can_inform_an_automatic_choice(self):
        self.controls()
        preview = self.choose(preview=True)
        self.assertEqual((preview["source"], preview["selected_ranks"]), ("history", [1]))
        self.assertFalse(preview["estimate"]["would_probe"])
        result = self.choose()
        self.assertEqual((result["source"], result["reason"]), ("history", "historical_gain"))
        self.assertEqual(result["explanation"]["vs_fallback"]["projected_saving_seconds"], 6.)
        self.assertEqual(result["plan"]["completed_candidates"], 0)
        self.assertEqual(result["history_key"], self.choose(fixed_ranks=(1,))["history_key"])
        self.record(result, 2.)
        # Feedback cannot vote for itself. Both groups remain visible to
        # history inspection, but the launch still has only one candidate.
        fixed = self.choose("mps", preview=True)
        self.assertEqual((fixed["source"], fixed["selected_ranks"], fixed["groups"]), ("manual", [0], [[0]]))
        self.assertEqual(fixed["plan"]["candidate_count"], 1)
        self.assertEqual([(r["ranks"], r["runs"]) for r in fixed["history"]["observations"]],
                         [([0], 3), ([1], 3)])
        self.assertEqual(fixed["history"]["recommended_ranks"], [1])

    def test_fixed_failure_invalidates_the_automatic_choice_and_vice_versa(self):
        for failed, observer in (("cpu", None), (None, "mps")):
            with self.subTest(failed=failed):
                self.policy = replace(self.policy, workload=f"copy-{failed}")
                self.controls()
                self.record(self.choose(failed), .1, RuntimeError())
                row = self.choose(observer)
                self.assertEqual(row["history"]["reason"], "recent_failure")
                self.assertTrue(row["history"]["invalidate"])
                self.assertEqual(row["source"], "manual" if observer else "budget")

    def test_faster_accelerator_cannot_displace_the_manual_cpu_or_change_its_explanation(self):
        for _ in range(3):
            self.record(self.choose("cpu"), 8.)
            self.record(self.choose("mps"), 2.)
        self.assertEqual(self.choose()["source"], "history")
        fixed = self.choose("cpu")
        self.assertEqual(fixed["history"]["recommended_ranks"], [0])
        self.assertEqual((fixed["source"], fixed["selected_ranks"]), ("manual", [1]))
        detail = fixed["explanation"]
        self.assertEqual((detail["source"], detail["reason"], detail["selected_ranks"]),
                         ("manual", "explicit_group", [1]))
        self.assertEqual(detail["candidates"], [])
        self.assertIsNone(detail["vs_fallback"])

    def test_local_single_trials_use_the_same_controls_only_in_the_matching_mode(self):
        original = self.choose(preview=True, max_candidates=2)
        self.policy = replace(self.policy, local_single_trials=True)
        self.controls()
        local = self.choose(preview=True)
        self.assertEqual(local["groups"], original["groups"])
        self.assertNotEqual(local["history_key"], original["history_key"])
        self.assertEqual((local["source"], local["selected_ranks"]), ("history", [1]))
        self.assertEqual(self.choose("mps")["history_key"], local["history_key"])
        self.assertEqual(self.choose(local_single_trials=False, max_candidates=2)["source"], "budget")

    def test_shared_controls_can_override_a_cache_but_cannot_reactivate_it_after_failure(self):
        self.controls()
        options = dict(cache_dir=self.folder / "cache")
        with patch.object(selection, "_read", wraps=selection._read) as read:
            peek = self.choose(preview=True, **options)
        path = read.call_args.args[0]
        rows = [dict(ranks=g, setup_seconds=.1, step_seconds=[t] * 4)
                for g, t in zip(peek["groups"], (.1, .4, .5), strict=True)]
        self.assertTrue(selection._write(path, rows))
        cached = path.read_bytes()
        self.assertEqual(self.choose(history_dir=None, **options)["source"], "cache")
        voted = self.choose(**options)
        self.assertEqual((voted["source"], voted["selected_ranks"]), ("history", [1]))
        with patch.object(selection, "_read", side_effect=AssertionError("unexpected manual cache read")):
            self.record(self.choose("cpu", **options), .1, RuntimeError())
        rejected = self.choose(**options)
        self.assertEqual(rejected["source"], "budget")
        self.assertTrue(rejected["history"]["discard_cache"])
        self.assertEqual(path.read_bytes(), cached)

    def test_changed_configuration_and_stale_records_cannot_vote(self):
        self.controls()
        original = self.choose()
        for settings in (dict(inline_single=False), dict(workload="other"), dict(local_workload="other"),
                         dict(repeats=5), dict(max_candidates=2), dict(root_costs_seconds=(.5,))):
            with self.subTest(**settings):
                fixed, auto = self.choose("cpu", **settings), self.choose(**settings)
                self.assertEqual(fixed["history_key"], auto["history_key"])
                self.assertNotEqual(fixed["history_key"], original["history_key"])
                self.assertEqual(auto["source"], "budget")
        different_steps = self.choose(steps=16, probe=replace(self.job, steps=16).probe)
        self.assertEqual(different_steps["source"], "budget")
        with patch.object(history, "time", SimpleNamespace(time=lambda: 1e12)):
            self.assertEqual(self.choose()["history"]["reason"], "no_history")
        with patch.object(selection, "observe_load", return_value={"status": "busy", "hosts": [{"status": "busy"}]}):
            for device, source in ((None, "load"), ("cpu", "manual")):
                row = self.choose(device, check_cpu_load=True)
                self.assertEqual(row["source"], source)
                self.assertNotIn("history_key", row)

    def test_custom_jobs_and_restoration_keep_the_named_scope(self):
        class OtherJob(TrainingJob):
            pass

        fixed = self.choose("cpu", probe=None)
        self.assertNotEqual(fixed["history_key"], self.choose()["history_key"])
        resumed = replace(self.job, checkpoints=Checkpoints(self.folder, "saved", resume=True))
        other = OtherJob(self.fail, self.fail, self.fail, self.fail, steps=self.job.steps, batch_size=7)
        for probe in (self.fail, self.job.run, other.probe, replace(self.job, steps=64).probe, resumed.probe):
            with self.subTest(probe=probe):
                row = self.choose("cpu", probe=probe)
                self.assertEqual(row["history_key"], fixed["history_key"])
                self.assertEqual(row["source"], "manual")
        self.record(fixed, 2.)
        self.assertEqual(self.choose()["history"]["observations"], [])

    def test_an_infeasible_automatic_search_does_not_break_manual_device_selection(self):
        expanded = replace(LOCAL, ranks=(*LOCAL.ranks, ClusterRank(2, 2, 0, "A", "cuda:0")))
        with self.assertRaisesRegex(ValueError, "max_candidates"):
            self.choose(pool=expanded, max_candidates=2)
        fixed = self.choose("cpu", pool=expanded, max_candidates=2)
        self.assertEqual(fixed["source"], "manual")
        self.assertEqual(fixed["history_key"], self.choose("cpu", pool=expanded, probe=None)["history_key"])
        remote = ClusterMembership(2, 0, (*LOCAL.ranks, ClusterRank(2, 0, 1, "B", "cuda:0")))
        with patch.object(selection, "_shortlist", side_effect=AssertionError("unexpected search")):
            row = self.choose(pool=remote, fixed_devices=("cpu", "cuda:0"))
            self.assertEqual((row["source"], row["selected_ranks"]), ("manual", [1, 2]))
            self.assertEqual(self.choose("cpu", history_dir=None)["source"], "manual")
