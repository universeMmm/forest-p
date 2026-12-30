"""Actual-launch explanations with a deterministic clock and no worker processes."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _cpu_load, _device_selection as devices, _selection_history as history, cluster
from forest_p._selection_explanation import completed, explain

if __package__:
    from .test_probe_payback import sample
    from .test_selection_load import LOCAL, REMOTE, Scope, report
else:
    from test_probe_payback import sample
    from test_selection_load import LOCAL, REMOTE, Scope, report


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = devices.AutoDevices(self.fail, 513, "private-model", explain_selection=True)
        self.calls = 0

    def choose(self, pool=LOCAL, *, preview=False, **changes):
        policy = replace(self.policy, **changes)
        scope = Scope()
        clock = 0.
        def probe(candidate, phase):
            nonlocal clock
            self.calls += 1
            ranks = candidate.selection["selected_ranks"]
            steps = [.25] + [.0625 if len(ranks) > 1 else .125 if ranks == [0] else .25] * policy.repeats
            for i in range(len(ranks)):
                scope.set(f"{phase}/workers/elapsed/{i}", json.dumps(steps))
            clock += .5 + sum(steps)

        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        with (patch.object(devices, "require_torch", return_value=stub),
              patch.object(devices, "detect_environment", return_value={}),
              patch.object(devices.time, "perf_counter", lambda: clock)):
            out = devices.select(pool, policy, scope, probe, lambda keys: self.assertTrue(scope.check(keys)),
                                 (), preview=preview)
        row = out if preview else out.selection
        self.assertNotIn("private-model", json.dumps(row, allow_nan=False))
        if not preview and policy.explain_selection:
            detail = row["explanation"]
            for key in ("source", "selected_ranks"):
                self.assertEqual(row[key], detail[key])
            self.assertEqual(row["calibration_seconds"], detail["selection_seconds"])
        else:
            self.assertNotIn("explanation", row)
        return row

    def test_opt_in_keeps_the_score_cache_and_read_only_preview(self):
        self.assertNotIn("explain_selection", replace(self.policy, explain_selection=False).contract())
        self.assertIs(self.policy.contract()["explain_selection"], True)
        for value in (None, 0, 1, "true", []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "explain_selection"):
                replace(self.policy, explain_selection=value)
        plain = self.choose(explain_selection=False)
        measured = self.choose(cache_dir=self.root)
        self.assertEqual((measured["source"], measured["selected_ranks"]), ("measured", [0, 1]))
        self.assertEqual(plain["candidates"], measured["candidates"])
        self.assertEqual(self.calls, 6)
        detail = measured["explanation"]
        self.assertEqual(detail["candidates"][-1]["training_seconds"], 32.25)
        self.assertEqual(detail["candidates"][-1]["setup_seconds"], .5)
        self.assertEqual(detail["vs_fallback"], dict(projected_saving_seconds=32., minimum_runs=1,
                                                     after_selection_seconds=32. - measured["calibration_seconds"]))
        for enabled in (False, True):
            row = self.choose(cache_dir=self.root, explain_selection=enabled, probe_budget_seconds=0.)
            self.assertEqual(row["source"], "cache")
        preview = self.choose(cache_dir=self.root, preview=True)
        self.assertEqual(preview["estimate"]["candidates"], detail["candidates"])
        self.assertEqual(row["explanation"]["candidates"], detail["candidates"])
        self.assertEqual(self.calls, 6)

    def test_manual_singleton_budget_load_and_resume_do_not_invent_estimates(self):
        one = replace(LOCAL, ranks=LOCAL.ranks[:1])
        with patch.object(_cpu_load, "observe", return_value=report("busy")):
            rows = [self.choose(fixed_ranks=(1,)), self.choose(one), self.choose(probe_budget_seconds=0),
                    self.choose(check_cpu_load=True)]
        saved = replace(one, selection=dict(source="checkpoint", selected_ranks=[0], candidates=[],
                                             calibration_seconds=0., reason="resume_topology"))
        with patch.object(devices, "_resume_selection", return_value=saved):
            rows.append(self.choose())
        self.assertEqual(self.calls, 0)
        self.assertEqual([r["source"] for r in rows], ["manual", "only_device", "budget", "load", "checkpoint"])
        self.assertIsNone(rows[-1]["explanation"]["projected_steps"])
        for row in rows:
            with self.subTest(source=row["source"]):
                result = completed(row["explanation"], 6., (5., 513), 513)
                self.assertEqual(result["comparison_status"], "no_forecast")
                self.assertEqual(result["candidates"], [])
                self.assertEqual(result["actual"]["other_seconds"], 1.)
                self.assertIsNone(result["vs_fallback"])
                self.assertIsNone(result["error"])

    def test_partial_unknown_and_inconsistent_worker_clocks(self):
        detail = self.choose(expected_steps=400)["explanation"]
        self.assertEqual(detail["projected_steps"], 400)
        for timer, steps, status in ((None, None, "unknown_steps"), ((15., 513), 513, "different_steps"),
                                     ((15., 400), 399, "different_steps")):
            with self.subTest(timer=timer, steps=steps):
                result = completed(detail, 30., timer, steps)
                self.assertIsNone(result["error"])
                self.assertEqual(result["comparison_status"], status)
        for timer in (None, (31., 400), (15., 399)):
            with self.subTest(timer=timer):
                result = completed(detail, 30., timer, 400)
                self.assertEqual(result["comparison_status"], "total_only")
                self.assertEqual(result["error"], {"elapsed_seconds": 30. - (.75 + 399 * .0625)})
                self.assertIsNone(result["actual"]["training_seconds"])
                self.assertIsNone(result["actual"]["other_seconds"])
        self.assertNotIn("actual", detail)

    def test_external_root_cost_is_in_the_decision_but_not_in_the_worker_clock(self):
        policy = replace(self.policy, root_costs_seconds=(1., 3.))
        candidates = [dict(ranks=[rank], setup_seconds=.5, step_seconds=[.25, t, t, t])
                      for rank,t in ((0, .125), (2, .0625))]
        decision = devices._score(policy, candidates, REMOTE)
        self.assertEqual(decision["selected_ranks"], [2])
        decision.update(source="measured", calibration_seconds=30.)
        detail = explain(policy, decision, (0,))
        self.assertEqual(detail["vs_fallback"], dict(projected_saving_seconds=30., after_selection_seconds=0.,
                                                     minimum_runs=2))
        result = completed(detail, 32.75, (32.25, 513), 513)
        self.assertEqual(result["comparison_status"], "components")
        self.assertEqual(result["error"], dict(elapsed_seconds=0., training_seconds=0., other_seconds=0.,
                                               aggregation_seconds=0.))

    def save(self, *samples):
        key = self.choose(history_dir=self.root, probe_budget_seconds=0.)["history_key"]
        for steps, data in samples:
            self.assertTrue(history.record(self.root, key, steps, (0,), source="measured",
                                           elapsed_seconds=10., calibration=data))
        return key

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_accepted_vote_uses_one_snapshot_and_reconciles_non_additive_medians(self):
        # Median total 50.75 differs from median training 50.25 + median setup 1.
        profiles = []
        for setup, loop in ((.5, 50.25), (1., 49.75), (1.5, 50.75)):
            length, data = sample(base=.25, joint=(loop - .25) / 512)
            data["candidates"][-1]["setup_seconds"] = setup
            profiles.append((length, data))
        self.save(*profiles)
        with (patch.object(history, "_connect", wraps=history._connect) as connection,
              patch.object(history, "calibration_profiles", side_effect=AssertionError)):
            detail = self.choose(history_dir=self.root, reuse_calibrations=True,
                                 probe_budget_seconds=0.)["explanation"]
        self.assertEqual(connection.call_count, 1)
        self.assertEqual((detail["source"], detail["reuse_reason"], detail["prior_count"]),
                         ("profiles", "accepted", 3))
        self.assertEqual(detail["prior_winners"], [[0, 1]] * 3)
        self.assertEqual(detail["prior_candidates"], detail["candidates"])
        self.assertEqual(self.calls, 0)
        result = completed(detail, 52., (50., 513), 513)
        self.assertEqual(result["error"], dict(elapsed_seconds=1.25, training_seconds=-.25,
                                               other_seconds=1., aggregation_seconds=.5))

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_rejected_unreadable_and_expired_history_cannot_become_an_active_forecast(self):
        self.save(sample(joint=.0625), sample(joint=.25))
        def choose(**options):
            return self.choose(history_dir=self.root, reuse_calibrations=True,
                               probe_budget_seconds=0., **options)["explanation"]
        with patch.object(history, "_connect", wraps=history._connect) as connection:
            rejected = choose()
        self.assertEqual(connection.call_count, 1)
        self.assertEqual(rejected["prior_winners"], [[0, 1], [0]])
        self.assertEqual(rejected["reuse_reason"], "profile_disagreement")
        self.assertEqual(len(rejected["prior_candidates"]), 3)
        with patch.object(history, "_connect", side_effect=OSError) as connection:
            unavailable = choose()
        self.assertEqual(connection.call_count, 1)
        self.assertEqual(unavailable["reuse_reason"], "history_unavailable")
        with patch.object(history.time, "time", return_value=history.time.time() + 7200):
            expired = choose()
        self.assertEqual(expired["reuse_reason"], "insufficient_profiles")
        for detail in (unavailable, expired):
            self.assertEqual(detail["prior_count"], 0)
            self.assertEqual(detail["prior_candidates"], [])
        for detail in (rejected, unavailable, expired):
            self.assertEqual(detail["source"], "budget")
            self.assertEqual(detail["candidates"], [])
            self.assertEqual(completed(detail, 2., (1., 513), 513)["comparison_status"], "no_forecast")
        self.assertEqual(self.calls, 0)

    @unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
    def test_formal_history_does_not_fabricate_components(self):
        key = self.save()
        for _ in range(3):
            for ranks, seconds in (((0,), 14.), ((0, 1), 10.)):
                self.assertTrue(history.record(self.root, key, 513, ranks, source="manual",
                                               elapsed_seconds=seconds))
        detail = self.choose(history_dir=self.root, probe_budget_seconds=0.)["explanation"]
        self.assertEqual(detail["source"], "history")
        self.assertEqual(detail["vs_fallback"]["projected_saving_seconds"], 4.)
        result = completed(detail, 11., (10., 513), 513)
        self.assertEqual(result["comparison_status"], "total_only")
        self.assertEqual(result["error"], {"elapsed_seconds": 1.})
        self.assertEqual(self.calls, 0)


class WorkerTimingTests(unittest.TestCase):
    def setUp(self):
        self.pool = replace(LOCAL, selection=dict(explanation={}))

    def test_custom_worker_validates_inputs_rank_opt_in_and_repeated_timers(self):
        for member, pool in ((LOCAL.ranks[0], LOCAL), (LOCAL.ranks[1], self.pool)):
            ctx = cluster.ClusterContext(member, pool, None, None)
            with self.assertRaisesRegex(ValueError, "rank zero"):
                ctx.report_training_time(1., steps=3)
        ctx = cluster.ClusterContext(self.pool.ranks[0], self.pool, None, None)
        for value in (-1., True, 1e20, float("inf"), float("nan"), None, "1"):
            with self.subTest(seconds=value), self.assertRaises(ValueError):
                ctx.report_training_time(value, steps=3)
        for value in (-1, True, 1.0, 2**63, "1", None):
            with self.subTest(steps=value), self.assertRaises(ValueError):
                ctx.report_training_time(1., steps=value)
        ctx.report_training_time(0., steps=0)
        with self.assertRaisesRegex(ValueError, "already reported"):
            ctx.report_training_time(1., steps=1)

    def test_custom_timing_supplies_missing_step_count(self):
        # Timing from a custom callback must not turn a short run into full
        # evidence. When ctx.trainer() tracks steps, that count has priority.
        dist = SimpleNamespace(PrefixStore=lambda key, store: store)
        stub = SimpleNamespace(distributed=dist, device=lambda name: SimpleNamespace(type=name))
        for trainer_count, expected in ((None, 7), (6, 6), (0, 0)):
            scope = Scope()
            endpoint = SimpleNamespace(connect=lambda *args: scope)
            def custom(ctx):
                if trainer_count is not None:
                    ctx._selection_steps.append(trainer_count)
                ctx.report_training_time(.25, steps=7)
            with self.subTest(count=trainer_count), patch.object(cluster, "require_torch", return_value=stub):
                cluster._worker(custom, (), self.pool, self.pool.ranks[0], endpoint, "test", 1)
                self.assertEqual(json.loads(scope["selection/loop"]), [.25, 7])
                self.assertEqual(int(scope["selection/completed_steps"]), expected)
