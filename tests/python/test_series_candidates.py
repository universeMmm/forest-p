"""Compare ordered same-process schedules with other recorded experiment plans."""

from dataclasses import replace
from importlib.util import find_spec
import json
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_store
from forest_p.experiments import Payback, RunEstimate, series_confirmation

if __package__:
    from . import test_series_history as fixture
else:
    import test_series_history as fixture


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class SeriesCandidatesTests(unittest.TestCase):
    worker = fixture.SeriesHistoryTests.worker

    def setUp(self):
        fixture.SeriesHistoryTests.setUp(self)
        self.cpu = replace(self.spec, resource="cpu")
        self.candidates = [self.spec, self.cpu]
        self.jobs = {name: [RunEstimate(("mps",)), RunEstimate(("cpu",)), RunEstimate(("cpu", "mps"))]
                     for name in self.spec.tasks}

    def plan(self, **options):
        options.setdefault("series", self.candidates)
        return self.history.plan(self.jobs, **options)

    def measure(self, spec, *durations):
        for duration in durations:
            receipt = self.history.run_series(spec, self.worker(duration))
            self.assertEqual(receipt["history"]["status"], "recorded")

    def tick(self, seconds):
        self.elapsed += seconds
        return dict(quality_ok=True)

    def assert_winner(self, plan, spec, seconds):
        self.assertEqual(plan["selected"], "series")
        self.assertEqual(plan["missing_tasks"], [])
        choice = plan["plans"]["series"]
        row = plan["history"]["series"]
        self.assertEqual(row["spec"], spec._description())
        self.assertEqual(row["seconds"], seconds)
        self.assertEqual(choice["makespan_seconds"], seconds)
        for key, value in row["spec"].items():
            self.assertEqual(choice[key], value)
        self.assertEqual(plan["history"]["forecast"]["seconds"], seconds)

    def test_validate_all_candidates_and_keep_single_spec_contract(self):
        for invalid in ([], (), [self.spec, replace(self.spec)], [self.spec, "cpu"],
                        [self.spec, replace(self.cpu, tasks=("a", "c"))],
                        [self.spec, replace(self.cpu, resource="cuda:0")]):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                self.plan(series=invalid)
        self.measure(self.spec, 70., 70.)
        legacy = self.plan(series=self.spec)
        self.assertNotIn("series_candidates", legacy["history"])
        self.assert_winner(legacy, self.spec, 70.)
        self.assert_winner(self.plan(series=(self.spec,)), self.spec, 70.)

    def test_one_snapshot_and_input_order_tie_break_execute_only_the_winner(self):
        self.measure(self.spec, 80., 80.)
        self.measure(self.cpu, 79., 81.)
        with patch.object(_experiment_store, "recent", wraps=_experiment_store.recent) as recent:
            plan = self.plan(series=(self.cpu, self.spec), diagnose=True)
        self.assertEqual(recent.call_count, 1)
        self.assert_winner(plan, self.cpu, 80.)
        self.assert_winner(self.plan(), self.spec, 80.)
        rows = plan["history"]["series_candidates"]
        self.assertEqual([row["spec"]["resource"] for row in rows], ["cpu", "mps"])
        self.assertEqual([row["samples"] for row in rows], [2, 2])
        self.assertTrue(all(row["reason"] == "missing_duration" for row in plan["history"]["coverage"]))
        self.opened.clear()
        self.steps.clear()
        result = self.history.execute(json.loads(json.dumps(plan)), self.fail, open_series=self.worker(80.))
        self.assertTrue(result["quality_ok"])
        self.assertEqual(self.opened, [self.cpu])
        self.assertEqual(self.steps, [("b", ("cpu",), 1), ("a", ("cpu",), 1)])
        self.assertEqual([row["samples"] for row in self.plan()["history"]["series_candidates"]], [2, 3])

    def test_uncertain_fastest_cannot_mask_a_stable_qualifying_series(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            for _ in range(2):
                self.history.run(dict(a=("mps",), b=("mps",)), lambda *_: self.tick(50.))
            self.measure(self.spec, 88., 99.)
            self.measure(self.cpu, 94., 94.)
            for candidates in (self.candidates, self.candidates[::-1]):
                auto = self.plan(series=candidates, payback=Payback(3, 2.))
                self.assert_winner(auto, self.cpu, 94.)
                margins = {r["spec"]["resource"]: r["margin_rejection"]
                           for r in auto["history"]["series_candidates"]}
                self.assertEqual(margins, {"cpu": None, "mps": "uncertain_gain"})
                cost = auto["history"]["payback"]
                self.assertEqual(cost["selected_forecast"]["high_seconds"], 94.)
                self.assertEqual(cost["conservative"]["net_seconds"], 16.)
                self.assert_winner(self.plan(series=candidates, strategy="series"), self.spec, 93.5)
            self.assertEqual(self.plan(min_gain=.06)["selected"], "single")
            self.opened.clear()
            self.history.execute(auto, self.fail, open_series=self.worker(94.))
            self.assertEqual(self.opened, [self.cpu])

    def test_overrides_and_member_rejections_apply_per_candidate(self):
        self.measure(self.spec, 70., 70.)
        self.measure(self.cpu, 80., 80.)
        forced = self.plan(overrides={"a": ("cpu",)})
        self.assert_winner(forced, self.cpu, 80.)
        self.assertEqual(forced["history"]["series_candidates"][0]["rejection"], "override")
        for exclusion in (dict(available=False), dict(quality_ok=False), dict(failure="failed")):
            jobs = dict(self.jobs, a=[RunEstimate(("mps",), **exclusion), RunEstimate(("cpu",))])
            self.assert_winner(self.history.plan(jobs, series=self.candidates), self.cpu, 80.)
        with self.assertRaises(ValueError):
            self.plan(overrides={"unknown": ("cpu",)})

    def test_solo_drift_retires_matching_bases_but_leaves_the_other_device(self):
        specs = [self.spec, replace(self.spec, base="alternate"), self.cpu]
        self.history.run(dict(a=("mps",)), lambda *_: self.tick(40.))
        for i, spec in enumerate(specs):
            self.measure(spec, 60. + i, 60. + i)
        self.history.run(dict(a=("mps",)), lambda *_: self.tick(80.))
        plan = self.plan(series=specs)
        self.assert_winner(plan, self.cpu, 62.)
        self.assertEqual([row["samples"] for row in plan["history"]["series_candidates"]], [0, 0, 2])

    def test_diagnostics_keep_distinct_bases_and_expired_signatures(self):
        alternate = replace(self.spec, base="alternate")
        choices = [self.spec, alternate]
        self.measure(self.spec, 72., 72.)
        self.now += 30.
        self.measure(alternate, 74., 74.)
        plan = self.plan(series=choices, strategy="series", diagnose=True)
        self.assert_winner(plan, self.spec, 72.)
        places = plan["history"]["diagnostics"]["placements"]
        self.assertEqual({(r["base"], r["seconds"]) for r in places},
                         {(self.spec.base, 72.), (alternate.base, 74.)})
        self.now += 31.
        plan = self.plan(series=choices, strategy="series", diagnose=True)
        self.assert_winner(plan, alternate, 74.)
        gap, = plan["history"]["diagnostics"]["measurements"]
        self.assertEqual((gap["mode"], gap["base"], gap["reason"], gap["needed"], gap["expired_records"]),
                         ("run_series", self.spec.base, "expired", 2, 2))

    def test_losing_candidate_is_sealed_and_rechecked_before_dispatch(self):
        self.measure(self.spec, 80., 80.)
        self.now += 30.
        self.measure(self.cpu, 60., 60.)
        plan = self.plan()
        tampered = json.loads(json.dumps(plan))
        tampered["history"]["series_candidates"][0]["seconds"] = 1.
        unopened = Mock()
        with self.assertRaises(ValueError):
            self.history.execute(tampered, self.fail, open_series=unopened)
        self.measure(self.spec, 80.)
        with self.assertRaises(ValueError):
            self.history.execute(plan, self.fail, open_series=unopened)
        current = self.plan()
        self.now += 31.
        self.assert_winner(self.plan(), self.cpu, 60.)
        with self.assertRaises(ValueError):
            self.history.execute(current, self.fail, open_series=unopened)
        unopened.assert_not_called()

    def test_failure_does_not_dispatch_or_retire_the_other_series(self):
        self.measure(self.spec, 80., 80.)
        self.measure(self.cpu, 60., 60.)
        self.opened.clear()
        self.steps.clear()
        report = self.history.execute(self.plan(), self.fail, open_series=self.worker(60., fail="b"))
        self.assertFalse(report["quality_ok"])
        self.assertEqual(self.opened, [self.cpu])
        self.assertEqual(self.steps, [("b", ("cpu",), 1)])
        next_plan = self.plan()
        self.assert_winner(next_plan, self.spec, 80.)
        rows = next_plan["history"]["series_candidates"]
        self.assertEqual([row["samples"] for row in rows], [2, 0])
        self.assertEqual(rows[1]["rejection"], "series_failed")

    def test_load_change_cannot_switch_devices_at_submission(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}) as load:
            self.measure(self.spec, 75., 75.)
            self.measure(self.cpu, 60., 60.)
            clear = self.plan()
            self.assert_winner(clear, self.cpu, 60.)
            load.return_value = {"status": "busy"}
            self.measure(self.spec, 95., 95.)
            self.assert_winner(self.plan(), self.spec, 95.)
            unopened = Mock()
            with self.assertRaisesRegex(ValueError, "CPU load changed"):
                self.history.execute(clear, self.fail, open_series=unopened)
            unopened.assert_not_called()

    def test_missing_series_do_not_dispatch_or_convert_an_ordinary_fallback(self):
        self.measure(self.spec, 60.)
        self.measure(self.cpu, 65.)
        choices = {"manual": dict(a=("cpu",), b=("cpu",))}
        plan = self.plan(fallbacks=choices)
        self.assertIsNone(plan["selected"])
        self.assertIsNone(plan["plans"]["series"])
        self.assertEqual(plan["history"]["series"]["spec"], self.spec._description())
        self.assertEqual(plan["history"]["fallback"]["suggested"], "manual")
        with self.assertRaises(ValueError):
            self.history.execute(plan, self.fail, open_series=self.fail)
        self.history.execute_fallback(plan, lambda *_: self.tick(50.))
        self.assertIsNone(self.plan(strategy="series")["selected"])
        self.measure(self.cpu, 65.)
        valid = self.plan(fallbacks=choices)
        self.assert_winner(valid, self.cpu, 65.)
        self.assertIsNone(valid["history"]["fallback"]["suggested"])
        with self.assertRaises(ValueError):
            self.history.execute_fallback(valid, self.fail)

    def test_whole_series_is_priced_once_against_joint_and_concurrent_work(self):
        self.measure(self.spec, 90., 90.)
        self.measure(self.cpu, 80., 80.)
        joint = dict(a=("cpu", "mps"), b=("cpu", "mps"))
        parallel = dict(a=("mps",), b=("cpu",))
        for _ in range(2):
            self.history.run(joint, lambda *_: self.tick(30.))
            barrier = Barrier(2, action=lambda: self.tick(40.), timeout=5)

            def concurrent(*_):
                barrier.wait()
                return dict(quality_ok=True)

            self.history.run(parallel, concurrent)
        for limit, strategy, seconds in ((1, "joint", 60.), (2, "independent", 40.)):
            plan = self.plan(max_concurrent=limit, reuse_batches=[parallel], payback=Payback(2, 5., "series"))
            self.assertEqual(plan["selected"], strategy)
            self.assertEqual(plan["plans"][strategy]["makespan_seconds"], seconds)
            estimate = plan["history"]["payback"]
            self.assertEqual(estimate["baseline_forecast"]["seconds"], 80.)
            self.assertEqual(estimate["conservative"]["net_seconds"], 2 * (80. - seconds) - 5.)


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class SeriesConfirmationTests(unittest.TestCase):
    setUp = SeriesCandidatesTests.setUp
    worker = SeriesCandidatesTests.worker
    measure = SeriesCandidatesTests.measure
    plan = SeriesCandidatesTests.plan
    assert_winner = SeriesCandidatesTests.assert_winner

    def assert_no_confirmation(self, plan):
        self.assertIsNone(series_confirmation(plan))
        unopened = Mock()
        with self.assertRaises(ValueError):
            self.history.confirm_series(plan, unopened)
        unopened.assert_not_called()

    def test_single_spec_needs_one_existing_observation_and_a_new_plan_after_confirmation(self):
        self.assert_no_confirmation(self.plan(series=self.spec))
        self.measure(self.spec, 80.)
        plan = self.plan(series=self.spec)
        self.assertIsNone(plan["selected"])
        saved = json.dumps(plan, sort_keys=True)
        with patch.object(_experiment_store, "recent", side_effect=AssertionError("unexpected read")):
            advice = series_confirmation(plan)
        self.assertEqual(advice["spec"], self.spec._description())
        self.assertEqual(advice["reason"], "insufficient_samples")
        self.assertEqual(advice["sample_seconds"], 80.)
        self.assertEqual(advice["compatible_seconds"], [68., 92.])
        self.assertIsNone(advice["selected"])
        self.assertIsNone(advice["selected_seconds"])
        self.opened.clear()
        with self.assertRaises(ValueError):
            self.history.execute(plan, self.fail, open_series=self.fail)
        result = self.history.confirm_series(json.loads(saved), self.worker(82.))
        self.assertEqual(result["confirmation"], advice)
        self.assertTrue(result["quality_ok"])
        self.assertEqual(self.opened, [self.spec])
        self.assertEqual(json.dumps(plan, sort_keys=True), saved)
        fresh = self.plan(series=self.spec)
        self.assert_winner(fresh, self.spec, 81.)
        self.assert_no_confirmation(fresh)

    def test_upper_bound_must_clear_the_selected_price_with_a_strict_margin(self):
        self.measure(self.spec, 125., 125.)
        self.measure(self.cpu, 100.)
        # 100 * 1.15 and 125 * (1 - .08) represent the same 115-second limit.
        for margin in (.08, .09):
            self.assert_no_confirmation(self.plan(min_gain=margin))
        plan = self.plan(min_gain=.079)
        advice = series_confirmation(plan)
        self.assertEqual(advice["spec"], self.cpu._description())
        self.assertEqual((advice["selected"], advice["selected_seconds"]), ("series", 125.))
        self.opened.clear()
        self.history.execute(plan, self.fail, open_series=self.worker(125.))
        self.assertEqual(self.opened, [self.spec])
        fresh = self.plan(min_gain=.079)
        report = self.history.confirm_series(fresh, self.worker(100.))
        self.assertEqual(report["confirmation"], advice)
        self.assertEqual(self.opened, [self.spec, self.cpu])
        self.assertEqual(fresh["history"]["series"]["spec"], self.spec._description())
        self.assert_winner(self.plan(), self.cpu, 100.)

    def test_fastest_then_declaration_order_and_failed_confirmation_does_not_retry(self):
        other = replace(self.cpu, base="alternate")
        self.measure(self.spec, 75.)
        self.measure(self.cpu, 60.)
        self.measure(other, 60.)
        for first, second in ((self.cpu, other), (other, self.cpu)):
            plan = self.plan(series=[self.spec, first, second])
            self.assertEqual(series_confirmation(plan)["spec"], first._description())
        self.steps.clear()
        self.opened.clear()
        result = self.history.confirm_series(plan, self.worker(60., fail="b"))
        self.assertFalse(result["quality_ok"])
        self.assertEqual(result["confirmation"]["spec"], other._description())
        self.assertEqual(self.opened, [other])
        self.assertEqual(self.steps, [("b", ("cpu",), 1)])
        after = self.plan(series=[self.spec, other, self.cpu])
        self.assertIsNone(after["selected"])
        self.assertEqual(series_confirmation(after)["spec"], self.cpu._description())
        self.assert_no_confirmation(self.plan(series=other))

    def test_explicit_strategy_override_and_quality_exclusions_block_confirmation(self):
        self.measure(self.spec, 60.)
        self.measure(self.cpu, 100., 100.)
        self.assert_no_confirmation(self.plan(series=None))
        self.assert_no_confirmation(self.plan(strategy="series"))
        self.assert_no_confirmation(self.plan(overrides={"a": ("cpu",)}))
        for flags in (dict(available=False), dict(failure="failed"), dict(quality_ok=False)):
            jobs = dict(self.jobs, a=[RunEstimate(("mps",), **flags), RunEstimate(("cpu",))])
            self.assert_no_confirmation(self.history.plan(jobs, series=self.candidates))

    def test_changed_member_price_or_cpu_profile_blocks_a_pending_candidate(self):
        self.history = replace(self.history, cpu_resources=("cpu",), separate_cpu_load=True)

        def task(*_):
            self.elapsed += 50.
            return dict(quality_ok=True)

        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}) as load:
            self.history.run(dict(a=("cpu",), b=("cpu",)), task)
            self.measure(self.cpu, 60.)
            current = self.plan()
            advice = series_confirmation(current)
            self.assertEqual((advice["selected"], advice["selected_seconds"]), ("single", 100.))
            jobs = dict(self.jobs, a=[RunEstimate(("mps",)), RunEstimate(("cpu",), 70., True)])
            self.assert_no_confirmation(self.history.plan(jobs, series=self.candidates))
            load.return_value = {"status": "busy"}
            unopened = Mock()
            with self.assertRaisesRegex(ValueError, "CPU load changed"):
                self.history.confirm_series(current, unopened)
            unopened.assert_not_called()

    def test_tampering_history_changes_and_expiry_block_the_callback(self):
        self.measure(self.spec, 60.)
        plan = self.plan()
        changed = json.loads(json.dumps(plan))
        changed["history"]["series_candidates"][0]["seconds"] = 1.
        unopened = Mock()
        with self.assertRaises(ValueError):
            series_confirmation(changed)
        with self.assertRaises(ValueError):
            self.history.confirm_series(changed, unopened)
        self.measure(self.cpu, 70.)
        with self.assertRaises(ValueError):
            self.history.confirm_series(plan, unopened)
        current = self.plan()
        self.now += 61.
        with self.assertRaises(ValueError):
            self.history.confirm_series(current, unopened)
        unopened.assert_not_called()
        self.assert_no_confirmation(self.plan())

    def test_drifted_window_uses_only_the_outstanding_new_sample(self):
        # Simulate an older store that still contains the pre-drift measurement.
        key = self.history._key()
        rows = [dict(signature=self.cpu._signature(key), seconds=t, quality_ok=True, retries=0)
                for t in (120., 80.)]
        self.assertTrue(_experiment_store.append(self.history.directory, key, rows))
        advice = series_confirmation(self.plan())
        self.assertEqual((advice["spec"], advice["reason"], advice["sample_seconds"]),
                         (self.cpu._description(), "timing_changed", 80.))
