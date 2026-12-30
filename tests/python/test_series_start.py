"""Use only explicitly submitted batches to start or confirm a series."""

from dataclasses import replace
from importlib.util import find_spec
import json
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_store
from forest_p.experiments import RunEstimate, series_confirmation, series_start

if __package__:
    from . import test_series_candidates as fixture
else:
    import test_series_candidates as fixture


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class SeriesStartTests(unittest.TestCase):
    setUp = fixture.SeriesCandidatesTests.setUp
    plan = fixture.SeriesCandidatesTests.plan
    worker = fixture.SeriesCandidatesTests.worker
    measure = fixture.SeriesCandidatesTests.measure
    tick = fixture.SeriesCandidatesTests.tick

    def advice(self, plan, remaining, action, spec=None):
        with patch.object(_experiment_store, "recent", side_effect=AssertionError("unexpected read")):
            item = series_start(plan, remaining=remaining)
        self.assertEqual((item["action"], item["remaining"], item["selected"]),
                         (action, remaining, plan["selected"]))
        self.assertEqual(item["spec"], spec._description() if spec else None)
        self.assertTrue(item["reason"])
        return item

    def refused(self, plan, remaining=3, *, history=None):
        run, start = Mock(), Mock()
        with self.assertRaises(ValueError):
            (history or self.history).execute_series_start(plan, run, open_series=start, remaining=remaining)
        run.assert_not_called()
        start.assert_not_called()

    def test_only_auto_plans_with_series_and_positive_counts(self):
        plan = self.plan()
        for n in (True, 0, -1, 2., None):
            with self.subTest(n=n), self.assertRaises((TypeError, ValueError)):
                series_start(plan, remaining=n)
        for invalid in (self.plan(series=None), self.plan(strategy="series"), self.plan(strategy="single")):
            with self.assertRaises(ValueError):
                series_start(invalid, remaining=3)
            self.refused(invalid)

    def test_four_submissions_start_compare_confirm_then_execute_once_each(self):
        for remaining, action, spec, seconds in ((4, "first", self.spec, 80.), (3, "compare", self.cpu, 60.),
                                                 (2, "confirm", self.cpu, 60.), (1, "execute", self.cpu, 60.)):
            plan = self.plan()
            item = self.advice(plan, remaining, action, spec)
            self.assertEqual(plan["selected"], "series" if action == "execute" else None)
            self.opened.clear()
            self.steps.clear()
            result = self.history.execute_series_start(json.loads(json.dumps(plan)), self.fail,
                                                       open_series=self.worker(seconds), remaining=remaining)
            self.assertTrue(result["quality_ok"])
            self.assertEqual(result["series_start"], item)
            self.assertEqual(self.opened, [spec])
            self.assertEqual(self.steps, [(name, (spec.resource,), 1) for name in spec.tasks])
        self.assertEqual([r["samples"] for r in self.plan()["history"]["series_candidates"]], [1, 3])

    def test_tail_prefers_confirmation_and_ties_follow_declaration_order(self):
        self.measure(self.cpu, 60.)
        plan = self.plan()
        self.advice(plan, 3, "compare", self.spec)
        for n in (1, 2):
            self.advice(plan, n, "confirm", self.cpu)
        self.advice(self.plan(series=self.cpu), 5, "confirm", self.cpu)
        self.measure(self.spec, 60.)
        for specs in (self.candidates, self.candidates[::-1]):
            self.advice(self.plan(series=specs), 5, "confirm", specs[0])

    def test_selected_series_yields_only_with_time_to_reuse_a_strict_gain(self):
        self.measure(self.spec, 125., 125.)
        self.advice(self.plan(), 20, "execute", self.spec)
        self.measure(self.cpu, 100.)
        # A compatible 115s run ties the 8% switching threshold.
        self.advice(self.plan(min_gain=.08), 3, "execute", self.spec)
        plan = self.plan(min_gain=.079)
        self.advice(plan, 1, "execute", self.spec)
        advice = self.advice(plan, 2, "confirm", self.cpu)
        self.opened.clear()
        result = self.history.execute_series_start(plan, self.fail, open_series=self.worker(102.), remaining=2)
        self.assertEqual(result["series_start"], advice)
        self.assertEqual(result["confirmation"], series_confirmation(plan))
        self.assertEqual(self.opened, [self.cpu])

    def test_ordinary_schedule_keeps_its_callback_and_device_group(self):
        group = ("cpu", "mps")
        self.history.run(dict(a=group, b=group), lambda *_: self.tick(40.))
        plan = self.plan()
        self.assertEqual(plan["selected"], "joint")
        advice = self.advice(plan, 4, "execute")
        run = Mock(side_effect=lambda *_: self.tick(40.))
        result = self.history.execute_series_start(plan, run, open_series=self.fail, remaining=4)
        self.assertEqual(result["series_start"], advice)
        self.assertEqual([call.args for call in run.call_args_list], [("a", group, 1), ("b", group, 1)])

    def test_member_and_override_blocks_are_not_missing_prices(self):
        jobs = dict(self.jobs, a=[RunEstimate(("mps",)), RunEstimate(("cpu",), 40., True)])
        forced = self.history.plan(jobs, series=self.candidates, overrides={"a": ("cpu",)})
        self.advice(forced, 3, "first", self.cpu)
        self.measure(self.cpu, 50.)
        for flag in (dict(available=False), dict(quality_ok=False), dict(failure="bad")):
            jobs = dict(self.jobs, a=[RunEstimate(("mps",), **flag), RunEstimate(("cpu",))])
            self.advice(self.history.plan(jobs, series=self.candidates), 4, "confirm", self.cpu)

    def test_failed_work_never_retries_or_switches_in_the_same_submission(self):
        plan = self.plan(series=self.spec)
        self.advice(plan, 1, "first", self.spec)
        failed = self.history.execute_series_start(plan, self.fail, open_series=self.worker(fail="b"), remaining=1)
        self.assertFalse(failed["quality_ok"])
        self.assertEqual(self.steps, [("b", ("mps",), 1)])
        self.assertEqual(self.opened, [self.spec])
        blocked = self.plan(series=self.spec)
        self.advice(blocked, 3, "unavailable")
        self.refused(blocked)
        self.advice(self.plan(), 3, "first", self.cpu)

    def test_tamper_context_change_and_expiry_require_replanning(self):
        cold = self.plan()
        self.refused(cold, history=replace(self.history, workload="new-data"))
        edited = json.loads(json.dumps(cold))
        edited["history"]["series_candidates"].reverse()
        with self.assertRaises(ValueError):
            series_start(edited, remaining=2)
        self.refused(edited)
        self.measure(self.cpu, 90.)
        self.refused(cold)
        old = self.plan()
        self.now += 61.
        self.refused(old)
        fresh = self.plan()
        self.assertEqual(fresh["history"]["status"], "expired")
        self.advice(fresh, 3, "first", self.spec)

    def test_caller_replacing_plan_during_advice_cannot_switch_dispatch(self):
        from forest_p import _experiment_history
        self.measure(self.spec, 10., 10.)
        self.measure(self.cpu, 12., 12.)
        original = self.plan()
        alternative = self.plan(series=self.cpu)
        advise = _experiment_history._series_start

        def swap(snapshot, remaining):
            decision = advise(snapshot, remaining)
            original.update(alternative)
            return decision

        self.opened.clear()
        with patch.object(_experiment_history, "_series_start", side_effect=swap):
            result = self.history.execute_series_start(original, self.fail, open_series=self.worker(10.), remaining=1)
        self.assertEqual(result["series_start"]["spec"], self.spec._description())
        self.assertEqual(self.opened, [self.spec])

    def test_load_change_and_unreadable_history_do_not_authorize_a_cold_start(self):
        self.history = replace(self.history, cpu_resources=("cpu",))
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}) as load:
            clear = self.plan()
            load.return_value = {"status": "busy"}
            self.refused(clear)
            self.advice(self.plan(), 3, "unavailable")
            load.return_value = {"status": "clear"}
            with patch.object(_experiment_store, "recent", return_value=("unavailable", [])):
                plan = self.plan()
                self.advice(plan, 3, "unavailable")
                self.refused(plan)
