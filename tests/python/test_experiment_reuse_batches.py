"""Opt-in reuse of measured whole batches, with no standalone probes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, call, patch

from forest_p import _cpu_load, _experiment_execution, _experiment_store, _series_execution
from forest_p.experiments import ExperimentHistory, Payback, RunEstimate, SeriesSpec


PAIR = {"a": ("cpu",), "b": ("mps",)}
SINGLE = {"a": ("mps",), "b": ("mps",)}
JOBS = {"a": [RunEstimate(("cpu",)), RunEstimate(("mps",))], "b": [RunEstimate(("mps",))]}


def coverage(plan, mapping=PAIR):
    expected = {name: list(group) for name, group in mapping.items()}
    match, = [row for row in plan["history"]["coverage"] if row["assignments"] == expected]
    return match


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class WholeBatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.engine = ExperimentHistory(Path(temp.name) / "history", "work", "host", max_age_seconds=10.)
        self.elapsed, self.now = 0., 100.
        for hook in (patch("time.time", lambda: self.now),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
                     patch.object(_series_execution, "perf_counter", lambda: self.elapsed)):
            hook.start()
            self.addCleanup(hook.stop)

    def tick(self, seconds, ok=True):
        self.elapsed += seconds
        return dict(quality_ok=ok)

    def concurrent(self, seconds=10., *, size=2, fail=None):
        # Both workers enter before advancing the shared clock once.
        barrier = Barrier(size, action=lambda: self.tick(seconds), timeout=5)

        def run(task, resources, attempt):
            barrier.wait()
            return dict(quality_ok=task != fail)
        return run

    def record(self, *times, mapping=PAIR):
        for seconds in times:
            result = self.engine.run(mapping, self.concurrent(seconds, size=len(mapping)), explain=True)
            self.assertTrue(result["history"]["outcomes"][0]["accepted"])

    def plan(self, jobs=JOBS, batches=(PAIR,), **kwargs):
        return self.engine.plan(jobs, reuse_batches=list(batches), **kwargs)

    def test_requires_whole_disjoint_known_assignments(self):
        jobs = dict(JOBS, c=[RunEstimate(("cuda",))])
        for options, bad in ((jobs, [PAIR]), (JOBS, [SINGLE]), (JOBS, [PAIR, PAIR]), (JOBS, [dict(a=("cpu",))]),
                             (JOBS, [dict(PAIR, a=("other",))]), (JOBS, [dict(PAIR, c=("cuda",))]),
                             (JOBS, PAIR), (JOBS, [None])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.engine.plan(options, reuse_batches=bad)
        self.assertFalse(self.engine.directory.exists())

    def test_two_approved_fallbacks_are_sufficient_without_solo_probes(self):
        with patch.object(_experiment_store, "recent", wraps=_experiment_store.recent) as read:
            cold = self.plan(diagnose=True, inspect_batches=[PAIR], fallbacks={"pair": PAIR})
            read.assert_called_once()
        self.assertFalse(self.engine.directory.exists())
        for needed, duration in ((2, 10.), (1, 11.)):
            row = coverage(cold)
            self.assertTrue(row["whole_batch"])
            self.assertEqual((row["eligible"], row["needed"], row["blocked_by"]), (False, needed, []))
            self.assertIsNone(cold["selected"])
            self.assertEqual(cold["history"]["fallback"]["suggested"], "pair")
            self.assertTrue(self.engine.execute_fallback(cold, self.concurrent(duration))["quality_ok"])
            cold = self.plan(diagnose=True, fallbacks={"pair": PAIR})
        self.assertEqual(cold["selected"], "independent")
        self.assertIsNone(cold["history"]["fallback"]["suggested"])
        self.assertEqual(cold["missing_tasks"], [])
        self.assertEqual(cold["plans"]["independent"]["makespan_seconds"], 10.5)
        self.assertEqual(len(cold["plans"]["independent"]["waves"]), 1)
        row = coverage(cold)
        self.assertEqual((row["eligible"], row["needed"], row["samples"], row["blocked_by"]), (True, 0, 2, []))
        placements = cold["history"]["diagnostics"]["placements"]
        self.assertEqual([p["strategies"] for p in placements], [["independent", "mixed"]])
        self.assertEqual(len(cold["history"]["observations"]), 1)
        for name, resources in PAIR.items():
            solo = coverage(cold, {name: resources})
            self.assertEqual((solo["eligible"], solo["reason"], solo["samples"]), (False, "missing_duration", 0))
        # Inspecting or approving a fallback alone cannot authorize automatic reuse.
        old = self.engine.plan(JOBS, inspect_batches=[PAIR], fallbacks={"pair": PAIR})
        self.assertIsNone(old["selected"])
        self.assertFalse(coverage(old)["eligible"])
        self.assertIsNone(self.engine.plan({"a": JOBS["a"]})["selected"])

    def test_dispatch_executes_once_and_records_only_the_whole_wave(self):
        self.record(10., 11.)
        plan = self.plan(payback=Payback(100, 0.))
        self.assertEqual(plan["history"]["payback"]["status"], "missing_baseline")
        launch = Mock(side_effect=self.concurrent())
        with self.assertRaises(ValueError):
            self.engine.execute(plan, launch, max_workers=1)
        launch.assert_not_called()
        result = self.engine.execute(json.loads(json.dumps(plan)), launch, max_workers=2)
        self.assertTrue(result["quality_ok"])
        self.assertEqual(result["history"]["batches"], 1)
        self.assertCountEqual(launch.call_args_list, [call(t, g, 1) for t, g in PAIR.items()])
        self.assertEqual(coverage(self.plan())["samples"], 3)
        self.assertIsNone(self.engine.plan(JOBS)["selected"])

    def test_complete_solo_history_keeps_legacy_one_sample_rule_only_when_not_opted_in(self):
        self.engine.run(SINGLE, lambda *_: self.tick(10.))
        self.engine.run({"a": ("cpu",)}, lambda *_: self.tick(14.))
        self.record(12.)
        self.assertEqual(self.engine.plan(JOBS)["selected"], "independent")
        self.assertEqual(self.plan()["selected"], "single")
        self.record(12.)
        self.assertEqual(self.plan()["selected"], "independent")

    def test_selects_only_the_named_whole_mapping_and_respects_overrides(self):
        other = dict(a=("mps",), b=("cpu",))
        options = dict(JOBS, b=JOBS["b"] + [RunEstimate(("cpu",))])
        self.record(10., 10.)
        self.record(6., 6., mapping=other)
        restricted = self.plan(options, inspect_batches=[other])
        self.assertEqual(restricted["plans"]["independent"]["makespan_seconds"], 10.)
        self.assertFalse(coverage(restricted, other)["eligible"])
        both = self.plan(options, [PAIR, other])
        self.assertEqual(both["plans"]["independent"]["makespan_seconds"], 6.)
        forced = self.plan(options, [PAIR, other], overrides={"a": ("cpu",)})
        self.assertEqual(forced["plans"]["independent"]["makespan_seconds"], 10.)
        self.assertFalse(coverage(forced, other)["eligible"])
        self.assertTrue(coverage(forced)["eligible"])

    def test_three_tasks_and_a_joint_member_require_mixed_and_all_three_workers(self):
        group = dict(a=("gpu1", "gpu0"), b=("mps",), c=("cpu",))
        jobs = {t: [RunEstimate(resources)] for t, resources in group.items()}
        self.record(10., 11., mapping=group)
        plan = self.plan(jobs, [group])
        self.assertEqual(plan["selected"], "mixed")
        self.assertIsNone(plan["plans"]["independent"])
        self.assertIsNone(self.plan(jobs, [group], max_concurrent=2)["selected"])
        self.assertIsNone(self.plan(jobs, [group], strategy="independent")["selected"])
        self.assertTrue(self.engine.execute(plan, self.concurrent(size=3))["quality_ok"])

    def test_series_remains_a_distinct_comparator_and_limit_fallback(self):
        spec = SeriesSpec(("a", "b"), "mps", "base")
        for _ in range(2):
            self.engine.run_series(spec, lambda _: nullcontext(lambda *_: self.tick(6.)))
        self.record(10., 11.)
        plan = self.plan(series=spec, payback=Payback(2, 0., baseline="series"))
        self.assertEqual(plan["selected"], "independent")
        budget = plan["history"]["payback"]
        self.assertEqual(budget["point"]["net_seconds"], 3.)
        self.assertEqual(budget["conservative"]["net_seconds"], 2.)
        sequential = self.plan(series=spec, max_concurrent=1)
        self.assertEqual(sequential["selected"], "series")
        self.assertEqual(coverage(sequential)["reason"], "concurrency_limit")

    def test_min_gain_and_profile_uncertainty_still_apply(self):
        self.engine.run(SINGLE, lambda *_: self.tick(5.))
        self.record(9.5, 9.5)
        plan = self.plan()
        self.assertEqual((plan["fastest"], plan["selected"]), ("independent", "single"))
        self.assertEqual(self.plan(min_gain=.04)["selected"], "independent")
        self.engine = replace(self.engine, cpu_resources=("cpu",), separate_cpu_load=True)
        with patch.object(_cpu_load, "observe", return_value={"status": "busy"}):
            for _ in range(2):
                self.engine.run(SINGLE, lambda *_: self.tick(5.))
            self.record(8.5, 9.5)
            guarded = self.plan()
            self.assertEqual((guarded["selected"], guarded["reason"]), ("single", "uncertain_gain"))

    def test_load_profiles_never_confirm_each_other_or_survive_a_prelaunch_change(self):
        self.engine = replace(self.engine, cpu_resources=("cpu",), separate_cpu_load=True)
        callback = Mock()
        with patch.object(_cpu_load, "observe", return_value={"status": "busy"}):
            self.record(10.)
        with patch.object(_cpu_load, "observe", return_value={"status": "clear"}):
            self.record(10.)
            self.assertIsNone(self.plan()["selected"])
            self.record(10.)
            plan = self.plan()
            self.assertEqual(plan["selected"], "independent")
        for state in ("busy", "uncertain", "unavailable"):
            with patch.object(_cpu_load, "observe", return_value={"status": state}):
                self.assertIsNone(self.plan()["selected"])
                with self.assertRaises(ValueError):
                    self.engine.execute(plan, callback)
        callback.assert_not_called()

    def test_failure_or_unknown_quality_is_not_equivalent_to_missing_duration(self):
        self.record(10., 10.)
        for opts in (dict(quality_ok=False), dict(seconds=1., quality_ok=False), dict(seconds=1.),
                     dict(available=False), dict(failure="failed")):
            with self.subTest(opts=opts):
                jobs = dict(JOBS, a=[RunEstimate(("cpu",), **opts)])
                plan = self.plan(jobs)
                self.assertIsNone(plan["selected"])
                self.assertFalse(coverage(plan)["eligible"])

    def test_changed_or_failed_solo_cannot_be_hidden_by_the_batch(self):
        solo = {"a": ("cpu",)}
        self.engine.run(solo, lambda *_: self.tick(10.))
        self.record(10., 10.)
        self.assertEqual(self.plan()["selected"], "independent")
        changed = dict(JOBS, a=[RunEstimate(("cpu",), 14., True)])
        self.assertIsNone(self.plan(changed)["selected"])
        self.engine.run(solo, lambda *_: self.tick(14.))
        self.assertIsNone(self.plan()["selected"])
        self.engine.run(solo, lambda *_: self.tick(14., ok=False))
        self.record(10., 10.)
        self.assertIsNone(self.plan()["selected"])

    def test_failed_or_nonoverlapping_work_resets_evidence(self):
        self.record(10., 10.)
        failed = self.engine.execute(self.plan(), self.concurrent(fail="a"))
        self.assertFalse(failed["quality_ok"])
        self.assertIsNone(self.plan()["selected"])
        self.record(10.)
        self.assertIsNone(self.plan()["selected"])
        self.record(10.)
        self.assertEqual(self.plan()["selected"], "independent")
        with patch.object(_experiment_execution, "ThreadPoolExecutor", lambda **_: ThreadPoolExecutor(max_workers=1)):
            serial = self.engine.run(PAIR, lambda *_: self.tick(5.), explain=True)
        self.assertTrue(serial["quality_ok"])
        self.assertEqual(serial["history"]["outcomes"][0]["reason"], "no_overlap")
        self.assertIsNone(self.plan()["selected"])

    def test_timing_drift_and_partial_expiry_require_a_fresh_confirmation(self):
        self.record(10., 10.)
        self.now += 1.
        self.record(15.)
        pending = self.plan()
        self.assertIsNone(pending["selected"])
        self.assertEqual(coverage(pending)["needed"], 1)
        self.now += 1.
        self.record(15.)
        self.now = 111.
        self.assertEqual(self.plan()["selected"], "independent")
        self.now += .001
        self.assertIsNone(self.plan()["selected"])

    def test_seal_and_changed_or_expired_evidence_stop_before_any_callback(self):
        self.record(10., 11.)
        plan = self.plan()
        callback = Mock()
        changed = json.loads(json.dumps(plan))
        coverage(changed)["whole_batch"] = False
        with self.assertRaisesRegex(ValueError, "modified"):
            self.engine.execute(changed, callback)
        self.record(10.)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.engine.execute(plan, callback)
        plan = self.plan()
        self.now += 11.
        with self.assertRaisesRegex(ValueError, "expired"):
            self.engine.execute(plan, callback)
        callback.assert_not_called()
