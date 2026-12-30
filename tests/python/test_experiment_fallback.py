"""Exercise opt-in fallback placement with simulated work and real local history."""
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from forest_p import _cpu_load, _experiment_execution, _experiment_store
from forest_p.experiments import ExperimentHistory, RunEstimate, execute_plan


CPU, GPU = ("cpu",), ("gpu",)
SERIAL = dict(a=GPU, b=GPU)
PAIR = dict(a=CPU, b=GPU)
OPTIONS = dict(primary=SERIAL, pair=PAIR)


def jobs():
    return dict(a=[RunEstimate(CPU), RunEstimate(GPU)], b=[RunEstimate(GPU)])


def load(state):
    values = {"clear": [.2] * 3, "busy": [.8] * 3, "uncertain": [.4] * 3, "unavailable": []}[state]
    return dict(status=state, busy_fractions=values, seconds=.125, logical_cpus=8 if values else 0)


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class FallbackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.history = ExperimentHistory(Path(temp.name) / "cache", "workload", "device",
                                         cpu_resources=CPU, separate_cpu_load=True)
        self.elapsed = 0.
        self.observe = Mock(return_value=load("clear"))
        for hook in (patch.object(_cpu_load, "observe", self.observe),
                     patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed)):
            hook.start()
            self.addCleanup(hook.stop)

    def tick(self, seconds=1., ok=True):
        self.elapsed += seconds
        return dict(quality_ok=ok)

    def simultaneous(self, seconds, *, failed=False):
        # Advance the measured interval once while both callbacks hold their resources.
        barrier = Barrier(2, action=lambda: self.tick(seconds), timeout=3)

        def run(task, resources, attempt):
            barrier.wait()
            return dict(quality_ok=not failed or task == "a")

        return run

    def advice(self, **kwargs):
        return self.history.plan(jobs(), fallbacks=OPTIONS, **kwargs)["history"]["fallback"]

    def test_legacy_plans_do_not_gain_a_fallback_and_execution_is_explicit(self):
        legacy = self.history.plan(jobs())
        self.assertNotIn("fallback", legacy["history"])
        self.assertNotIn("coverage", legacy["history"])
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "No fallback"):
            self.history.execute_fallback(legacy, callback)
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        self.assertIsNone(plan["selected"])
        self.assertEqual(plan["history"]["forecast"]["status"], "missing")
        self.assertFalse(self.history.directory.exists())
        for execute in (self.history.execute, execute_plan):
            with self.assertRaises(ValueError):
                execute(plan, callback)
        callback.assert_not_called()
        result = self.history.execute_fallback(json.loads(json.dumps(plan)), self.simultaneous(7.))
        self.assertEqual(result["selected"], "assigned")
        self.assertEqual(result["fallback"], dict(name="pair", reason="clear_parallel"))
        self.assertEqual(result["history"]["batches"], 1)
        self.assertEqual([r["resources"] for r in result["tasks"]], [["cpu"], ["gpu"]])
        self.assertTrue(result["history"]["outcomes"][0]["accepted"])
        with self.assertRaisesRegex(ValueError, "history changed"):
            self.history.execute_fallback(plan, callback)
        callback.assert_not_called()

    def test_cold_policy_has_no_cost_assumptions_and_unknown_load_blocks_fallback(self):
        for state, name, reason in (("clear", "pair", "clear_parallel"), ("busy", "primary", "busy_cpu"),
                                    ("uncertain", None, "unavailable"), ("unavailable", None, "unavailable")):
            self.observe.return_value = load(state)
            with self.subTest(state=state):
                row = self.advice()
                self.assertEqual((row["suggested"], row["reason"]), (name, reason))
                self.assertTrue(all(c["observed_seconds"] is None for c in row["candidates"].values()))
        plain = replace(self.history, cpu_resources=(), separate_cpu_load=False)
        row = plain.plan(jobs(), fallbacks=OPTIONS)["history"]["fallback"]
        self.assertEqual((row["suggested"], row["reason"]), ("primary", "fixed_order"))
        one = plain.plan(jobs(), fallbacks=dict(pair=PAIR))["history"]["fallback"]
        self.assertEqual((one["suggested"], one["reason"]), ("pair", "only_allowed"))
        self.assertFalse(self.history.directory.exists())

    def test_coverage_union_deduplicates_inspection_without_changing_the_measured_plan(self):
        tasks = jobs()
        tasks["b"].append(RunEstimate(CPU))
        reverse = dict(a=GPU, b=CPU)
        original = self.history.plan(tasks, inspect_batches=[reverse, PAIR])
        self.observe.reset_mock()
        with patch.object(_experiment_store, "recent", wraps=_experiment_store.recent) as read:
            plan = self.history.plan(tasks, inspect_batches=[reverse, dict(b=GPU, a=CPU)], fallbacks=OPTIONS)
            read.assert_called_once()
        self.observe.assert_called_once()
        self.assertEqual(len(plan["history"]["coverage"]), 6)
        self.assertEqual(set(plan["history"].pop("fallback")["candidates"]), set(OPTIONS))
        for item in (plan, original):
            del item["history"]["seal"]
        self.assertEqual(plan, original)

    def test_requires_complete_unique_legal_assignments_and_auto_strategy(self):
        for invalid in ([], {}, True, {"": PAIR}, {42: PAIR}, {"x": []}, {"x": dict(a=CPU)},
                        {"x": dict(PAIR, c=GPU)}, {"x": dict(PAIR, b=CPU)}, {"x": dict(a="cpu", b=GPU)},
                        {"x": PAIR, "y": dict(b=["gpu"], a=["cpu"])}):
            with self.subTest(fallbacks=invalid), self.assertRaises(ValueError):
                self.history.plan(jobs(), fallbacks=invalid)
        tasks = jobs()
        tasks["a"].append(RunEstimate(("gpu", "cpu")))
        with self.assertRaises(ValueError):
            self.history.plan(tasks, fallbacks={"shared": dict(a=("cpu", "gpu"), b=GPU)})
        for strategy in ("single", "joint", "independent", "mixed"):
            with self.subTest(strategy=strategy), self.assertRaisesRegex(ValueError, "auto"):
                self.history.plan(jobs(), fallbacks=OPTIONS, strategy=strategy)
        self.assertFalse(self.history.directory.exists())

    def test_quality_failures_unavailable_resources_and_overrides_cannot_be_bypassed(self):
        for estimate, reason in ((RunEstimate(CPU, available=False), "unavailable"),
                                 (RunEstimate(CPU, quality_ok=False), "quality_failed"),
                                 (RunEstimate(CPU, 1., False), "quality_failed"),
                                 (RunEstimate(CPU, 1.), "unknown_quality"),
                                 (RunEstimate(CPU, failure="timeout"), "failed")):
            with self.subTest(reason=reason):
                tasks = jobs()
                tasks["a"][0] = estimate
                row = self.history.plan(tasks, fallbacks=OPTIONS)["history"]["fallback"]
                self.assertEqual(row["suggested"], "primary")
                self.assertEqual(row["candidates"]["pair"]["rejection"], reason)
                self.assertEqual(row["candidates"]["pair"]["may_fill"], [])
        tasks = jobs()
        tasks["a"][1] = RunEstimate(GPU, 3., True)
        plan = self.history.plan(tasks, overrides=dict(a=GPU), fallbacks=OPTIONS)
        advice = plan["history"]["fallback"]
        self.assertEqual(advice["suggested"], "primary")
        self.assertEqual(advice["candidates"]["pair"]["rejection"], "override")
        self.assertEqual(advice["candidates"]["primary"]["may_fill"], [dict(b=["gpu"])])
        self.assertIsNone(advice["candidates"]["primary"]["observed_seconds"])
        self.assertEqual(advice["candidates"]["primary"]["unknown_batches"], 1)

    def test_stable_parallel_observations_never_substitute_for_missing_solo_timings(self):
        self.history.run(PAIR, self.simultaneous(8.))
        first = self.advice()["candidates"]["pair"]
        self.assertIsNone(first["observed_seconds"])
        self.assertEqual(first["may_fill"], [dict(a=["cpu"], b=["gpu"])])
        self.history.run(PAIR, self.simultaneous(9.))
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        row = plan["history"]["fallback"]
        self.assertEqual((row["suggested"], row["reason"]), ("pair", "observed_batch"))
        self.assertEqual(row["candidates"]["pair"]["observed_seconds"], 8.5)
        self.assertEqual(row["candidates"]["pair"]["may_fill"], [])
        self.assertEqual(plan["missing_tasks"], ["a", "b"])
        self.assertIsNone(plan["selected"])
        self.assertEqual(plan["history"]["coverage"][-1]["blocked_by"], ["a", "b"])
        self.history.run(dict(a=CPU), lambda *_: self.tick(7.))
        self.assertEqual(self.history.plan(jobs(), fallbacks=OPTIONS)["missing_tasks"], ["b"])
        self.history.run(dict(b=GPU), lambda *_: self.tick(6.))
        ready = self.history.plan(jobs(), fallbacks=OPTIONS)
        self.assertEqual(ready["selected"], "independent")
        self.assertEqual(ready["plans"]["independent"]["makespan_seconds"], 8.5)
        self.assertEqual(ready["history"]["fallback"]["reason"], "plan_available")
        self.assertIsNone(ready["history"]["fallback"]["suggested"])
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "No fallback"):
            self.history.execute_fallback(ready, callback)
        callback.assert_not_called()

    def test_multiple_qualified_batches_rank_by_measured_cost_and_discard_timing_changes(self):
        tasks = jobs()
        tasks["b"].append(RunEstimate(CPU))
        reverse = dict(a=GPU, b=CPU)
        choices = dict(a_slow=PAIR, z_fast=reverse)
        for _ in range(2):
            self.history.run(PAIR, self.simultaneous(12.))
            self.history.run(reverse, self.simultaneous(8.))
        fast = self.history.plan(tasks, fallbacks=choices)["history"]["fallback"]
        self.assertEqual((fast["suggested"], fast["reason"]), ("z_fast", "observed_batch"))
        self.history.run(reverse, self.simultaneous(5.))
        changed = self.history.plan(tasks, fallbacks=choices)["history"]["fallback"]
        self.assertEqual(changed["suggested"], "a_slow")
        self.assertEqual(changed["candidates"]["z_fast"]["rejection"], "timing_changed")
        self.assertIsNone(changed["candidates"]["z_fast"]["observed_seconds"])
        self.history.run(reverse, self.simultaneous(5.))
        self.assertEqual(self.history.plan(tasks, fallbacks=choices)["history"]["fallback"]["suggested"], "z_fast")

    def test_changed_explicit_solo_duration_disqualifies_previous_overlap(self):
        self.history.run(dict(a=CPU), lambda *_: self.tick(10.))
        for _ in range(2):
            self.history.run(PAIR, self.simultaneous(9.))
        tasks = jobs()
        tasks["a"][0] = RunEstimate(CPU, 6., True)
        row = self.history.plan(tasks, fallbacks=OPTIONS)["history"]["fallback"]
        self.assertEqual(row["suggested"], "primary")
        self.assertEqual(row["candidates"]["pair"]["rejection"], "member_changed")
        self.assertIsNone(row["candidates"]["pair"]["observed_seconds"])

    def test_failed_pair_cannot_be_selected_again_and_does_not_block_unrelated_serial_work(self):
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        result = self.history.execute_fallback(plan, self.simultaneous(4., failed=True))
        self.assertEqual(result["failed_tasks"], ["b"])
        self.assertEqual(result["history"]["outcomes"][0]["reason"], "failed")
        row = self.advice()
        self.assertEqual(row["suggested"], "primary")
        self.assertEqual(row["candidates"]["pair"]["rejection"], "failed_or_no_overlap")
        self.assertEqual(self.history.plan(jobs(), fallbacks=dict(pair=PAIR))["history"]["fallback"]["reason"],
                         "no_allowed_fallback")

    def test_serial_fallback_saves_stable_batches_in_both_profiles_without_charging_the_checks(self):
        history = replace(self.history, sample_between_batches=True)
        serial = dict(SERIAL, c=GPU)
        tasks = {task: [RunEstimate(GPU)] for task in serial}
        plan = history.plan(tasks, fallbacks=dict(serial=serial))
        states = iter(("clear", "clear", "busy", "busy"))

        def sample():
            self.elapsed += .25
            return load(next(states))

        self.observe.side_effect = sample
        result = history.execute_fallback(plan, lambda name, *_: self.tick(dict(a=2., b=3., c=4.)[name]))
        self.assertEqual(result["makespan_seconds"], 9.5)
        self.assertEqual(result["history"]["sampling_seconds"], .5)
        self.assertEqual(result["history"]["status"], "partial")
        self.assertEqual([r["profile"] for r in result["history"]["outcomes"]], ["clear", None, "busy"])
        self.observe.side_effect = None
        for state, task, seconds in (("clear", "a", 2.), ("busy", "c", 4.)):
            self.observe.return_value = load(state)
            info = history.plan(tasks, fallbacks=dict(serial=serial))["history"]
            entry, = info["observations"]
            self.assertEqual(entry["assignments"], {task: ["gpu"]})
            self.assertEqual(entry["seconds"], seconds)
            candidate = info["fallback"]["candidates"]["serial"]
            self.assertEqual(candidate["unknown_batches"], 2)
            self.assertIsNone(candidate["observed_seconds"])

    def test_retry_keeps_placement_and_final_failure_blocks_both_candidates(self):
        calls = []

        def run(task, resources, attempt):
            calls.append((task, resources, attempt))
            if attempt == 1:
                self.tick(1.)
                raise TimeoutError()
            return self.tick(2., ok=task == "a")

        plan = self.history.plan(jobs(), fallbacks=dict(primary=SERIAL))
        result = self.history.execute_fallback(plan, run, max_retries=1)
        self.assertEqual(calls, [(task, GPU, attempt) for task in ("a", "b") for attempt in (1, 2)])
        self.assertEqual((result["retries"], result["failed_attempts"], result["failed_tasks"]), (2, 3, ["b"]))
        self.assertEqual(result["history"]["outcomes"][1]["failures"], dict(b="quality_failed"))
        info = self.history.plan(jobs(), fallbacks=OPTIONS)["history"]
        good = next(r for r in info["observations"] if "a" in r["assignments"])
        self.assertEqual((good["seconds"], good["retries"]), (3., 1))
        self.assertIsNone(info["fallback"]["suggested"])
        for row in info["fallback"]["candidates"].values():
            self.assertEqual(row["rejection"], "failed_or_no_overlap")
            self.assertEqual(row["may_fill"], [])

    def test_tampering_wrong_context_and_invalid_retries_stop_before_callback(self):
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        callback = Mock()
        for key in ("suggested", "assignments", "parallel", "rejection", "observed_seconds"):
            changed = deepcopy(plan)
            advice = changed["history"]["fallback"]
            if key == "suggested":
                advice[key] = "primary"
            else:
                advice["candidates"]["pair"][key] = dict(assignments=SERIAL, parallel=False,
                                                          rejection="failed", observed_seconds=.01)[key]
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "modified"):
                self.history.execute_fallback(changed, callback)
        with self.assertRaisesRegex(ValueError, "environment"):
            replace(self.history, environment="other").execute_fallback(plan, callback)
        for retries in (-1, True):
            with self.assertRaisesRegex(ValueError, "max_retries"):
                self.history.execute_fallback(plan, callback, max_retries=retries)
        callback.assert_not_called()
        self.assertFalse(self.history.directory.exists())

    def test_load_change_rejects_even_an_accelerator_only_fallback_before_dispatch(self):
        callback = Mock()
        for separate in (True, False):
            history = replace(self.history, separate_cpu_load=separate)
            self.observe.side_effect = [load("clear"), load("busy")]
            plan = history.plan(jobs(), fallbacks=dict(primary=SERIAL))
            self.assertEqual(plan["history"]["fallback"]["suggested"], "primary")
            with self.assertRaisesRegex(ValueError, "CPU load changed"):
                history.execute_fallback(plan, callback)
        callback.assert_not_called()
        self.assertFalse(self.history.directory.exists())

    def test_history_expiry_invalidates_a_previously_offered_fallback(self):
        callback = Mock()
        with patch.object(_experiment_store.time, "time", return_value=100.) as clock:
            self.history.run(dict(a=CPU), lambda *_: self.tick(3.))
            plan = self.history.plan(jobs(), fallbacks=OPTIONS)
            self.assertEqual(plan["history"]["status"], "hit")
            clock.return_value += self.history.max_age_seconds + 1
            with self.assertRaisesRegex(ValueError, "expired"):
                self.history.execute_fallback(plan, callback)
        callback.assert_not_called()

    def test_unreadable_history_cannot_be_mistaken_for_empty_history(self):
        callback = Mock()
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        self.history.directory.write_text("reserved")
        with self.assertRaisesRegex(ValueError, "history changed"):
            self.history.execute_fallback(plan, callback)
        current = self.history.plan(jobs(), fallbacks=OPTIONS)
        self.assertEqual(current["history"]["snapshot"], plan["history"]["snapshot"])
        self.assertEqual(current["history"]["fallback"]["reason"], "unavailable")
        with self.assertRaisesRegex(ValueError, "No fallback"):
            self.history.execute_fallback(current, callback)
        callback.assert_not_called()
        manual = self.history.run(SERIAL, lambda *_: self.tick())
        self.assertTrue(manual["quality_ok"])
        self.assertEqual(manual["history"]["status"], "unavailable")
        self.assertEqual(self.history.directory.read_text(), "reserved")

    def test_disallow_failed_option_even_when_load_change_prevents_history_write(self):
        plan = self.history.plan(jobs(), fallbacks=OPTIONS)
        self.observe.side_effect = [load("clear"), load("busy")]
        r = self.history.execute_fallback(plan, self.simultaneous(3., failed=True))
        self.assertFalse(r["quality_ok"])
        self.assertEqual(r["failed_tasks"], ["b"])
        self.assertEqual(r["history"]["batches"], 0)
        self.observe.side_effect = None
        updated = jobs()
        updated["b"] = [RunEstimate(GPU, quality_ok=False)]
        new = self.history.plan(updated, fallbacks=OPTIONS)
        self.assertIsNone(new["history"]["fallback"]["suggested"])
        callback = Mock()
        with self.assertRaises(ValueError):
            self.history.execute_fallback(new, callback)
        callback.assert_not_called()
