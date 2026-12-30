"""Offline dev51 delivery decisions with SQLite history and deterministic worker timings."""
from contextlib import ExitStack
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from examples import qwen_deliver as queue
from forest_p import _experiment_execution


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class ColdDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.history = queue.ExperimentHistory(self.root / "history", queue.WORKLOAD, "test")
        self.elapsed = 0.
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.clock = stack.enter_context(patch("time.time", return_value=100_000.))
        stack.enter_context(patch.object(_experiment_execution, "perf_counter", side_effect=lambda: self.elapsed))

    def advance(self, duration):
        self.elapsed += duration
        return {"quality_ok": True}

    def unsuccessful(self, *_):
        self.advance(2.)
        return {"quality_ok": False}

    def choose(self, remaining, *, peer=True, mode="learn"):
        return queue.choose(self.history, peer, mode, remaining)

    def at_split(self, remaining, expected_action, duration=10., *, mode="learn", fail=False):
        decision, plan = self.choose(remaining, mode=mode)
        self.assertEqual((decision["action"], decision["chosen"]), (expected_action, "split"))
        # Advance only after both callbacks have entered the execution window.
        barrier = Barrier(2, action=lambda: self.advance(duration), timeout=3.)

        def worker(task, resources, attempt):
            barrier.wait()
            if fail and task == "second":
                raise RuntimeError("helper disconnected")
            return {"quality_ok": True}

        callback = Mock(side_effect=worker)
        report = queue.submit(self.history, decision, plan, callback)
        self.assertCountEqual([call.args for call in callback.call_args_list],
                              [(name, group, 1) for name, group in queue.SPLIT.items()])
        self.assertEqual(report["history"]["status"], "recorded")
        self.assertEqual(report["history"]["batches"], 1)
        self.assertEqual(report["makespan_seconds"], duration)
        self.assertIs(report["quality_ok"], not fail)
        return report

    def test_two_real_submissions_unlock_reuse_without_extra_work(self):
        first = self.at_split(4, "first")
        self.assertEqual(first["fallback"]["name"], "split")
        second = self.at_split(3, "confirm", 11.)
        self.assertEqual(second["confirmation"]["reason"], "insufficient_samples")
        decision, plan = self.choose(2)
        self.assertEqual(decision["predicted_seconds"], 10.5)
        observation, = plan["history"]["observations"]
        self.assertEqual(observation["samples"], 2)
        self.assertEqual(self.at_split(2, "execute")["selected"], "independent")
        self.assertEqual(self.at_split(1, "execute", mode="auto")["selected"], "independent")

    def test_short_horizon_or_no_learning_does_not_start_exploration(self):
        for remaining, mode in ((1, "learn"), (2, "learn"), (4, "auto")):
            with self.subTest(remaining=remaining, mode=mode):
                decision, plan = self.choose(remaining, mode=mode)
                self.assertEqual((decision["action"], decision["chosen"]), ("local", "local"))
                self.assertEqual(plan["history"]["observations"], [])
        self.at_split(3, "first")
        self.assertEqual(self.choose(1)[0]["action"], "local")
        self.assertEqual(self.choose(3, mode="auto")[0]["action"], "local")
        self.assertEqual(self.choose(2)[0]["action"], "confirm")

    def test_drift_is_not_automatically_confirmed_or_retried(self):
        self.at_split(4, "first")
        self.at_split(3, "confirm")
        self.at_split(2, "execute", duration=12.)
        decision, plan = self.choose(5)
        self.assertEqual(queue.batch_confirmation(plan, queue.SPLIT)["reason"], "timing_changed")
        self.assertEqual((decision["action"], decision["chosen"]), ("local", "local"))
        report = queue.submit(self.history, decision, plan, lambda *_: self.advance(9.))
        self.assertEqual([t["resources"] for t in report["tasks"]], [["a"], ["a"]])
        self.assertEqual(self.choose(4)[0]["action"], "execute")

    def test_confirm_only_when_entire_stability_interval_clears_margin(self):
        self.history.run(queue.PLACEMENTS["local"], lambda *_: self.advance(10.))
        self.assertEqual(self.choose(4)[0]["action"], "execute")
        self.at_split(1, "manual", duration=17., mode="split")
        decision, plan = self.choose(3)
        advice = queue.batch_confirmation(plan, queue.SPLIT)
        self.assertTrue(advice["can_beat_selected"])
        self.assertGreater(advice["compatible_seconds"][1], 20. * (1. - plan["min_gain"]))
        self.assertEqual((decision["action"], decision["chosen"]), ("execute", "local"))

    def test_worthwhile_confirmation_requires_a_future_request(self):
        self.history.run(queue.PLACEMENTS["local"], lambda *_: self.advance(10.))
        self.at_split(1, "manual", mode="split")
        self.assertEqual(self.choose(1)[0]["chosen"], "local")
        self.assertEqual(self.choose(4, mode="auto")[0]["chosen"], "local")
        self.at_split(2, "confirm")
        self.assertEqual(self.choose(1)[0]["chosen"], "split")

    def test_failure_does_not_launch_retries_or_an_alternate_job(self):
        self.at_split(4, "first")
        report = self.at_split(3, "confirm", fail=True)
        self.assertEqual(report["failed_tasks"], ["second"])
        self.assertEqual((report["failed_attempts"], report["retries"]), (1, 0))
        self.assertFalse(report["history"]["outcomes"][0]["accepted"])
        decision, plan = self.choose(4)
        self.assertEqual(plan["history"]["observations"][0]["rejection"], "failed_or_no_overlap")
        self.assertEqual((decision["action"], decision["chosen"]), ("local", "local"))

    def test_failed_local_history_stops_automatic_work_but_allows_manual(self):
        self.history.run(queue.PLACEMENTS["local"], self.unsuccessful)
        callback = Mock(side_effect=lambda *_: self.advance(7.))
        for peer in (True, False):
            for mode in ("learn", "auto"):
                decision, plan = self.choose(4, peer=peer, mode=mode)
                self.assertEqual(decision["action"], "stop")
                with self.assertRaises(ValueError):
                    queue.submit(self.history, decision, plan, callback)
        callback.assert_not_called()
        queue.submit(self.history, *self.choose(1, peer=False, mode="local"), callback)
        self.assertEqual(callback.call_count, 2)

    def test_missing_helper_removes_even_a_qualified_split(self):
        self.at_split(3, "first")
        self.at_split(2, "confirm")
        for mode in ("auto", "learn"):
            decision, plan = self.choose(4, peer=False, mode=mode)
            self.assertEqual((decision["action"], decision["chosen"]), ("local", "local"))
            self.assertEqual(plan["history"]["observations"], [])
        report = queue.submit(self.history, decision, plan, lambda *_: self.advance(10.))
        self.assertEqual([t["resources"] for t in report["tasks"]], [["a"], ["a"]])
        for mode in ("remote", "split", "joint"):
            with self.assertRaises(ValueError):
                self.choose(1, peer=False, mode=mode)

    def test_expired_evidence_cannot_be_confirmed_or_reused(self):
        self.at_split(4, "first")
        decision, plan = self.choose(3)
        self.clock.return_value += self.history.max_age_seconds + 1.
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "expired"):
            queue.submit(self.history, decision, plan, callback)
        callback.assert_not_called()
        self.assertEqual(self.choose(3)[0]["action"], "first")
        self.assertEqual(self.choose(1, mode="auto")[0]["chosen"], "local")

    def test_stale_plans_never_start_workers(self):
        stale = [self.choose(1), self.choose(4)]
        self.at_split(4, "first")
        stale.append(self.choose(3))
        self.at_split(3, "confirm")
        stale.append(self.choose(2))
        self.at_split(2, "execute")
        callback = Mock()
        for decision, plan in stale:
            with self.subTest(action=decision["action"]), self.assertRaisesRegex(ValueError, "changed"):
                queue.submit(self.history, decision, plan, callback)
        callback.assert_not_called()

    def test_replanning_local_checks_snapshot_even_without_eligible_plan(self):
        original = type(self.history).plan
        calls = []

        def changed(history, *args, **kwargs):
            calls.append(kwargs["fallbacks"])
            if len(calls) == 2:
                history.run(queue.SPLIT, self.unsuccessful)
            return original(history, *args, **kwargs)

        with patch.object(type(self.history), "plan", changed), self.assertRaisesRegex(ValueError, "changed"):
            self.choose(2)
        self.assertEqual(len(calls), 2)

    def test_plan_mutation_or_changed_environment_prevents_dispatch(self):
        decision, plan = self.choose(3)
        callback = Mock()
        changed = queue.ExperimentHistory(self.history.directory, queue.WORKLOAD, "another-link")
        with self.assertRaisesRegex(ValueError, "environment"):
            queue.submit(changed, decision, plan, callback)
        plan["history"]["fallback"]["candidates"]["split"]["assignments"]["second"] = ["a"]
        with self.assertRaisesRegex(ValueError, "modified"):
            queue.submit(self.history, decision, plan, callback)
        callback.assert_not_called()

    def test_invalid_horizon(self):
        for remaining in (0, -1, 1.5, True, None):
            with self.subTest(remaining=remaining), self.assertRaisesRegex(ValueError, "remaining"):
                self.choose(remaining)

    def test_delivery_error_preserves_receipts_without_resubmitting(self):
        folder = self.root / "failed"
        barrier = Barrier(2, action=lambda: self.advance(10.), timeout=3.)

        def deliver(args, destination, seed, label, hosts):
            barrier.wait()
            if seed == 702:
                raise ValueError("corrupt export")
            return {"seed": seed}

        with (patch.object(queue, "connected", return_value=True),
              patch.object(queue, "deliver", side_effect=deliver) as worker,
              self.assertRaisesRegex(ValueError, "Delivery failed")):
            queue.request(SimpleNamespace(), {"hosts": ["a", "b"]}, "test", folder,
                          self.history.directory, "learn", 701, 4)
        self.assertCountEqual([(c.args[2], c.args[3]) for c in worker.call_args_list],
                              [(701, "single_a"), (702, "single_b")])
        record = json.loads((folder / "request.json").read_text())
        self.assertEqual(record["execution"]["failed_tasks"], ["second"])
        self.assertIn("corrupt export", (folder / "second.error").read_text())
        self.assertEqual(self.choose(3)[0]["chosen"], "local")
