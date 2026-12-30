"""Persisted fallback durations may withdraw an interval preference without voting."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p import _selection_history as history

if __package__:
    from . import test_local_fallback as fixture
else:
    import test_local_fallback as fixture


@fixture.SQLITE
class FallbackFeedbackTests(unittest.TestCase):
    choose = fixture.LocalFallbackTests.choose
    manual = fixture.LocalFallbackTests.manual
    controls = fixture.LocalFallbackTests.controls
    check_budget = fixture.LocalFallbackTests.check_budget

    def setUp(self):
        fixture.LocalFallbackTests.setUp(self)
        self.policy = replace(self.policy, local_fallback="interval")

    def save(self, seconds, rank=1, *, steps=None, source="fallback", **settings):
        self.assertTrue(history.record(self.policy.history_dir, self.key, steps or self.policy.steps, [rank],
                                       source=source, elapsed_seconds=seconds, **settings))

    def check_receipts(self, expected, *, max_age=3600.):
        args = self.policy.history_dir, self.key, self.policy.steps, ((0,), (1,))
        settings = dict(repeats=self.policy.repeats, min_gain=self.policy.min_gain, max_age_seconds=max_age,
                        cached_winner=None, reuse_first_batch=False)
        baseline = history.inspect(*args, **settings)
        for read in (history.inspect, history.inspect_with_calibrations, history.inspect_calibration_samples):
            with self.subTest(reader=read.__name__):
                # An independent request must respect manual resets even without manual_timings.
                feedback = {(9,): [99.]}
                result = read(*args, fallback_timings=feedback, **settings)
                self.assertEqual(baseline, result if read is history.inspect else result[0])
                self.assertEqual(feedback, expected)
        return baseline

    def interval(self, recent, *, veto=False):
        result = self.choose()
        self.check_budget(result, 0 if veto else 1, "fallback_slowdown" if veto else "separated_controls")
        info = result["plan"]["local_fallback"]
        self.assertEqual(info["candidate_ranks"], [1])
        self.assertEqual(info["recent_fallback_seconds"], recent)
        preview = self.choose(preview=True)
        self.assertEqual(preview["plan"]["local_fallback"], info)
        self.assertEqual(preview["fallback_ranks"], result["selected_ranks"])
        self.assertFalse(preview["estimate"]["would_probe"])
        return result

    def test_two_slow_receipts_withdraw_preference_at_exact_margin(self):
        # Fastest rival 10s plus 10s of shared root work requires a strict 1s gain.
        self.policy = replace(self.policy, root_costs_seconds=(10.,))
        self.controls(mps=(10., 11.))
        first = self.interval([])
        self.key = first["history_key"]
        self.assertEqual(first["plan"]["local_fallback"]["required_seconds"], 1.)
        receipt = devices.record_result(self.policy, first, 0., finished=9.5)
        self.assertEqual(receipt["status"], "recorded")
        self.save(12., rank=0)
        self.save(12., steps=128)
        self.save(1., source="target")
        second = self.interval([9.5])
        receipt = devices.record_result(self.policy, second, 0., finished=9.)
        self.assertEqual(receipt["status"], "recorded")
        stopped = self.interval([9.5, 9.], veto=True)
        self.assertEqual(stopped["history"], first["history"])
        self.assertEqual([row["runs"] for row in stopped["history"]["observations"]], [2, 2])
        self.assertIsNone(stopped["history"]["recommended_ranks"])
        self.check_budget(self.choose(local_fallback="auto"), 1, "manual_controls")
        self.check_receipts({(0,): [12.], (1,): [9.5, 9.]})

    def test_only_a_new_manual_control_for_the_same_device_and_steps_resets_feedback(self):
        self.controls()
        self.key = self.choose()["history_key"]
        self.save(8.)
        self.save(9.)
        self.manual("mps", 6.)
        self.save(2., source="manual", steps=128)
        self.interval([8., 9.], veto=True)
        self.check_receipts({(1,): [8., 9.]})
        self.assertEqual(self.manual("cpu", 2.), self.key)
        self.check_receipts({})
        self.assertEqual(self.choose()["source"], "history")

    def test_only_the_last_two_count_and_fast_fallbacks_never_qualify_a_device(self):
        self.key = self.choose()["history_key"]
        for rank in (0, 1):
            for _ in range(3):
                self.save(6. if rank == 0 else 2., rank)
        empty = self.choose()
        self.check_budget(empty, 0, "insufficient_controls")
        self.assertEqual(empty["history"]["observations"], [])
        self.controls()
        self.interval([])
        for elapsed in (7., 8., 3., 9., 2., 10.):
            self.save(elapsed)
        self.check_receipts({(1,): [8., 3., 9., 2., 10.]})
        self.interval([2., 10.])
        self.save(11.)
        self.interval([10., 11.], veto=True)
        self.manual("cpu", 2.)
        self.interval([])

    def test_cross_length_failure_closes_then_reopens_only_post_failure_evidence(self):
        self.controls()
        self.key = self.choose()["history_key"]
        self.save(12., rank=0)
        self.save(0., steps=128, error=RuntimeError())
        self.controls()
        self.save(8.)
        self.save(9.)
        self.assertEqual(self.check_receipts({})["reason"], "recent_failure")
        self.check_budget(self.choose(), 0, "recent_failure")
        trial = dict(seconds=2., candidates=[dict(ranks=[i], setup_seconds=.5, step_seconds=[.1] * 4)
                                             for i in (0, 1)])
        self.save(1., source="measured", steps=128, calibration=trial)
        current = self.check_receipts({(1,): [8., 9.]})
        self.assertEqual([row["runs"] for row in current["observations"]], [2, 2])
        self.interval([8., 9.], veto=True)

    def test_worker_must_start_inside_ttl_and_clock_rollback_clears_feedback(self):
        self.key = self.choose()["history_key"]
        with patch.object(history.time, "time", return_value=1000.):
            self.save(11.)
            self.save(10.)
        with patch.object(history.time, "time", return_value=1050.):
            self.check_receipts({(1,): [10.]}, max_age=60.)
        with patch.object(history.time, "time", return_value=999.):
            self.assertEqual(self.check_receipts({})["reason"], "history_clock_rollback")
