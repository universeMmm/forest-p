"""Check how the controlled M5 experiment distinguishes drift from a scheduled review."""

import unittest
from unittest.mock import Mock

from benchmarks.verify_orchestration import RoutePressure, stable_response


class StableReversalTests(unittest.TestCase):
    def setUp(self):
        self.decisions = [
            {"step": 7, "previous": "fused", "selected": "fused", "challenger_over_incumbent": [2., 2.],
             "revisit_after_steps": 128, "monitored_revisit_after_steps": 512},
            {"step": 150, "previous": "fused", "selected": "native", "reason": "drift"},
        ]
        self.workload = {"drift": {"alarms": [{"step": 134}]}, "selected": {"gelu_mlp": "native"}}
        self.routes = {i: "native" if i in (3, 6, 136) else "fused" for i in range(1, 152)}

    def test_physical_boundaries_and_actual_probe(self):
        evidence, checks = stable_response(self.workload, self.decisions, self.routes, reverse_at=129, offset=1)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(evidence["first_drift_alarm_step"], 135)
        self.assertEqual(evidence["first_native_probe_after_reversal"], 136)
        self.assertEqual(evidence["native_selection_step"], 151)
        self.assertEqual(evidence["steps_from_reversal"], 23)
        self.assertEqual(evidence["scheduled_first_trial_step"], 521)
        self.assertEqual(evidence["fallback_first_trial_step"], 137)
        self.assertEqual(evidence["consecutive_fused_updates_before_reversal"], 122)
        self.assertEqual(evidence["recovery_mechanism"], "drift")

    def test_unlabeled_previous_policy_requires_a_timely_alarm(self):
        del self.decisions[0]["monitored_revisit_after_steps"]
        del self.decisions[1]["reason"]
        self.decisions[0]["revisit_after_steps"] = 512
        _, checks = stable_response(self.workload, self.decisions, self.routes, reverse_at=129, offset=1)
        self.assertTrue(checks["verified_early_switch"])
        self.workload["drift"]["alarms"][0]["step"] = 140
        _, checks = stable_response(self.workload, self.decisions, self.routes, reverse_at=129, offset=1)
        self.assertFalse(checks["verified_early_switch"])

    def test_readback_injection_keeps_real_markers_and_prior_events(self):
        pressure = RoutePressure.__new__(RoutePressure)
        pressure.reverse_at = 11
        pressure.withheld_markers = pressure.withheld_queries = 0
        first, second = Mock(), Mock()
        first.query.return_value = True
        record = Mock(side_effect=[first, second])
        wrapped = pressure.mask_new_markers(record)
        pressure.step = 10
        old = wrapped("device")
        pressure.step = 11
        unread = wrapped("device")
        self.assertIs(old, first)
        self.assertTrue(old.query())
        self.assertIs(unread.marker, second)
        self.assertFalse(unread.query())
        self.assertEqual(record.call_count, 2)
        self.assertEqual((pressure.withheld_markers, pressure.withheld_queries), (1, 1))

    def test_monitor_stale_requires_reason_and_both_deadlines(self):
        self.workload["drift"]["alarms"] = []
        self.decisions[1]["reason"] = "monitor_stale"
        self.routes[136] = "fused"
        self.routes[137] = "native"
        evidence, checks = stable_response(self.workload, self.decisions, self.routes, reverse_at=129, offset=1)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(evidence["recovery_mechanism"], "monitor_stale")
        self.assertFalse(evidence["verified_drift_alarm"])
        self.assertTrue(evidence["verified_stale_monitor_fallback"])
        for reason, probe, switched in (("periodic", 137, 151), ("monitor_stale", 136, 151),
                                       ("monitor_stale", 137, 521), ("monitor_stale", 521, 530)):
            with self.subTest(reason=reason, probe=probe, switched=switched):
                self.decisions[1].update(reason=reason, step=switched - 1)
                routes = {step: "native" if step in (3, 6, probe) else "fused" for step in range(1, switched + 1)}
                evidence, checks = stable_response(self.workload, self.decisions, routes, reverse_at=129, offset=1)
                self.assertFalse(checks["verified_early_switch"])
                self.assertIsNone(evidence["recovery_mechanism"])
