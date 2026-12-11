import unittest
from dataclasses import replace
from types import SimpleNamespace

from forest_p._wide_handoff import bridge_delay, observation_delay, recovered_bridge_delay
from forest_p._wide_uplink import FEW1, HANDOFF_SOURCE, RAW, WideUplink, _Transfer
from forest_p._wide_uplink_policy import Sample


RAW_BYTES = 79_019_520
FEW_BYTES = 66_750_000
CONTEXT = (128, ((4, 8), (4, 8), (4, 8)))
PREVIOUS = Sample(12, FEW1, RAW_BYTES, FEW_BYTES, 1.12, encode_s=.10, decode_s=.15,
                  root_s=2.32, ack_s=3.49, context=CONTEXT, local_ready_s=.20,
                  local_placement=((71, 4), (53, 4)))
FEW = _Transfer(13, FEW1, FEW_BYTES, 64, "da" * 32, decode=.14, ready=2.317, context=CONTEXT,
                local_ready=.196, local_placement=((72, 4), (52, 4)))
RECOVERED = _Transfer(14, RAW, RAW_BYTES, 76, ready=1.04, context=CONTEXT,
                      local_ready=.20, local_placement=((72, 4), (52, 4)))
EARLY_PREVIOUS = replace(PREVIOUS, wire_bytes=66_785_311, publish_s=.62, decode_s=.087464,
                         root_s=.752904, ack_s=1.839258, local_ready_s=.209193,
                         local_placement=((69, 4), (55, 4)))
EARLY_CURRENT = replace(FEW, wire_bytes=66_773_769, decode=.087522, ready=.731083,
                        local_ready=.195071, local_placement=((68, 4), (56, 4)))


class TestWideHandoff(unittest.TestCase):
    def bridge(self, previous=PREVIOUS, current=FEW, **changes):
        inputs = dict(next_mode=RAW, retired_raw_phase=8, retired_raw_delay=2.219,
                      retained_raw_delay=0., retired_raw_slow=True)
        inputs.update(changes)
        return bridge_delay(13, previous, current, **inputs)

    def observe(self, current=RECOVERED, *, phase=14, **changes):
        inputs = dict(bridge_phase=13, bridge_context=CONTEXT, raw_bytes=RAW_BYTES)
        inputs.update(changes)
        return observation_delay(phase, current, **inputs)

    def early(self, previous=EARLY_PREVIOUS, current=EARLY_CURRENT, **changes):
        inputs = dict(next_mode=RAW, retired_raw_phase=8, retired_raw_delay=2.154039,
                      retained_raw_delay=0., retired_raw_slow=True)
        inputs.update(changes)
        return recovered_bridge_delay(13, previous, current, **inputs)

    def test_bridge_uses_corroborated_exposed_wait_and_caps_it_at_retired_raw(self):
        self.assertAlmostEqual(self.bridge(), 1.97)
        self.assertEqual(self.bridge(retired_raw_delay=1.7), 1.7)

    def test_bridge_defers_to_fresh_raw_budget_or_slow_probe_precedence(self):
        for changes in (dict(next_mode=FEW1), dict(retained_raw_delay=1.8),
                        dict(precedence=True), dict(retired_raw_slow=False),
                        dict(retired_raw_phase=7), dict(retired_raw_phase=True),
                        dict(retired_raw_delay=float("nan")), dict(retired_raw_delay=None)):
            with self.subTest(changes=changes):
                self.assertEqual(self.bridge(**changes), 0.)

    def test_bridge_requires_recent_acknowledged_aligned_slow_few(self):
        mismatch = (128, ((4, 8), (4, 8), (4, 9)))
        for previous, current in ((None, FEW), (replace(PREVIOUS, phase=11), FEW),
                                  (replace(PREVIOUS, ack_s=2.0), FEW),
                                  (replace(PREVIOUS, local_placement=None, local_ready_s=None), FEW),
                                  (PREVIOUS, None), (PREVIOUS, replace(FEW, phase=12)),
                                  (PREVIOUS, replace(FEW, context=mismatch)),
                                  (PREVIOUS, replace(FEW, local_placement=((84, 4), (40, 4)))),
                                  (PREVIOUS, replace(FEW, ready=.98)),
                                  (PREVIOUS, replace(FEW, ready=3.6)),
                                  (PREVIOUS, replace(FEW, seal=None))):
            with self.subTest(previous=previous, current=current):
                self.assertEqual(self.bridge(previous, current), 0.)

    def test_early_bridge_uses_only_the_recent_receiver_wait(self):
        self.assertEqual(self.bridge(EARLY_PREVIOUS, EARLY_CURRENT), 0.)
        self.assertAlmostEqual(self.early(), .448490)
        self.assertAlmostEqual(self.early(retired_raw_delay=1.7), .448490)
        self.assertEqual(self.early(PREVIOUS, FEW), 0.)

    def test_link_recheck_stages_the_recovered_source_from_matching_sender_evidence(self):
        link = WideUplink(0, RAW_BYTES, None, handoff=True)
        link.phase = 13
        link.current = EARLY_CURRENT
        link.previous = replace(EARLY_CURRENT, phase=12, wire_bytes=EARLY_PREVIOUS.wire_bytes,
                                decode=EARLY_PREVIOUS.decode_s, ready=EARLY_PREVIOUS.root_s,
                                ack=EARLY_PREVIOUS.ack_s, local_ready=EARLY_PREVIOUS.local_ready_s,
                                local_placement=EARLY_PREVIOUS.local_placement)
        prior = link.previous
        evidence = [prior.phase, FEW1, prior.wire_bytes, prior.count, prior.seal,
                    EARLY_PREVIOUS.publish_s, EARLY_PREVIOUS.encode_s, None]
        result = SimpleNamespace(mode=RAW, reason="link_recheck")
        retired = SimpleNamespace(phase=8, elapsed_s=2.154039, slow=True)
        altered = evidence.copy()
        altered[4] = "fa" * 32
        self.assertEqual(link.prepare_handoff(13, altered, result, retired, 0., precedence=False),
                         (None, None, False))
        record, followup, sample = link.prepare_handoff(13, evidence, result, retired, 0., precedence=False)
        self.assertEqual(record["source"], HANDOFF_SOURCE)
        self.assertIs(record["recovered"], True)
        self.assertAlmostEqual(record["seconds"], .448490)
        self.assertEqual(followup, (13, CONTEXT))
        self.assertTrue(sample)
        self.assertFalse(link.force_raw_sample)

    def test_early_bridge_requires_material_recovery_and_remaining_network_wait(self):
        self.assertEqual(self.early(retired_raw_delay=.74), 0.)
        for local, wait, retired in ((.13, .30, .55), (.10, .29, 2.15), (.50, .45, 2.15)):
            previous = replace(EARLY_PREVIOUS, local_ready_s=local,
                               root_s=local + EARLY_PREVIOUS.decode_s + wait)
            current = replace(EARLY_CURRENT, local_ready=local,
                              ready=local + EARLY_CURRENT.decode + wait)
            with self.subTest(local=local, wait=wait, retired=retired):
                self.assertEqual(self.early(previous, current, retired_raw_delay=retired), 0.)

    def test_early_bridge_leaves_near_boundary_placement_to_the_solver(self):
        prior = replace(EARLY_PREVIOUS, local_ready_s=.198, root_s=.198 + EARLY_PREVIOUS.decode_s + .427)
        current = replace(EARLY_CURRENT, local_ready=.2002, ready=.2002 + EARLY_CURRENT.decode + .3987)
        self.assertAlmostEqual(self.early(prior, current), .3987)

    def test_early_bridge_rejects_singletons_changes_and_conflicting_observations(self):
        mismatch = (128, ((4, 8), (4, 8), (4, 9)))
        for previous, current in ((None, EARLY_CURRENT),
                                  (replace(EARLY_PREVIOUS, phase=11), EARLY_CURRENT),
                                  (replace(EARLY_PREVIOUS, ack_s=.7), EARLY_CURRENT),
                                  (EARLY_PREVIOUS, replace(EARLY_CURRENT, context=mismatch)),
                                  (EARLY_PREVIOUS, replace(EARLY_CURRENT, local_placement=((79, 4), (45, 4)))),
                                  (EARLY_PREVIOUS, replace(EARLY_CURRENT, ready=.94))):
            with self.subTest(previous=previous, current=current):
                self.assertEqual(self.early(previous, current), 0.)
        for changes in (dict(retired_raw_phase=7), dict(retained_raw_delay=1.1),
                        dict(retired_raw_slow=False), dict(next_mode=FEW1), dict(precedence=True)):
            with self.subTest(changes=changes):
                self.assertEqual(self.early(**changes), 0.)

    def test_recovery_uses_fresh_raw_wait_at_restored_capacity(self):
        self.assertAlmostEqual(self.observe(), .84)
        next_raw = replace(RECOVERED, phase=15, ready=1.08)
        self.assertAlmostEqual(self.observe(next_raw, phase=15), .88)
        slow_raw = replace(RECOVERED, ready=2.76)
        self.assertAlmostEqual(self.observe(slow_raw), 2.56)

    def test_recovery_stops_when_fast_or_when_bridge_expires(self):
        self.assertEqual(self.observe(replace(RECOVERED, ready=.30)), 0.)
        self.assertEqual(self.observe(replace(RECOVERED, ready=.58)), 0.)
        self.assertEqual(self.observe(replace(RECOVERED, phase=16), phase=16), 0.)
        self.assertEqual(self.observe(FEW, phase=13), 0.)
        self.assertEqual(self.observe(precedence=True), 0.)
        self.assertEqual(self.observe(bridge_phase=None), 0.)

    def test_recovery_ignores_missing_or_malformed_current_workload(self):
        incomplete = (128, ((4, None), (4, None), (4, None)))
        for current, context in ((None, CONTEXT), (RECOVERED, None), (RECOVERED, (127, CONTEXT[1])),
                                 (replace(RECOVERED, local_placement=((71, 4), (52, 4))), CONTEXT),
                                 (replace(RECOVERED, context=incomplete), incomplete),
                                 (replace(RECOVERED, wire_bytes=FEW_BYTES), CONTEXT),
                                 (replace(RECOVERED, ready=float("inf")), CONTEXT),
                                 (replace(RECOVERED, count=True), CONTEXT)):
            with self.subTest(current=current, context=context):
                self.assertEqual(self.observe(current, bridge_context=context), 0.)


if __name__ == "__main__":
    unittest.main()
