from dataclasses import replace
import unittest

from forest_p._block_weight_policy import (
    DeltaReceipt, OnlinePolicy, Pilot, RawReceipt, accept_actual, accept_pilot,
)


RAW_BYTES = 79_019_520
WIRE_BYTES = 34_300_000
BLOCK_BYTES = 4 << 20


def raw(phase, rate=78_000_000):
    return RawReceipt(phase, RAW_BYTES, RAW_BYTES + 341, (RAW_BYTES + 341) / rate)


def delta(phase, rate=80_000_000, decoder=.105):
    return DeltaReceipt(phase, RAW_BYTES, WIRE_BYTES, WIRE_BYTES / rate, .065, decoder)


class TestBlockWeightPolicy(unittest.TestCase):
    def test_requires_ack_matched_raw_frame_and_refreshes_at_eight(self):
        empty = OnlinePolicy(RAW_BYTES)
        self.assertEqual(empty.observe(1, delta=delta(0)).decision(1).reason, "await_raw")
        first = empty.observe(1, raw=raw(0))
        self.assertEqual(first.decision(7).action, "pilot")
        self.assertEqual(first.decision(8).reason, "periodic_raw")
        self.assertAlmostEqual(first.decision(1).rate_Bps, 78_000_000)
        for receipt in (raw(2), replace(raw(0), phase=True), replace(raw(0), read_bytes=RAW_BYTES - 1),
                        replace(raw(0), read_bytes=RAW_BYTES + (1 << 20) + 1),
                        replace(raw(0), raw_bytes=RAW_BYTES + 4), replace(raw(0), download_s=float("nan")),
                        replace(raw(0), download_s=5e-324)):
            with self.subTest(receipt=receipt):
                self.assertIs(empty.observe(1, raw=receipt), empty)
        self.assertIs(first.observe(1, raw=raw(0, 500_000_000)), first)
        self.assertIs(empty.observe(1, raw=raw(0), delta=delta(0)), empty)

    def test_optimistic_literal_bound_skips_fast_link_and_uses_two_pilot_blocks(self):
        policy = OnlinePolicy(RAW_BYTES)
        observed = policy.observe(1, raw=raw(0))
        decision = observed.decision(1)
        useful = (Pilot(BLOCK_BYTES, 1_831_015, .0018), Pilot(BLOCK_BYTES, 1_677_380, .0015))
        bad = Pilot(BLOCK_BYTES, BLOCK_BYTES + 4, .0018)
        self.assertEqual(decision.action, "pilot")
        self.assertTrue(accept_pilot(decision, useful))
        self.assertFalse(accept_pilot(decision, (useful[0], bad)))
        self.assertFalse(accept_pilot(decision, useful[:1]))
        self.assertFalse(accept_pilot(decision, (useful[0], replace(useful[1], encode_s=float("inf")))))
        self.assertTrue(accept_actual(decision, WIRE_BYTES, .065))
        self.assertFalse(accept_actual(decision, RAW_BYTES, .065))
        self.assertFalse(accept_actual(decision, WIRE_BYTES, .9))
        fast = policy.observe(1, raw=raw(0, 400_000_000)).decision(1)
        self.assertEqual((fast.action, fast.reason), ("skip", "too_fast"))
        self.assertFalse(accept_pilot(fast, useful))

    def test_positive_delta_reuses_its_cost_and_cannot_extend_raw_lease(self):
        policy = OnlinePolicy(RAW_BYTES).observe(1, raw=raw(0)).observe(2, delta=delta(1))
        decision = policy.decision(2)
        self.assertEqual((decision.action, decision.decode_s), ("reuse", .105))
        self.assertEqual(decision.rate_Bps, 78_000_000)
        self.assertTrue(accept_actual(decision, WIRE_BYTES, .065))
        self.assertEqual(policy.observe(8, delta=delta(7)).decision(8).reason, "periodic_raw")
        old_or_invalid = (delta(0), replace(delta(2), wire_bytes=RAW_BYTES), replace(delta(2), encode_s=0),
                          replace(delta(2), decode_s=float("inf")))
        for receipt in old_or_invalid:
            with self.subTest(receipt=receipt):
                self.assertIs(policy.observe(3, delta=receipt), policy)

    def test_deferral_requires_a_fresh_profitable_pair_and_expires_after_sixteen(self):
        state = OnlinePolicy(RAW_BYTES).observe(1, raw=raw(0)).observe(7, delta=delta(6))
        for phase in range(8, 17):
            prior = state._delta
            state = state.observe(phase, delta=delta(phase - 1))
            ordinary = state.decision(phase)
            self.assertEqual(ordinary.reason, "periodic_raw")
            result = state.defer_periodic_raw(phase, prior, ordinary)
            self.assertEqual(result.reason, "defer_periodic_raw" if phase < 16 else "periodic_raw")
            self.assertEqual(state._raw.phase, 0)

        next_state = state.observe(17, raw=raw(16))
        self.assertEqual(next_state._raw.phase, 16)
        self.assertEqual(next_state.decision(17).reason, "confirmed_cost")

    def test_periodic_deferral_vetoes_unsupported_and_recovered_samples(self):
        previous = OnlinePolicy(RAW_BYTES).observe(1, raw=raw(0)).observe(7, delta=delta(6))
        current = previous.observe(8, delta=delta(7))
        recovered = previous.observe(8, delta=delta(7, 480_000_000))
        slow_decode = previous.observe(8, delta=delta(7, decoder=.9))
        constructor = OnlinePolicy(RAW_BYTES).with_constructor_rate(78_000_000)
        constructor = constructor.observe(6, delta=delta(5)).observe(7, delta=delta(6))
        for state, phase, prior in (
                (current, 8, delta(5)), (current, 8, None), (current, 8, delta(6, decoder=float("nan"))),
                (current.reject(7), 8, previous._delta), (recovered, 8, previous._delta),
                (slow_decode, 8, previous._delta), (constructor, 7, delta(5))):
            with self.subTest(phase=phase, prior=prior, state=state):
                ordinary = state.decision(phase)
                self.assertEqual(ordinary.reason, "periodic_raw")
                self.assertIs(state.defer_periodic_raw(phase, prior, ordinary), ordinary)

    def test_fast_delta_can_veto_but_only_new_raw_can_authorize(self):
        admitted = OnlinePolicy(RAW_BYTES).observe(1, raw=raw(0))
        still_profitable = admitted.observe(2, delta=delta(1, 120_000_000))
        self.assertEqual(still_profitable.decision(2).action, "reuse")
        faster = admitted.observe(2, delta=delta(1, 480_000_000))
        decision = faster.decision(2)
        self.assertEqual((decision.action, decision.reason), ("refresh_raw", "faster_delta_download"))
        self.assertEqual(decision.rate_Bps, 78_000_000)
        self.assertEqual(faster.observe(3, raw=raw(2, 480_000_000)).decision(3).reason, "previous_cost")
        self.assertEqual(faster.observe(3, raw=raw(2)).decision(3).action, "reuse")

    def test_rejection_cools_down_and_new_slower_raw_wakes_immediately(self):
        rejected = OnlinePolicy(RAW_BYTES).observe(1, raw=raw(0)).reject(1)
        self.assertEqual(rejected.decision(2).reason, "cooldown")
        self.assertEqual(rejected.observe(2, raw=raw(1, 72_000_000)).decision(2).reason, "cooldown")
        self.assertEqual(rejected.observe(2, raw=raw(1, 50_000_000)).decision(2).action, "pilot")
        self.assertEqual(rejected.observe(2, delta=delta(1, 40_000_000)).decision(2).reason, "cooldown")
        self.assertEqual(rejected.decision(6).action, "pilot")
        self.assertEqual(rejected.decision(8).action, "refresh_raw")


if __name__ == "__main__":
    unittest.main()
