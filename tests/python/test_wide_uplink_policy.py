import unittest
from dataclasses import replace

from forest_p._wide_uplink_policy import FEW1, RAW, OnlinePolicy, Sample, supported_size


RAW_BYTES = 79_019_520
FEW_BYTES = 66_750_000
COUNTS = (48, 48, 32)
HOME = ((76, 4), (48, 4))
REBALANCED = ((72, 4), (52, 4))


def sample(phase, mode, raw_root=2.81, few_root=2.34, *, context=COUNTS):
    if mode == RAW:
        # Native sender publication alternates with look-ahead. The absolute
        # root clock remains comparable between modes in the same regime.
        return Sample(phase, RAW, RAW_BYTES, RAW_BYTES, (1.75, 2.65)[phase % 2],
                      root_s=raw_root, context=context,
                      raw_transfer_s=2.63 if phase % 2 else None, ack_s=raw_root + 1.15)
    return Sample(phase, FEW1, RAW_BYTES, FEW_BYTES, 1.12, .094, .15,
                  root_s=few_root, context=context, ack_s=few_root + 1.15)


def observe(states, phases, make_sample=sample, *, context=None, eligible=True):
    for phase in phases:
        # A decision at phase p grants p+1. Its evidence is from p-1,
        # whose transfer was selected by the phase p-2 decision.
        mode = states[phase - 2].mode if phase >= 2 else RAW
        prior = make_sample(phase - 1, mode) if phase else None
        policy = states[-1] if states else OnlinePolicy(RAW_BYTES)
        states.append(policy.advance(phase, prior, context=context, eligible=eligible))


class TestOnlinePolicy(unittest.TestCase):
    def test_frame_size_matches_wide_fp32_bounds(self):
        for size in (64 << 20, (128 << 20) + 4, RAW_BYTES - 1, True, float(RAW_BYTES)):
            self.assertFalse(supported_size(size))
            with self.assertRaises(ValueError):
                OnlinePolicy(size)
        self.assertTrue(supported_size((64 << 20) + 4))
        self.assertTrue(supported_size(128 << 20))

    def test_promotes_only_after_acknowledged_paired_bracket_and_reviews(self):
        states = []
        observe(states, range(18))
        self.assertEqual([state.mode for state in states[:6]], [RAW, RAW, FEW1, RAW, RAW, FEW1])
        self.assertEqual(states[4].reason, "await_raw_confirmation")
        self.assertTrue(all(state.mode == FEW1 for state in states[5:9]))
        self.assertEqual(states[9].reason, "lease_raw_review")
        self.assertEqual([state.mode for state in states[9:12]], [RAW, RAW, RAW])
        self.assertEqual(states[12].reason, "renewed_lease")

    def test_ignores_sender_head_start_when_root_ready_is_slower(self):
        states = []

        def slower(phase, mode):
            return sample(phase, mode, raw_root=1.10, few_root=1.19)

        observe(states, range(27), slower)
        self.assertEqual([state.phase for state in states if state.mode == FEW1], [2, 14, 26])
        self.assertEqual(states[4].reason, "no_gain")

    def test_rejects_gain_if_two_raw_sides_are_from_different_regimes(self):
        states = []

        def fast_bridge(phase, mode):
            return sample(phase, mode, raw_root=2.81 if phase < 4 else 1.1)

        observe(states, range(10), fast_bridge)
        self.assertEqual(states[4].reason, "await_raw_confirmation")
        self.assertEqual(states[5].reason, "missing_reference")
        self.assertEqual([state.phase for state in states if state.mode == FEW1], [2])

    def test_reconsiders_congestion_and_stops_after_recovery(self):
        states = []

        def changing_link(phase, mode):
            if 4 <= phase < 14:
                return sample(phase, mode)
            return sample(phase, mode, raw_root=1.05, few_root=1.15)

        observe(states, range(22), changing_link)
        self.assertEqual(states[4].reason, "no_gain")
        self.assertEqual(states[6].reason, "cost_supported_probe")
        self.assertEqual(states[9].reason, "profitable_lease")
        self.assertTrue(all(state.mode == RAW for state in states[14:19]))

    def test_slower_confirmation_retains_old_regime_and_reprobes_with_a_fresh_bracket(self):
        def slower_bracket(phase, mode):
            if 4 <= phase < 14:
                return sample(phase, mode)
            return sample(phase, mode, raw_root=.92, few_root=.76)

        states = []
        observe(states, range(17), slower_bracket)
        self.assertEqual(states[4].reason, "await_raw_confirmation")
        self.assertEqual((states[5].mode, states[5].reason), (RAW, "slower_raw_bracket"))
        self.assertEqual((states[6].mode, states[6].reason), (FEW1, "cost_supported_probe"))
        self.assertEqual([state.mode for state in states[7:10]], [RAW, RAW, FEW1])
        self.assertEqual(states[9].reason, "profitable_lease")
        self.assertEqual([state.mode for state in states[13:16]], [RAW, RAW, RAW])

    def test_slower_confirmation_does_not_reprobe_a_spike_or_an_expensive_codec(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                def slow_sample(phase, mode):
                    slower = phase == 4 or persistent and phase > 4
                    observed = sample(phase, mode, raw_root=2.85 if slower else .92, few_root=.76)
                    return replace(observed, encode_s=.70) if persistent and mode == FEW1 else observed

                states = []
                observe(states, range(13), slow_sample)
                self.assertEqual(states[5].reason, "slower_raw_bracket")
                self.assertTrue(all(state.mode == RAW for state in states[5:]))

    def test_faster_gradient_cannot_hide_slower_application(self):
        # The measured gradient arrives 470 ms earlier, but the complete
        # exchange costs more after the weight broadcast and application ACK.
        def slow_ack(phase, mode):
            observed = sample(phase, mode)
            return replace(observed, ack_s=4.05) if mode == FEW1 else observed

        states = []
        observe(states, range(9), slow_ack)
        self.assertEqual(states[4].reason, "no_ack_gain")
        self.assertEqual([state.phase for state in states if state.mode == FEW1], [2])

    def test_periodic_weight_refresh_preserves_a_lease_until_its_existing_review(self):
        def refresh(phase, mode):
            observed = sample(phase, mode)
            if phase == 7:
                return replace(observed, ack_s=4.05, periodic_weight_refresh=True)
            return observed

        states = []
        observe(states, range(10), refresh)
        before, deferred, review = states[7:10]
        self.assertEqual((deferred.mode, deferred.reason), (FEW1, "weight_refresh_ack_deferred"))
        self.assertIs(deferred._wide, before._wide)
        self.assertIs(deferred._reference, before._reference)
        self.assertEqual(deferred._until, before._until)
        self.assertEqual((review.mode, review.reason), (RAW, "lease_raw_review"))

    def test_periodic_weight_refresh_does_not_excuse_a_slow_gradient_or_admit_a_trial(self):
        states = []
        observe(states, range(9))
        lease = states[7]
        wide = replace(sample(7, FEW1, few_root=2.30), ack_s=4.05, periodic_weight_refresh=True)
        # The first reference loses on ACK only. The second catches a
        # late gradient even though the first comparison's gradient wins.
        raw = replace(lease._reference[0], root_s=2.32)
        lease = replace(lease, _reference=(*lease._reference, raw))
        stopped = lease.advance(8, wide)
        self.assertEqual((stopped.mode, stopped.reason), (RAW, "no_gain"))

        trial = states[3]
        slow_trial = replace(sample(3, FEW1), ack_s=4.05, periodic_weight_refresh=True)
        rejected = trial.advance(4, slow_trial)
        self.assertEqual((rejected.mode, rejected.reason), (RAW, "no_ack_gain"))

    def test_weight_refresh_cannot_defer_consecutive_samples_or_the_review_boundary(self):
        states = []
        observe(states, range(9))
        first = replace(sample(7, FEW1), ack_s=4.05, periodic_weight_refresh=True)
        second = replace(first, phase=8)

        expired = states[8].advance(9, second)
        self.assertEqual((expired.mode, expired.reason), (RAW, "no_ack_gain"))
        extended = replace(states[7], _until=10)
        held = extended.advance(8, first)
        self.assertEqual(held.reason, "weight_refresh_ack_deferred")
        rejected = held.advance(9, second)
        self.assertEqual((rejected.mode, rejected.reason), (RAW, "no_ack_gain"))

    def test_probe_must_beat_the_best_adjacent_ack(self):
        def jitter(phase, mode):
            observed = sample(phase, mode)
            if phase == 1:
                return replace(observed, root_s=2.80, ack_s=4.10)
            if phase == 2:
                return replace(observed, root_s=2.85, ack_s=3.82)
            if mode == FEW1:
                return replace(observed, ack_s=3.75)
            return observed

        states = []
        observe(states, range(7), jitter)
        self.assertEqual(states[4].reason, "no_ack_gain")
        self.assertEqual([state.phase for state in states if state.mode == FEW1], [2])

    def test_evidence_is_immutable_ordered_and_matched_to_actual_grant(self):
        states = []
        observe(states, range(4))
        previous = states[-1]
        with self.assertRaisesRegex(ValueError, "Out of order"):
            previous.advance(5)
        for invalid in (None, sample(3, RAW), sample(2, FEW1),
                        replace(sample(3, FEW1), encode_s=float("nan")),
                        replace(sample(3, FEW1), raw_transfer_s=1.0),
                        replace(sample(3, FEW1), ack_s=None),
                        replace(sample(3, FEW1), ack_s=1.0),
                        replace(sample(3, FEW1), ack_s=1 << 2000)):
            with self.subTest(invalid=invalid):
                rejected = previous.advance(4, invalid)
                self.assertEqual(rejected.mode, RAW)
                self.assertEqual(rejected.reason, "missing_receipt")
                self.assertEqual(previous.phase, 3)

    def test_incompressible_and_incompatible_context_exit(self):
        for changes, reason in (({"wire_bytes": RAW_BYTES + 60}, "insufficient_reduction"),
                                ({"context": (64, 32, 32)}, "context_changed")):
            with self.subTest(changes=changes):
                states = []
                observe(states, range(4))
                settled = states[-1].advance(4, replace(sample(3, FEW1), **changes))
                self.assertEqual(settled.reason, reason)
                self.assertEqual(settled.mode, RAW)

    def test_next_allocation_change_ends_lease_and_preserves_probe_backoff(self):
        previous, next_counts = COUNTS, (52, 48, 28)
        states = []
        observe(states, range(6), context=previous)
        self.assertEqual(states[-1].mode, FEW1)
        observe(states, range(6, 7), context=next_counts)
        self.assertEqual(states[-1].reason, "context_changed")
        self.assertEqual(states[-1].mode, RAW)

        # Returning to the same context a few steps later must not erase the
        # already-spent trial when unstable membership recurs.
        observe(states, range(7, 8), context=next_counts, eligible=False)
        observe(states, range(8, 9), context=previous)
        observe(states, range(9, 16), context=previous)
        self.assertTrue(all(state.mode == RAW for state in states[6:14]))
        self.assertEqual(states[14].mode, FEW1)

    def test_small_network_dominated_local_redistribution_can_confirm(self):
        def rebalanced(phase, mode):
            placement = (HOME, REBALANCED)[phase % 2]
            local = (.24, .31)[phase % 2]
            return replace(sample(phase, mode), local_ready_s=local, local_placement=placement)

        states = []
        observe(states, range(10), rebalanced)
        self.assertEqual([state.mode for state in states[:6]], [RAW, RAW, FEW1, RAW, RAW, FEW1])
        self.assertEqual(states[5].reason, "profitable_lease")

    def test_local_work_reduction_must_be_charged_to_both_gates(self):
        for wide_ready, wide_ack, expected_reason in ((2.70, 3.50, "no_gain"), (2.34, 3.78, "no_ack_gain")):
            with self.subTest(wide_ready=wide_ready, wide_ack=wide_ack):
                def local_advantage(phase, mode):
                    observed = sample(phase, mode)
                    if mode == FEW1:
                        return replace(observed, local_ready_s=.18, local_placement=REBALANCED,
                                       root_s=wide_ready, ack_s=wide_ack)
                    return replace(observed, local_ready_s=.27, local_placement=HOME)

                states = []
                observe(states, range(7), local_advantage)
                self.assertEqual(states[4].reason, expected_reason)
                self.assertEqual(states[4].mode, RAW)

    def test_changed_placement_requires_network_bound_work_and_two_caps_per_lane(self):
        for changed, raw_ready, wide_ready in ((REBALANCED, 1.10, .95), (((86, 4), (38, 4)), 2.81, 2.34)):
            with self.subTest(changed=changed, raw_ready=raw_ready):
                def different_work(phase, mode):
                    placement = changed if mode == FEW1 else HOME
                    observed = sample(phase, mode, raw_root=raw_ready, few_root=wide_ready)
                    return replace(observed, local_ready_s=.25, local_placement=placement)

                states = []
                observe(states, range(7), different_work)
                self.assertEqual(states[4].reason, "local_work_changed")
                self.assertEqual(states[4].mode, RAW)

    def test_raw_bracket_cannot_drift_through_pairwise_rebalances(self):
        def drift(phase, mode):
            # Three nearby allocations in order differ by only one or two
            # batches, but the ends would attribute ten rows of redistribution
            # to the same trial.
            placement = {0: HOME, 1: REBALANCED, 2: ((66, 4), (58, 4))}.get(phase, HOME)
            return replace(sample(phase, mode), local_ready_s=.25, local_placement=placement)

        states = []
        observe(states, range(7), drift)
        self.assertEqual(states[2].mode, FEW1)
        self.assertEqual(states[4].reason, "missing_reference")
        self.assertEqual(states[4].mode, RAW)


if __name__ == "__main__":
    unittest.main()
