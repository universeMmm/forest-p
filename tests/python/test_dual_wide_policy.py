from dataclasses import replace
import unittest

from forest_p._dual_wide_policy import FEW2, RAW, OnlinePolicy, Sample
from forest_p._uplink_dispatch import Dispatch, Receipt, RootClock


BYTES = 79_019_520
CONTEXT = (128, 8, (4, 4, 4, 4, 4))


def sample(phase, mode, **changes):
    encoded = mode == FEW2
    values = dict(
        phase=phase,
        mode=mode,
        wire_bytes=(int(.84 * BYTES), int(.85 * BYTES)) if encoded else (BYTES, BYTES),
        publish_s=(1.65, 1.70) if encoded else (1.95, 2.10),
        encode_s=(.05, .06) if encoded else (0., 0.),
        decode_s=(.03, .035) if encoded else (0., 0.),
        root_s=1.70 if encoded else 2.10,
        ack_s=2.20 if encoded else 2.50,
        context=CONTEXT,
        max_compute_s=.10,
        local_ready_s=.13,
    )
    return Sample(**(values | changes))


class JointPolicyTests(unittest.TestCase):
    def trace(self, steps=11, change=None):
        policy = OnlinePolicy(BYTES)
        planned, reasons, history = [RAW], [], []
        for phase in range(steps):
            receipt = sample(phase - 1, planned[phase - 1]) if phase else None
            if change is not None:
                receipt = change(phase, receipt)
            staged = policy.advance(phase, receipt, context=CONTEXT)
            self.assertEqual(policy.phase, phase - 1)
            planned.append(staged.mode)
            reasons.append(staged.reason)
            history.append(staged)
            policy = staged
        return planned, reasons, history

    def test_probe_lease_and_periodic_raw_bracketing(self):
        planned, reasons, _ = self.trace()
        self.assertEqual(planned, [RAW, RAW, RAW, FEW2, RAW, RAW, FEW2, FEW2, FEW2, RAW, RAW, FEW2])
        self.assertEqual(reasons[2:6], ["trial_granted", "await_trial_receipt", "await_raw_recheck", "lease_granted"])
        self.assertEqual(reasons[8:11], ["lease_raw_review", "await_renewal_recheck", "lease_granted"])

    def test_joint_trial_brackets_a_faster_raw_application_tail(self):
        for faster_at, bridge_reason in ((2, "await_trial_receipt"), (3, "await_trial_after_ack_tail_change")):
            with self.subTest(faster_at=faster_at):
                def receipt(phase, entry):
                    if 0 < phase < faster_at:
                        return replace(entry, ack_s=4.0, local_ready_s=.21)
                    if phase:
                        return replace(entry, local_ready_s=.165 if entry.mode == RAW else .145)
                    return entry

                planned, reasons, _ = self.trace(6, receipt)
                self.assertEqual(planned, [RAW, RAW, RAW, FEW2, RAW, RAW, FEW2])
                self.assertEqual(reasons[2:], ["trial_granted", bridge_reason, "await_raw_recheck", "lease_granted"])

    def test_shifted_application_tail_requires_actual_codec_gain_and_a_fresh_slow_raw(self):
        cases = (
            (4, {"root_s": 2.08}, "no_receive_gain"),
            (4, {"ack_s": 2.55}, "no_ack_gain"),
            (5, None, "missing_receipt"),
            (5, {"root_s": .30, "ack_s": .42, "publish_s": (.05, .06)}, "raw_recheck_rejected"),
        )
        for at, changes, reason in cases:
            with self.subTest(reason=reason):
                def receipt(phase, entry):
                    if phase in (1, 2):
                        return replace(entry, ack_s=4.0)
                    if phase == at:
                        return replace(entry, **changes) if changes is not None else None
                    return entry

                planned, reasons, _ = self.trace(6, receipt)
                self.assertEqual(reasons[3], "await_trial_after_ack_tail_change")
                self.assertEqual(reasons[at], reason)
                self.assertEqual(planned[4:], [RAW, RAW, RAW])

    def test_joint_trial_rechecks_only_two_fresh_comparable_shared_slow_raw_frames(self):
        state = OnlinePolicy(BYTES, per_peer=True).advance(0, context=CONTEXT)
        for phase, local_ready in enumerate((.20, .209, .165), 1):
            state = state.advance(phase, sample(phase - 1, RAW, local_ready_s=local_ready), context=CONTEXT)

        coded = sample(3, FEW2, local_ready_s=.148)
        unfavorable = replace(coded, ack_s=2.49)
        rejected = state.advance(4, unfavorable, context=CONTEXT)
        self.assertEqual((rejected.reason, rejected.grant_mask), ("no_ack_gain", 0))
        collecting = state.advance(4, coded, context=CONTEXT)
        self.assertEqual((collecting.reason, collecting.grant_mask), ("await_post_trial_raw_pair", 0))

        first = sample(4, RAW, local_ready_s=.155)
        checking = collecting.advance(5, first, context=CONTEXT)
        self.assertEqual((checking.reason, checking.grant_mask), ("await_second_post_trial_raw", 0))
        for phase, pending in ((5, collecting), (6, checking)):
            raw = replace(first, phase=phase - 1)
            cases = (
                (None, "missing_receipt"),
                (replace(raw, context=(256, 16)), "missing_receipt"),
                (replace(raw, root_s=.30, ack_s=.42, publish_s=(.05, .06)), "raw_recheck_rejected"),
                (replace(raw, publish_s=(.03, 2.10)), "raw_recheck_rejected"),
            )
            for receipt, reason in cases:
                with self.subTest(phase=phase, receipt=receipt):
                    denied = pending.advance(phase, receipt, context=CONTEXT)
                    self.assertEqual((denied.reason, denied.grant_mask), (reason, 0))

        second = replace(first, phase=5)
        unstable = checking.advance(6, replace(second, publish_s=(2.49, 2.10)), context=CONTEXT)
        self.assertEqual((unstable.reason, unstable.grant_mask), ("raw_recheck_rejected", 0))
        confirmed = checking.advance(6, second, context=CONTEXT)
        self.assertEqual((confirmed.reason, confirmed.grant_mask), ("lease_granted", 3))
        self.assertEqual(confirmed.recheck_fast_raw(.23).grant_mask, 0)

    def test_fast_receive_and_unstable_raw_do_not_probe(self):
        for variant in (dict(root_s=.45, ack_s=.55, publish_s=(.40, .43)), dict(ack_s=4.0)):
            with self.subTest(variant=variant):
                planned, _, _ = self.trace(3, lambda p, s: replace(s, **variant) if p == 2 else s)
                self.assertEqual(planned, [RAW] * 4)

    def test_compute_cannot_be_counted_as_slow_link(self):
        planned, _, _ = self.trace(5, lambda p, s: replace(s, max_compute_s=1.75) if s else s)
        self.assertEqual(planned, [RAW] * 6)

    def test_malformed_or_unavailable_probe_receipts_revert_to_raw(self):
        for bad in (None, sample(3, RAW), sample(2, FEW2), sample(3, FEW2, wire_bytes=(BYTES,)),
                    sample(3, FEW2, encode_s=(.05, 4.0)), sample(3, FEW2, ack_s=float("nan"))):
            with self.subTest(bad=bad):
                planned, reasons, _ = self.trace(6, lambda p, s: bad if p == 4 else s)
                self.assertEqual(planned[4:], [RAW, RAW, RAW])
                self.assertEqual(reasons[4], "missing_receipt")

    def test_ack_or_size_regression_rejects_fast_gradient(self):
        for bad, reason in ((dict(ack_s=2.55), "no_ack_gain"),
                            (dict(wire_bytes=(BYTES, BYTES)), "insufficient_reduction")):
            with self.subTest(bad=bad):
                planned, reasons, _ = self.trace(6, lambda p, s: replace(s, **bad) if p == 4 else s)
                self.assertEqual(planned[4:], [RAW, RAW, RAW])
                self.assertEqual(reasons[4], reason)

    def test_adjacent_raw_speedup_rejects_probe(self):
        change = dict(root_s=1.38, ack_s=1.50, publish_s=(1.25, 1.35))
        planned, reasons, _ = self.trace(6, lambda p, s: replace(s, **change) if p == 5 else s)
        self.assertEqual(planned[6], RAW)
        self.assertEqual(reasons[5], "raw_recheck_rejected")

    def test_uncertain_current_shape_drops_lease(self):
        _, _, histories = self.trace(6)
        policy = histories[-1]
        self.assertEqual(policy.mode, FEW2)
        self.assertEqual(policy.advance(6, sample(5, RAW), eligible=False).mode, RAW)
        self.assertEqual(policy.advance(6, sample(5, RAW), context=(512, 16)).reason, "context_changed")
        with self.assertRaisesRegex(ValueError, "Out of order"):
            policy.advance(7, sample(6, FEW2))

    def test_lease_loss_ignores_late_compressed_receipt(self):
        planned, reasons, _ = self.trace(10, lambda p, s: replace(s, ack_s=2.65) if p == 7 else s)
        self.assertEqual(reasons[7], "no_ack_gain")
        self.assertEqual(reasons[8], "collect_raw")
        self.assertEqual(planned[8:], [RAW, RAW, RAW])


class JointTransitionTests(unittest.TestCase):
    def test_coded_feedback_retains_the_original_raw_expiry(self):
        dispatcher = Dispatch(((0, 1), (2, 3), (4,)), BYTES, verified_native=True)
        for phase in range(8):
            clock = RootClock(phase - 1, .12, 1.9, .18) if phase else None
            offers = [Receipt(phase - 1, BYTES, delay).to_wire() for delay in (1.85, 1.9)] if phase in (1, 2) else [None, None]
            raw = phase < 3
            plan = dispatcher.prepare(phase, offers, [raw, raw], prior_clock=clock, compute_s=.12,
                                      gradient_residual_s=1.9, verified_dual_few2=3 <= phase <= 6)
            dispatcher.commit(plan)
            if 2 <= phase <= 5:
                self.assertEqual(plan.delays, (0., 1.85, 1.9))
                self.assertEqual([state.phase for state in plan._states], [1, 1])
            if phase >= 6:
                self.assertEqual(plan.delays, (0., 0., 0.))
        self.assertTrue(all(not state.slow for state in plan._states))

    def test_fast_coded_receive_requests_raw_before_lease_expiry(self):
        reference = sample(1, RAW)
        lease = OnlinePolicy(BYTES, phase=6, _state="lease", _reference=(reference,))
        payload = 2 * 66_750_000
        self.assertIs(lease.recheck_fast_receive(1.75, payload), lease)
        recheck = lease.recheck_fast_receive(.42, payload)
        self.assertEqual((recheck.mode, recheck.reason), (RAW, "fast_link_raw_recheck"))
        self.assertEqual(lease.mode, FEW2)


class AsymmetricPolicyTests(unittest.TestCase):
    def test_faster_application_tail_does_not_approve_a_single_lane_probe(self):
        state = OnlinePolicy(BYTES, per_peer=True).advance(0, context=CONTEXT)
        for phase, ack_s in enumerate((2.0, 1.35), 1):
            raw = sample(phase - 1, RAW, root_s=1.2, ack_s=ack_s, publish_s=(.93, .03))
            state = state.advance(phase, raw, context=CONTEXT)
        self.assertEqual((state.reason, state.grant_mask), ("collect_raw", 0))

    def test_each_stably_slow_lane_gets_its_own_confirmed_lease(self):
        for lane in (0, 1):
            with self.subTest(lane=lane):
                only = 1 << lane
                state = OnlinePolicy(BYTES, per_peer=True)
                masks = [0]
                clocks = tuple(.93 if peer == lane else .03 for peer in (0, 1))
                for phase in range(6):
                    prior = masks[phase - 1] if phase else 0
                    evidence = None
                    if phase:
                        coded = tuple(bool(prior & (1 << peer)) for peer in (0, 1))
                        evidence = sample(phase - 1, FEW2 if prior else RAW, mask=prior,
                                          wire_bytes=tuple(66_800_000 if c else BYTES for c in coded),
                                          publish_s=clocks, encode_s=tuple(.05 if c else 0. for c in coded),
                                          decode_s=tuple(.02 if c else 0. for c in coded),
                                          root_s=.94 if prior else 1.19, ack_s=1.08 if prior else 1.34)
                    state = state.advance(phase, evidence, context=CONTEXT)
                    masks.append(state.grant_mask)
                self.assertEqual(masks, [0, 0, 0, only, 0, 0, only])
                self.assertEqual(state.recheck_fast_receive(.30, BYTES+66_800_000).grant_mask, 0)

    def test_joint_route_remains_for_shared_slow_raw_and_legacy_peers(self):
        for per_peer, clocks in ((True, (.95, .89)), (False, (.93, .03))):
            state = OnlinePolicy(BYTES, per_peer=per_peer).advance(0, context=CONTEXT)
            for phase in (1, 2):
                state = state.advance(phase, sample(phase-1, RAW, root_s=1.2, ack_s=1.4, publish_s=clocks),
                                      context=CONTEXT)
            self.assertEqual(state.grant_mask, 3)

    def test_single_lane_trial_requires_two_fresh_raw_receipts_after_work_changes(self):
        state = OnlinePolicy(BYTES, per_peer=True).advance(0, context=CONTEXT)
        for phase, ready in enumerate((.20, .209, .165), 1):
            raw = sample(phase - 1, RAW, root_s=1.02, ack_s=1.16, publish_s=(.93, .03), local_ready_s=ready)
            state = state.advance(phase, raw, context=CONTEXT)
        probe = sample(3, FEW2, mask=1, root_s=.83, ack_s=.97, local_ready_s=.148,
                       wire_bytes=(66_800_000, BYTES), publish_s=(.78, .03), encode_s=(.06, 0.), decode_s=(.02, 0.))
        renewed = state.advance(4, probe, context=CONTEXT)
        self.assertEqual((renewed.reason, renewed.grant_mask), ('await_post_trial_raw_pair', 0))

        first = sample(4, RAW, local_ready_s=.155, root_s=1.01, ack_s=1.14, publish_s=(.92, .03))
        checking = renewed.advance(5, first, context=CONTEXT)
        self.assertEqual((checking.reason, checking.grant_mask), ('await_second_post_trial_raw', 0))
        self.assertEqual(checking.advance(6, None, context=CONTEXT).grant_mask, 0)
        swap = replace(first, phase=5, publish_s=(.03, .95))
        self.assertEqual(checking.advance(6, swap, context=CONTEXT).reason, 'raw_lane_changed')

        granted = checking.advance(6, replace(first, phase=5), context=CONTEXT)
        self.assertEqual((granted.reason, granted.grant_mask), ('lease_granted', 1))
        self.assertEqual(granted.recheck_fast_raw(.23).grant_mask, 0)


if __name__ == "__main__":
    unittest.main()
