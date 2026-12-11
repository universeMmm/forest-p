from itertools import product
import random
import unittest

from forest_p import _uplink_dispatch as uplink


SIZE = 5_024_640
WIDE_SIZE = 79_019_520
PAIR = ((0, 1), (2, 3))
THREE = ((0,), (1, 2), (3,))


def step(dispatch, phase, elapsed, *, gradient=.012, acknowledgment=.010,
         recent=.012, current_compute=.08, complete=None, precedence=False, commit=True):
    offers = [uplink.Receipt(phase - 1, SIZE, value).to_wire() if value is not None else None for value in elapsed]
    prior = uplink.RootClock(phase - 1, .080, gradient, acknowledgment) if phase else None
    decision = dispatch.prepare(phase, offers, complete or [True] * len(offers), prior_clock=prior,
                                compute_s=current_compute, gradient_residual_s=recent, precedence=precedence)
    if commit:
        dispatch.commit(decision)
    return decision


class UplinkDispatchTests(unittest.TestCase):
    def test_negotiation_and_receipt_validation(self):
        offer = {uplink.CAPABILITY: uplink.VERSION}
        self.assertTrue(uplink.negotiate([offer] * 4, PAIR, SIZE, verified_native=True))
        for offers, groups, size, native in (
            ([offer] * 4, PAIR, SIZE, False), ([offer] * 4, PAIR, SIZE, 1),
            ([offer] * 4, PAIR, SIZE - 1, True), ([offer] * 3, PAIR, SIZE, True),
            ([offer] * 3 + [{}], PAIR, SIZE, True),
            ([offer] * 3 + [{uplink.CAPABILITY: True}], PAIR, SIZE, True),
            ([offer] * 3 + [{uplink.CAPABILITY: 2}], PAIR, SIZE, True),
            ([offer] * 4, ((0, 1), (1, 3)), SIZE, True), ([offer] * 4, ((0,), (1,), (2,), (3,)), SIZE, True),
        ):
            self.assertFalse(uplink.negotiate(offers, groups, size, verified_native=native))
        receipt = uplink.Receipt(4, SIZE, .270)
        self.assertEqual(uplink.decode_receipt(receipt.to_wire(), 4, SIZE), receipt)
        for frame in ([2, 4, SIZE, .270], [True, 4, SIZE, .270], [1, 3, SIZE, .270], [1, 5, SIZE, .270],
                      [1, 4, SIZE + 4, .270], [1, 4, SIZE, 0], [1, 4, SIZE, float("inf")],
                      [1, 4, SIZE, float("nan")], [1, 4, SIZE, 1 << 2000], [1, 4, SIZE, True]):
            self.assertIsNone(uplink.decode_receipt(frame, 4, SIZE))

    def test_sender_offers_only_committed_raw_receipts_and_preserves_cadence(self):
        sender = uplink.Sender(SIZE, verified_native=True)
        fast, slow = .002, .273
        self.assertTrue(sender.due(0))
        self.assertIsNone(sender.offer(1))
        sender.commit(0, uplink.Receipt(0, SIZE, fast), .08)
        self.assertEqual(sender.offer(1), [1, 0, SIZE, fast])
        self.assertIsNone(sender.offer(2))
        for p in (1, 2):
            self.assertFalse(sender.due(p))
            sender.commit(p, None, .08)
        for p in (3, 4):
            self.assertTrue(sender.due(p))
            sender.commit(p, uplink.Receipt(p, SIZE, slow), .08)
        self.assertFalse(sender.due(5))
        sender.commit(5, None, .08)
        self.assertTrue(sender.due(6))
        sender.commit(6, uplink.Receipt(6, SIZE, fast), .08)
        self.assertTrue(sender.due(7))
        sender.commit(7, uplink.Receipt(7, SIZE, fast), .08, full_raw=False)
        self.assertTrue(sender.due(8))
        self.assertIsNone(sender.offer(8))
        with self.assertRaises(ValueError):
            sender.commit(9, None, .08)

    def test_forced_raw_sample_is_accepted_only_on_its_committed_phase(self):
        sender = uplink.Sender(SIZE, verified_native=True)
        sender.commit(0, uplink.Receipt(0, SIZE, .002), .08)
        self.assertFalse(sender.due(1))
        self.assertFalse(sender.due(2, force=True))
        self.assertTrue(sender.due(1, force=True))
        self.assertIsNone(sender.offer(2))
        receipt = uplink.Receipt(1, SIZE, .270)
        sender.commit(1, receipt, .08, force=True)
        self.assertEqual(sender.offer(2), receipt.to_wire())

    def test_wide_transition_only_offers_a_confirmed_receipt_after_commit(self):
        sender = uplink.Sender(WIDE_SIZE, verified_native=True, dual=True)
        sender.commit(0, uplink.Receipt(0, WIDE_SIZE, .04), .2)
        self.assertFalse(sender.due(1))
        for elapsed in (.04, .15, float("nan")):
            self.assertFalse(sender.confirm_transition(1, elapsed))
        self.assertTrue(sender.confirm_transition(1, 1.1))
        sender.commit(1, None, .2)
        self.assertIsNone(sender.offer(2))

        self.assertTrue(sender.confirm_transition(2, 1.1))
        self.assertIsNone(sender.offer(3))
        measured = uplink.Receipt(2, WIDE_SIZE, 1.2, transition=True)
        sender.commit(2, measured, .2)
        self.assertEqual(sender.offer(3), [1, 2, WIDE_SIZE, 1.2])
        self.assertFalse(uplink.decode_receipt(sender.offer(3), 2, WIDE_SIZE).transition)
        sender.commit(3, uplink.Receipt(3, WIDE_SIZE, 1.21), .2)

        self.assertFalse(sender.due(4))
        self.assertFalse(sender.confirm_transition(4, 1.1))
        self.assertTrue(sender.confirm_transition(4, .05))
        sender.commit(4, uplink.Receipt(4, WIDE_SIZE, .06, transition=True), .2)
        self.assertEqual(sender.offer(5), [1, 4, WIDE_SIZE, .06])

    def test_wide_startup_retry_requires_two_adjacent_slow_receipts_and_releases_on_recovery(self):
        sender = uplink.Sender(WIDE_SIZE, verified_native=True)
        dispatch = uplink.Dispatch(PAIR, WIDE_SIZE, verified_native=True)
        compute = (4.527, 3.415, 3.337, 3.293, 3.270, 3.229)
        slow, fast = .72, .10
        sampled = (True, True, True, False, True, True)
        limits = (0., 0., 0., slow, slow, 0.)
        previous_offer = None
        for phase, (compute_s, due, expected) in enumerate(zip(compute, sampled, limits, strict=True)):
            with self.subTest(phase=phase):
                self.assertEqual(sender.due(phase), due)
                self.assertEqual(sender.offer(phase), previous_offer)
                clock = uplink.RootClock(phase - 1, compute[phase - 1], None, None) if phase else None
                pending = dispatch.prepare(phase, [previous_offer], [True], prior_clock=clock,
                                           compute_s=compute_s, gradient_residual_s=None)
                self.assertEqual(pending.delays, (0., expected))
                dispatch.commit(pending)
                receipt = uplink.Receipt(phase, WIDE_SIZE, slow if phase < 3 else fast) if due else None
                self.assertIsNone(sender.offer(phase + 1))
                sender.commit(phase, receipt, compute_s)
                previous_offer = receipt.to_wire() if receipt else None

    def test_wide_startup_retry_returns_to_normal_cadence_without_a_slow_receipt(self):
        cases = (
            (uplink.Receipt(1, WIDE_SIZE, .10), True, False),
            (None, True, False),
            (None, False, True),
        )
        for receipt, raw, compressed in cases:
            with self.subTest(receipt=receipt, raw=raw, compressed=compressed):
                sender = uplink.Sender(WIDE_SIZE, verified_native=True)
                sender.commit(0, uplink.Receipt(0, WIDE_SIZE, .72), 4.527)
                self.assertTrue(sender.due(1))
                sender.commit(1, receipt, 3.415 if receipt else None, full_raw=raw, compressed=compressed)
                self.assertEqual(sender.offer(2), receipt.to_wire() if receipt else None)
                self.assertFalse(sender.due(2))
                sender.commit(2, None, None)
                self.assertTrue(sender.due(3))
                sender.commit(3, uplink.Receipt(3, WIDE_SIZE, .72), 4.527)
                self.assertFalse(sender.due(4))
                sender.commit(4, None, None)
                self.assertFalse(sender.due(5))
                sender.commit(5, None, None)
                self.assertTrue(sender.due(6))

    def test_startup_retry_skips_small_uploads_and_wide_uploads_below_its_threshold(self):
        for raw_bytes, compute_s, elapsed in ((SIZE, 4.527, .72), (WIDE_SIZE, 9.086, .72),
                                              (WIDE_SIZE, .5, .10)):
            with self.subTest(raw_bytes=raw_bytes, compute_s=compute_s, elapsed=elapsed):
                sender = uplink.Sender(raw_bytes, verified_native=True)
                sender.commit(0, uplink.Receipt(0, raw_bytes, elapsed), compute_s)
                self.assertFalse(sender.due(1))
                sender.commit(1, None, None)
                self.assertFalse(sender.due(2))
                sender.commit(2, None, None)
                self.assertTrue(sender.due(3))

    def test_two_confirmations_ack_commit_expiry_and_fast_release(self):
        left = uplink.Dispatch(PAIR, SIZE, verified_native=True)
        right = uplink.Dispatch(PAIR, SIZE, verified_native=True)
        stage = step(left, 0, (None,), commit=False)
        with self.assertRaises(ValueError):
            right.commit(stage)
        with self.assertRaises(ValueError):
            step(left, 1, (.270,))
        left.commit(stage)
        with self.assertRaises(ValueError):
            left.commit(stage)
        self.assertEqual(step(left, 1, (.270,)).delays, (0., 0.))
        self.assertEqual(step(left, 2, (.271,)).delays, (0., .270))
        for p in (3, 4, 5):
            self.assertEqual(step(left, p, (None,)).delays, (0., .270))
        self.assertEqual(step(left, 6, (None,)).delays, (0., 0.))
        step(right, 0, (None,))
        step(right, 1, (.270,))
        self.assertEqual(step(right, 2, (.272,)).delays, (0., .270))
        self.assertEqual(step(right, 3, (.002,)).delays, (0., 0.))

    def test_compressed_steps_can_retain_only_a_fresh_committed_raw_budget(self):
        dispatch = uplink.Dispatch(PAIR, SIZE, verified_native=True)
        step(dispatch, 0, (None,))
        step(dispatch, 1, (.273,))
        pending = step(dispatch, 2, (.270,), commit=False)
        self.assertEqual(dispatch.retained_raw_delay(3), 0.)
        dispatch.commit(pending)
        for phase in range(3, 7):
            compressed = dispatch.prepare(phase, [None], [False], prior_clock=None, compute_s=.08,
                                          gradient_residual_s=None, compressed=True)
            dispatch.commit(compressed)
            self.assertEqual(dispatch.retained_raw_delay(phase + 1), .27 if phase < 6 else 0.)
            self.assertEqual(dispatch.single_raw.phase, 1)

    def test_dual_sender_sleeps_when_fast_and_wakes_on_root_receive_delay(self):
        sender = uplink.Sender(SIZE, verified_native=True, dual=True)
        sender.commit(0, uplink.Receipt(0, SIZE, .002), .08)
        self.assertEqual(sender.offer(1), [1, 0, SIZE, .002])
        for p in range(1, 6):
            self.assertFalse(sender.due(p))
            sender.commit(p, None, None)
        self.assertFalse(uplink.needs_dual_sample(.020, .08))
        self.assertFalse(uplink.needs_dual_sample(.040, .2))
        self.assertTrue(uplink.needs_dual_sample(.270, .08))
        self.assertFalse(sender.due(6))
        self.assertTrue(sender.due(6, wake=True))
        sender.commit(6, uplink.Receipt(6, SIZE, .270), .08, wake=True)
        self.assertEqual(sender.offer(7), [1, 6, SIZE, .270])
        self.assertTrue(sender.due(7))
        sender.commit(7, uplink.Receipt(7, SIZE, .272), .08)
        self.assertFalse(sender.due(8, wake=True))
        sender.commit(8, None, None, wake=True)
        self.assertTrue(sender.due(9))
        sender.commit(9, uplink.Receipt(9, SIZE, .002), .08)
        self.assertTrue(sender.due(10))
        sender.commit(10, uplink.Receipt(10, SIZE, .002), .08)
        for p in range(11, 18):
            self.assertFalse(sender.due(p))
            sender.commit(p, None, None)
        self.assertTrue(sender.due(18))

    def test_incomplete_or_malformed_upload_discards_previous_budget(self):
        for bad, complete in (([2, 2, SIZE, .271], True), ([1, 2, SIZE + 4, .271], True),
                              ([1, 1, SIZE, .271], True), (None, False)):
            dispatch = uplink.Dispatch(PAIR, SIZE, verified_native=True)
            step(dispatch, 0, (None,))
            step(dispatch, 1, (.272,))
            self.assertEqual(step(dispatch, 2, (.271,)).delays, (0., .271))
            pending = dispatch.prepare(3, [bad], [complete], prior_clock=uplink.RootClock(2, .08, .276, .011),
                                       compute_s=.08, gradient_residual_s=.276)
            self.assertEqual(pending.delays, (0., 0.))
            dispatch.commit(pending)
            self.assertEqual(step(dispatch, 4, (None,)).delays, (0., 0.))

    def test_single_peer_causal_fast_witness_and_controls(self):
        for first, timing in ((1, {}), (0, {}), (1, dict(acknowledgment=.210)),
                              (1, dict(recent=.008)), (1, dict(precedence=True)),
                              (1, dict(current_compute=.25))):
            dispatch = uplink.Dispatch(PAIR, SIZE, verified_native=True)
            step(dispatch, 0, (None,))
            for p in (1, 2, 3, 4):
                step(dispatch, p, (.002 if p == first + 1 else None,))
            with self.subTest(first=first, timing=timing):
                settings = dict(gradient=.279, recent=.278)
                settings.update(timing)
                decision = step(dispatch, 5, (.273,), **settings)
                self.assertEqual(decision.early, 1 if first == 1 and not timing else None)
                self.assertEqual(decision.delays, (0., .273 if decision.early else 0.))
                self.assertEqual(step(dispatch, 6, (None,)).delays, (0., 0.))

    def test_two_remote_early_requires_a_distinct_fast_witness_and_continued_wait(self):
        for samples, current, flags, early in (
            ((.273, .002), .278, (True, True), 1), ((.002, .273), .278, (True, True), 2),
            ((.273, .272), .278, (True, True), None), ((.273, None), .278, (True, True), None),
            ((.273, .002), .008, (True, True), None), ((.273, .002), .278, (True, False), None),
        ):
            dispatch = uplink.Dispatch(THREE, SIZE, verified_native=True)
            for p in (0, 1, 2):
                step(dispatch, p, (None, None))
            decision = step(dispatch, 3, samples, gradient=.282, recent=current, complete=flags)
            self.assertEqual(decision.early, early)
            self.assertEqual(sum(decision.delays), .273 if early else 0.)
            self.assertEqual(step(dispatch, 4, (None, None)).delays, (0., 0., 0.))

    def test_planner_matches_exhaustive_optimum_and_retains_floors(self):
        rng = random.Random(17)
        for phase in range(50):
            base = tuple(rng.randint(1, 4) for _ in range(4))
            total = sum(base)
            cap = tuple(rng.randint(1, 3) for _ in range(4))
            rate = tuple(rng.choice((8, 16, 32, 64)) for _ in range(4))
            delays = (0., rng.choice((0., .03, .06, .31)))
            floors = [min(lo, hi) for lo, hi in zip(base, cap, strict=True)]

            def latest(counts):
                return max(n / r + t for n, r, t in zip(counts, rate, (0., 0., delays[1], delays[1]), strict=True))

            optimum = min(latest(candidate) for candidate in product(*(range(lo, total + 1) for lo in floors))
                          if sum(candidate) == total)
            ordinary = latest(base)
            chosen = uplink.apply(total, phase, rate, PAIR, delays, base, cap)
            self.assertEqual(sum(chosen), total)
            self.assertTrue(all(n >= lo for n, lo in zip(chosen, floors, strict=True)))
            self.assertAlmostEqual(latest(chosen), optimum if any(delays) and ordinary - optimum >= max(.002, .01 * ordinary)
                                   else ordinary)

    def test_floor_shortcut_and_no_gain_preserve_supported_shapes(self):
        base = [48] * 4
        adjusted = uplink.apply(192, 8, [900., 1000., 700., 700.], PAIR, (0., .274), base, [8] * 4)
        self.assertEqual(adjusted[2:], [8, 8])
        self.assertEqual(sum(adjusted), 192)
        self.assertIs(uplink.apply(192, 8, [1000.] * 4, PAIR, (0., .0001), base, [8] * 4), base)
        self.assertIs(uplink.apply(192, 8, [1000.] * 4, PAIR, (0., .274), base, [8, 8, None, 8]), base)
        self.assertIs(uplink.apply(192, 8, [1000.] * 4, ((0, 1), (1, 2)), (0., .274), base, [8] * 4), base)


if __name__ == "__main__":
    unittest.main()
