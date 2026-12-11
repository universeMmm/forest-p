import sys
import unittest

from forest_p import _cpu_cap_rate as cap_rate


class CpuCapShapeTests(unittest.TestCase):
    def test_common_shape_requires_all_actual_padded_lengths(self):
        votes = [cap_rate.offer(8, 8, width) for width in (12, 8, 4)]
        self.assertEqual(votes, [[8, 8, 12], [8, 8, 8], [8, 8, 4]])
        self.assertEqual(cap_rate.common_shape(votes), [8, 8, [12, 8, 4]])
        for invalid in (None, [6, 8, 4], [True, 8, 4], [sys.maxsize + 1, 8, 4], [8, 8]):
            with self.subTest(invalid=invalid):
                self.assertIsNone(cap_rate.common_shape([*votes[:2], invalid]))

    def test_unknown_or_conflicting_forecast_retains_known_current_shape(self):
        for forecast in (None, 6):
            with self.subTest(forecast=forecast):
                votes = [cap_rate.offer(8, 8, 12), cap_rate.offer(8, 8, 8),
                         cap_rate.offer(8, forecast, 4)]
                self.assertEqual(cap_rate.common_shape(votes), [8, None, [12, 8, 4]])
        for invalid in (True, "8", sys.maxsize + 1):
            with self.subTest(invalid=invalid):
                self.assertEqual(cap_rate.offer(8, invalid, 4), [8, None, 4])
                self.assertEqual(cap_rate.common_shape([[8, 8, 12], [8, invalid, 4]]), [8, None, [12, 4]])


class CpuCapFeedbackTests(unittest.TestCase):
    counts = (16, 16, 16)
    prior = (120., 120., 120.)
    stock = (96., 96., 96.)

    def observe(self, feedback, widths, *, lengths=(8, 8), counts=None, stock=None, times=(.25, .25, .25),
                comparable=True):
        shape = None if lengths is None else [*lengths, list(widths)]
        rates = list(self.stock if stock is None else stock)
        adjusted = feedback.commit(shape, self.counts if counts is None else counts, times,
                                   self.prior, rates, comparable=comparable)
        return adjusted, rates

    def unchanged(self, feedback, widths, **inputs):
        result = self.observe(feedback, widths, **inputs)
        self.assertEqual(result, ([], list(inputs.get("stock", self.stock))))

    def test_only_cpu_tightening_uses_bounded_measurement_after_first_step(self):
        feedback = cap_rate.Feedback((1, 2))
        self.unchanged(feedback, (8, 8, 8), lengths=(8, None))
        adjusted, rates = self.observe(feedback, (4, 4, 4), times=(.25, .25, .1875))
        self.assertEqual(adjusted, [1, 2])
        self.assertEqual(rates, [96., 80., 16 / .1875])

    def test_allocation_drift_and_a_previously_unexercised_cap_do_not_trigger(self):
        cases = (
            ((16, 16, 16), (8, 8, 8), (14, 20, 14), (8, 8, 8)),
            ((16, 16, 16), (8, 8, 8), (22, 4, 22), (8, 4, 8)),
            ((22, 4, 22), (8, 4, 8), (16, 16, 16), (8, 4, 8)),
        )
        for before, old_widths, after, new_widths in cases:
            with self.subTest(before=before, after=after):
                feedback = cap_rate.Feedback((1,))
                self.unchanged(feedback, old_widths, counts=before)
                self.unchanged(feedback, new_widths, counts=after)

    def test_noncomparable_or_missing_step_discards_prior_observation(self):
        for shape, comparable in (((8, 8), False), (None, True)):
            with self.subTest(shape=shape, comparable=comparable):
                feedback = cap_rate.Feedback((1,))
                self.unchanged(feedback, (12, 12, 12))
                self.unchanged(feedback, (8, 8, 8), lengths=shape, comparable=comparable)
                self.unchanged(feedback, (4, 4, 4))
                self.assertEqual(self.observe(feedback, (2, 2, 2)), ([1], [96., 80., 96.]))

    def test_shape_or_total_change_and_unconfirmed_next_length_skip_feedback(self):
        candidates = (
            ((8, 6), self.counts),
            ((8, None), self.counts),
            ((6, 6), self.counts),
            ((8, 8), (16, 16, 15)),
        )
        for lengths, counts in candidates:
            with self.subTest(lengths=lengths, counts=counts):
                feedback = cap_rate.Feedback((1,))
                self.unchanged(feedback, (8, 8, 8))
                self.unchanged(feedback, (4, 4, 4), lengths=lengths, counts=counts)

    def test_extreme_slowdown_cannot_raise_stock_rate(self):
        feedback = cap_rate.Feedback((1,))
        self.unchanged(feedback, (8, 8, 8))
        self.unchanged(feedback, (4, 4, 4), stock=(96., 61., 96.), times=(.25, 32., .25))

    def test_wider_microbatch_or_faster_measurement_use_stock(self):
        for old_width, new_width, duration in ((4, 8, .25), (8, 4, .125)):
            with self.subTest(old_width=old_width, new_width=new_width):
                feedback = cap_rate.Feedback((1,))
                self.unchanged(feedback, (8, old_width, 8))
                self.unchanged(feedback, (8, new_width, 8), times=(.25, duration, .25))

    def test_recovery_requires_negotiation_and_two_exercised_caps(self):
        for recover, previous_count, speed, lengths, adjusted, expected in (
            (True, 16, 216., (8, 8), [1], 210.),
            (True, 16, 192., (8, 8), [1], 192.),
            (False, 16, 216., (8, 8), [], 168.),
            (True, 4, 216., (8, 8), [], 168.),
            (True, 16, 170., (8, 8), [], 145.),
            (True, 16, 216., (8, None), [], 168.),
            (True, 16, 400., (8, 8), [], 260.),
        ):
            with self.subTest(recover=recover, previous_count=previous_count, speed=speed, lengths=lengths):
                feedback = cap_rate.Feedback((1,), recover_expansion=recover)
                self.unchanged(feedback, (8, 4, 8), counts=(32 - previous_count, previous_count, 16))
                self.assertEqual(self.observe(feedback, (8, 8, 8), lengths=lengths,
                                              stock=(96., (120. + speed) / 2, 96.), times=(.25, 16 / speed, .25)),
                                 (adjusted, [96., expected, 96.]))
                self.assertEqual(feedback.expanded_ranks, adjusted)

    def test_invalid_timing_discards_only_that_cpus_width_evidence(self):
        feedback = cap_rate.Feedback((1, 2))
        self.unchanged(feedback, (8, 8, 8), times=(.25, float("nan"), .25))
        self.assertEqual(self.observe(feedback, (4, 4, 4)), ([2], [96., 96., 80.]))
