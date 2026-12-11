"""Focused regression checks for the candidate receiver dispatch budget."""

from copy import copy
from dataclasses import replace
from unittest import TestCase

from forest_p._receiver_budget import Read, ReceiverBudget


GROUPS = ((0, 1), (2, 3))
RAW_BYTES = 5_024_640
OVERLAP = Read(0, RAW_BYTES, 5, (8, 8, 8, 8), (.077, .080, .090, .055), .085, .145, .100)
BODY_AFTER_ROOT_READY = replace(OVERLAP, body_started_s=.105, body_ended_s=.165)
HIDDEN_SLOW = replace(OVERLAP, body_started_s=.025, body_ended_s=.088)
HIDDEN_FAST = replace(OVERLAP, body_started_s=.091, body_ended_s=.096)


class ReceiverBudgetRegressionTests(TestCase):
    def test_an_early_manifest_request_qualifies_a_short_handoff(self):
        short_handoff = replace(BODY_AFTER_ROOT_READY, manifest_requested_s=.080)
        serial_read = replace(short_handoff, manifest_requested_s=.101)
        late_body = replace(short_handoff, body_started_s=.125, body_ended_s=.185)
        for read in (serial_read, late_body):
            with self.subTest(read=read):
                budget = ReceiverBudget(GROUPS, RAW_BYTES)
                self.assertEqual(budget.observe(read, committed=True), 0.)
                self.assertEqual(budget.observe(replace(read, phase=1), committed=True), 0.)
        budget = ReceiverBudget(GROUPS, RAW_BYTES)
        self.assertEqual(budget.observe(short_handoff, committed=True), 0.)
        self.assertAlmostEqual(budget.observe(replace(short_handoff, phase=1), committed=True), .055)

    def test_fast_read_withdraws_budget_and_slow_reads_reconfirm_overlap(self):
        budget = ReceiverBudget(GROUPS, RAW_BYTES)
        self.assertEqual(budget.observe(OVERLAP, committed=True), 0.)
        self.assertAlmostEqual(budget.observe(replace(BODY_AFTER_ROOT_READY, phase=1), committed=True), .035)
        self.assertAlmostEqual(budget.observe(replace(HIDDEN_SLOW, phase=2), committed=True), .035)

        self.assertEqual(budget.observe(replace(HIDDEN_FAST, phase=3), committed=True), 0.)
        self.assertFalse(budget.has_sample)
        for phase in (4, 5):
            self.assertEqual(budget.observe(replace(BODY_AFTER_ROOT_READY, phase=phase), committed=True), 0.)
            self.assertTrue(budget.has_sample)
        self.assertAlmostEqual(budget.observe(replace(OVERLAP, phase=6), committed=True), .035)

    def test_copy_stages_confirmation_and_withdrawal_until_exchange_commits(self):
        live = ReceiverBudget(GROUPS, RAW_BYTES)
        self.assertEqual(live.observe(OVERLAP, committed=True), 0.)
        next_read = replace(BODY_AFTER_ROOT_READY, phase=1)
        rejected_exchange = copy(live)
        self.assertAlmostEqual(rejected_exchange.observe(next_read, committed=True), .035)

        accepted_exchange = copy(live)
        self.assertAlmostEqual(accepted_exchange.observe(next_read, committed=True), .035)
        live = accepted_exchange
        self.assertAlmostEqual(live.observe(replace(HIDDEN_SLOW, phase=2), committed=True), .035)

        pending_withdrawal = copy(live)
        self.assertEqual(pending_withdrawal.observe(replace(HIDDEN_FAST, phase=3), committed=True), 0.)
        self.assertTrue(live.has_sample)
        self.assertFalse(pending_withdrawal.has_sample)
        self.assertAlmostEqual(copy(live).observe(replace(HIDDEN_SLOW, phase=3), committed=True), .035)

        live = pending_withdrawal
        self.assertEqual(live.observe(replace(OVERLAP, phase=4), committed=True), 0.)
        self.assertAlmostEqual(live.observe(replace(BODY_AFTER_ROOT_READY, phase=5), committed=True), .035)
