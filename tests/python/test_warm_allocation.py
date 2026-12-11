import sys
import unittest

from forest_p import _warm_allocation as allocation
from forest_p._warm_tail import WarmTailPlanner


class WarmAllocationTests(unittest.TestCase):
    def test_negotiation_requires_new_version_and_one_m5(self):
        capability = allocation.CAPABILITY
        m5 = allocation.M5_CAPABILITY
        headers = [{"device": "cpu:0", capability: 1},
                   {"device": "mps:0", capability: 1, m5: True},
                   {"device": "cpu", capability: 1, m5: False}]
        self.assertEqual(allocation.negotiate(headers), 1)
        self.assertEqual(allocation.negotiate([headers[1], headers[0], headers[2]]), 0)
        for changes in ({capability: None}, {capability: True}, {m5: False}, {"device": "cuda"}):
            with self.subTest(changes=changes):
                self.assertIsNone(allocation.negotiate([headers[0], dict(headers[1], **changes), headers[2]]))
        self.assertIsNone(allocation.negotiate(headers[:2]))

    def test_compact_proof_represents_exact_number_of_calls(self):
        for count, widths, proof in ((31, (16, 15), [1, [15]]), (32, (16,), [2, []]),
                                     (22, (12, 10), [0, [12, 10]]), (38, (16, 12, 10), [1, [12, 10]]),
                                     (8, (8,), [0, [8]]), (0, (), None)):
            with self.subTest(count=count, widths=widths):
                self.assertEqual(allocation.pack_widths(count, 16, widths), proof)
        for count, widths in ((31, (15,)), (31, (16, 14)), (22, (10, 12)), (1, (True,))):
            with self.subTest(count=count, widths=widths), self.assertRaises(ValueError):
                allocation.pack_widths(count, 16, widths)

    def test_five_rank_root_pair_requires_a_matching_offer_on_every_worker(self):
        nodes = (0, 0, 1, 2, 2)
        layout = allocation.root_group_offer(nodes, "layout")
        self.assertEqual(layout, "layout")
        self.assertIsNone(allocation.root_group_offer((0, 1, 1, 2, 2), layout))
        headers = [{"device": device, allocation.ROOT_GROUP: layout, allocation.MIXED_CAPS: 1,
                    allocation.CAP_AGNOSTIC: True, allocation.M5_CAPABILITY: rank == 0}
                   for rank, device in enumerate(("mps", "cpu", "cpu", "cuda:0", "cpu"))]
        self.assertTrue(allocation.negotiate_root_group(headers, layout))
        for changes in ({allocation.ROOT_GROUP: None}, {allocation.CAP_AGNOSTIC: False}, {"device": "mps"}):
            with self.subTest(changes=changes):
                self.assertFalse(allocation.negotiate_root_group([*headers[:4], dict(headers[4], **changes)], layout))

    def test_five_rank_warm_plan_moves_inside_root_pair_and_preserves_waves(self):
        rows, caps, root = (161, 80, 100, 91, 80), (8, 4, 4, 4, 4), (0, 1)
        times = (.09647, .09685, .09689, .096, .096)
        rates = [count / seconds for count, seconds in zip(rows, times, strict=True)]
        strict = allocation.group_bounds(rows, rows, caps, rates, root, max(times))
        self.assertIsNone(allocation.choose_mixed(rows, caps, {3, 7, 8}, 0, peer_ranks=root, bounds=strict))
        bounded = allocation.root_group_bounds(rows, caps, rates, root)
        chosen = allocation.choose_mixed(rows, caps, {3, 7, 8}, 0, peer_ranks=root, bounds=bounded)
        self.assertEqual(chosen, (162, 79, *rows[2:]))
        pending = allocation.Pending(4, sum(rows), 8, None, chosen)
        self.assertEqual(pending.for_step(4, sum(rows), 8, 8), list(chosen))
        self.assertIsNone(pending.for_step(4, sum(rows), 6, 8))

    def test_shared_offer_keeps_observed_widths_and_optional_lookahead_separate(self):
        counts = [83, 31, 78]
        proof = allocation.pack_widths(31, 16, (16, 15))
        cpu = allocation.offer(counts, 48, 16, 64)
        gpu = allocation.offer(counts, 48, 16, 64, proof)
        committed = {"observed_length": 48, "observed_widths": [16, 15], "next_length": 64, "cap": 16}
        self.assertEqual(allocation.collect([cpu, gpu, cpu], counts, 1), committed)
        for offers in ([None, gpu, cpu], [cpu, gpu, dict(cpu, cap=8)],
                       [cpu, gpu, dict(cpu, next_sequence_length=None)], [cpu, gpu, dict(cpu, sequence_length=64)]):
            with self.subTest(offers=offers):
                self.assertEqual(allocation.collect(offers, counts, 1), dict(committed, next_length=None, cap=None))
        self.assertIsNone(allocation.collect([cpu, dict(gpu, widths=None), cpu], counts, 1)["next_length"])
        self.assertIsNone(allocation.offer(counts, 48, sys.maxsize + 1, 64)["cap"])
        large_counts = [sys.maxsize, 31, 78]
        large_cpu = allocation.offer(large_counts, 48, 16, 64)
        large_gpu = allocation.offer(large_counts, 48, 16, 64, proof)
        self.assertIsNone(allocation.collect([large_cpu, large_gpu, large_cpu], large_counts, 1)["next_length"])

    def test_selected_plan_is_checked_even_when_local_count_is_unchanged(self):
        root = [80, 39, 73]
        cpu = allocation.offer(root, 48, 16, 48)
        gpu = allocation.offer([81, 39, 72], 48, 16, 48)
        with self.assertRaisesRegex(ValueError, "sample plan"):
            allocation.collect([cpu, gpu, cpu], root, 1, pending=True)
        with self.assertRaisesRegex(ValueError, "sample plan"):
            allocation.collect([cpu, None, cpu], root, 1, pending=True)
        with self.assertRaisesRegex(ValueError, "sequence length"):
            allocation.collect([cpu, dict(cpu, next_sequence_length=False), cpu], root, 1)
        with self.assertRaisesRegex(ValueError, "M5 widths"):
            allocation.collect([dict(cpu, widths=[5, []]), cpu, cpu], root, 1)
        with self.assertRaisesRegex(ValueError, "M5 widths"):
            allocation.collect([cpu, dict(cpu, widths=[1, [7]]), cpu], root, 1)

    def test_only_nearby_warm_plans_can_change_samples(self):
        self.assertEqual(allocation.choose((80, 39, 73), 16, {8, 16}, 1), (79, 40, 73))
        self.assertEqual(allocation.choose((39, 80, 73), 16, {8, 16}, 0), (40, 79, 73))
        self.assertEqual(allocation.choose((80, 73, 39), 16, {8, 16}, 2), (79, 73, 40))
        self.assertIsNone(allocation.choose((80, 39, 73), 16, {16}, 1))
        self.assertIsNone(allocation.choose((80, 40, 72), 16, {7, 16}, 1))
        self.assertIsNone(allocation.choose((80, 39, 73), 16, {7, 16}, 1))
        self.assertIsNone(allocation.choose((80, 0, 112), 16, {8, 16}, 1))
        self.assertIsNone(allocation.choose((sys.maxsize, 39, 73), 16, {8, 16}, 1))

    def test_subset_of_known_widths_after_reshaping_avoids_a_move(self):
        self.assertIsNone(allocation.choose((80, 38, 74), 16, {10, 12, 16}, 1))
        self.assertEqual(allocation.choose((80, 38, 74), 16, {16, 8}, 1), (79, 40, 73))

    def test_pending_is_bound_to_the_expected_step_and_context(self):
        stored = [79, 40, 73]
        plan = allocation.Pending(2, 192, 48, 16, stored)
        stored[1] = 9
        counts = plan.for_step(2, 192, 48, 16)
        self.assertEqual(counts, [79, 40, 73])
        counts[0] = 0
        self.assertEqual(plan.for_step(2, 192, 48, 16), [79, 40, 73])
        for actual in ((3, 192, 48, 16), (2, 96, 48, 16), (2, 192, 64, 16), (2, 192, 48, 8)):
            with self.subTest(actual=actual):
                self.assertIsNone(plan.for_step(*actual))
        with self.assertRaises(ValueError):
            allocation.Pending(2, 192, 48, 16, (1, 1, 1))

    def test_known_widths_are_observations_and_reads_do_not_extend_history(self):
        planner = WarmTailPlanner()
        planner.observe(48, (16, 6, 12))
        widths = planner.known_widths(48)
        self.assertEqual(widths, frozenset({16, 6, 12}))
        self.assertIsInstance(widths, frozenset)
        self.assertEqual(planner.known_widths(64), frozenset())
        for _ in range(16):
            planner.known_widths(48)
            planner.observe(48, (16,))
        self.assertEqual(planner.known_widths(48), frozenset({16}))
        self.assertEqual(widths, frozenset({16, 6, 12}))


class ColdTailCostTests(unittest.TestCase):
    caps = (8, 6, 10, 8)
    length = 32
    counts = (33, 64, 49, 46)

    def test_learns_from_warm_comparators_with_one_fewer_call(self):
        # These partitions were executed in the four-process 92 MB/s replay.
        cases = (
            (1, (8, 1), self.counts, (0.0575386, 0.0542511, 0.0529259, 0.05439),
             (8,), (32, 64, 50, 46), (0.0182677, 0.0509919, 0.0501812, 0.050257), 5 / 4),
            (5, (8, 3), (67, 50, 40, 35), (0.0781016, 0.0460475, 0.0463982, 0.046361),
             (8, 3), (59, 52, 43, 38), (0.03493, 0.0443782, 0.045513, 0.0440803), 67 / 59),
        )
        for phase, cold_widths, cold_counts, cold_times, warm_widths, warm_counts, warm_times, scale in cases:
            with self.subTest(cold=cold_widths, warm=warm_widths):
                cost = allocation.ColdTailCost()
                cost.observe(phase, self.length, cold_widths, self.caps, cold_counts, cold_times, 0, {8})
                self.assertEqual(cost.for_shape(phase, self.length, self.caps), 0.0)
                cost.observe(phase + 1, self.length, warm_widths, self.caps, warm_counts, warm_times, 0,
                             set(cold_widths))
                expected = 0.25 * (cold_times[0] - scale * warm_times[0])
                self.assertAlmostEqual(cost.for_shape(phase + 1, self.length, self.caps), expected)

    def test_exact_repeat_credit_uses_matching_shape_and_expires(self):
        cost = allocation.ColdTailCost()
        cold_times = (0.05, 0.055, 0.053, 0.054)
        warm_times = (0.02, *cold_times[1:])
        cost.observe(1, self.length, (8, 1), self.caps, self.counts, cold_times, 0, {8})
        cost.observe(2, self.length, (8, 1), self.caps, self.counts, warm_times, 0, {1, 8})
        expected = 0.25 * (cold_times[0] - warm_times[0])
        self.assertAlmostEqual(cost.for_shape(2, self.length, self.caps), expected)
        self.assertAlmostEqual(cost.for_shape(10, self.length, self.caps), expected)
        self.assertEqual(cost.for_shape(10, self.length + 1, self.caps), 0.0)
        self.assertEqual(cost.for_shape(10, self.length, (8, 7, 10, 8)), 0.0)
        self.assertEqual(cost.for_shape(11, self.length, self.caps), 0.0)

    def test_reset_discards_learned_and_pending_evidence(self):
        cost = allocation.ColdTailCost()
        cost.observe(1, self.length, (8, 1), self.caps, self.counts, (0.05, 0.055, 0.053, 0.054), 0, {8})
        cost.observe(2, self.length, (8, 1), self.caps, self.counts, (0.02, 0.055, 0.053, 0.054), 0, {1, 8})
        self.assertGreater(cost.for_shape(2, self.length, self.caps), 0.0)
        next_counts = (34, 63, 49, 46)
        cost.observe(3, self.length, (8, 2), self.caps, next_counts, (0.05, 0.055, 0.053, 0.054), 0, {1, 8})
        cost.reset()
        self.assertEqual(cost.for_shape(3, self.length, self.caps), 0.0)
        cost.observe(4, self.length, (8, 2), self.caps, next_counts, (0.02, 0.055, 0.053, 0.054), 0, {1, 2, 8})
        self.assertEqual(cost.for_shape(4, self.length, self.caps), 0.0)

    def test_rejects_incomparable_or_stale_measurements(self):
        cases = (
            ("peer throughput changed", 2, self.caps, (0.02, 0.10, 0.053, 0.054)),
            ("peer cap changed", 2, (8, 7, 10, 8), (0.02, 0.055, 0.053, 0.054)),
            ("observations not consecutive", 3, self.caps, (0.02, 0.055, 0.053, 0.054)),
            ("gain below timing margin", 2, self.caps, (0.048, 0.055, 0.053, 0.054)),
        )
        for reason, phase, caps, times in cases:
            with self.subTest(reason=reason):
                cost = allocation.ColdTailCost()
                cost.observe(1, self.length, (8, 1), self.caps, self.counts, (0.05, 0.055, 0.053, 0.054), 0, {8})
                cost.observe(phase, self.length, (8, 1), caps, self.counts, times, 0, {1, 8})
                self.assertEqual(cost.for_shape(phase, self.length, caps), 0.0)


if __name__ == "__main__":
    unittest.main()
