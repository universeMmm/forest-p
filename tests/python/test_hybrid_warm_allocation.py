"""CPU integration checks for negotiated M5 warm allocation."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _slow_rank_probe, hybrid


class HybridWarmUplinkPriorityTests(unittest.TestCase):
    _current = [74, 50, 4]
    _ordinary = [53, 38, 37]
    _caps = [4, 4, 4]
    _delay = 2.1527233427623287

    def trainer(self, *, uplink_first, delay=_delay, rates=(451.359, 317.292, 308.215), slow_peer=False,
                current=_current, ordinary=_ordinary, caps=_caps, widths=(4, 2), earlier_widths=(),
                group_bounds=False, legacy_group_paced=False):
        # Replay the committed decisions at the exchange boundary. The real step still
        # selects and consumes the next allocation using both production planners.
        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.rank, trainer.world_size, trainer.dynamic, trainer.torch = 0, len(current), True, torch
        trainer._failed = trainer._align_local_pair = trainer._route_feedback = False
        trainer._cold_cpu = trainer._operator_routing = trainer._warm_tail = None
        trainer._history = [dict(allocations=current)] * 9
        trainer._changes = 0
        trainer._rates = list(rates)
        trainer._observed, trainer._totals = [True] * len(current), [0] * len(current)
        trainer._plan = lambda samples, index: list(current if index == 9 else ordinary)
        trainer._pending_warm_allocation = trainer._pending_uplink = None
        trainer._groups, trainer._uplink_cap_agnostic = [[0, 1], list(range(2, len(current)))], True
        trainer._warm_allocation_rank = 0
        trainer._warm_allocation_cap_agnostic = trainer._warm_allocation_mixed_caps = True
        trainer._warm_allocation_group_paced = legacy_group_paced
        trainer._warm_allocation_uplink_first = uplink_first
        trainer._warm_allocation_group_bounds = group_bounds
        trainer._warm_cold_cost = None
        trainer._warm_allocation_history = hybrid.WarmTailPlanner()
        if earlier_widths:
            trainer._warm_allocation_history.observe(8, earlier_widths)
        probe = trainer._slow_probe_algorithm = _slow_rank_probe
        trainer._slow_probe_enabled = trainer._slow_rank_recovery = True
        trainer._slow_probe_layout = tuple(range(len(current)))
        normal_times = tuple(count / rate for count, rate in zip(current, rates, strict=True))
        sample = probe.Sample(tuple(current), tuple(caps), normal_times, ())
        trainer._slow_probe_state = probe.State(trainer._slow_probe_layout, (sample,) * 3, last_phase=8)

        warm = hybrid._warm_allocation
        proof = warm.pack_widths(current[0], caps[0], widths)
        offers = [warm.offer(current, 8, cap, 8, proof if rank == 0 else None) for rank, cap in enumerate(caps)]
        warm_evidence = warm.collect(offers, current, 0, allow_mixed=True)

        def exchange(phase, compute, reduce):
            times = [count / rate for count, rate in zip(trainer._host_counts, trainer._rates, strict=True)]
            record = dict(times_s=times, probe_caps=list(caps))
            if phase == "9":
                if slow_peer:
                    times[1] = 10.
                record.update({warm.CAPABILITY: warm_evidence, hybrid._UPLINK_PLAN: [[0., delay], None]})
            return record

        trainer._exchange = exchange
        return trainer

    def step(self, trainer, length=8):
        return trainer.step(sum(self._ordinary), None, microbatch_size=self._caps[0], sequence_length=length)

    def test_confirmed_uplink_takes_priority_only_when_negotiated(self):
        for uplink_first in (True, False):
            with self.subTest(uplink_first=uplink_first):
                trainer = self.trainer(uplink_first=uplink_first)
                first = self.step(trainer)
                expected = [72, 52, 4] if uplink_first else [54, 37, 37]
                self.assertEqual(first["allocations"], self._current)
                self.assertEqual(first["slow_rank_probe"]["public_next"], self._ordinary)
                self.assertIs(first["uplink_dispatch"]["applied"], uplink_first)
                self.assertEqual(first["next_allocations"], expected)
                self.assertEqual(self.step(trainer)["allocations"], expected)

    def test_no_useful_uplink_keeps_warm_fallback(self):
        for delay in (0., .0001):
            with self.subTest(delay=delay):
                trainer = self.trainer(uplink_first=True, delay=delay)
                result = self.step(trainer)
                self.assertFalse(result["uplink_dispatch"]["applied"])
                self.assertEqual(result["warm_allocation"]["ordinary"], self._ordinary)
                self.assertEqual(result["next_allocations"], [54, 37, 37])
                self.assertEqual(self.step(trainer, length=4)["allocations"], self._ordinary)

    def test_shape_change_keeps_uplink_without_optional_local_warm_shift(self):
        trainer = self.trainer(uplink_first=True, rates=(450., 310., 310.))
        result = self.step(trainer)
        dispatch = result["uplink_dispatch"]
        self.assertTrue(dispatch["applied"])
        self.assertEqual(dispatch["cap_tail"], dict(length=8, original=[73, 51, 4], warm_m5_widths=True))
        self.assertEqual(result["next_allocations"], [74, 50, 4])
        self.assertEqual(self.step(trainer, length=4)["allocations"], [73, 51, 4])

    def test_active_slow_probe_takes_priority_over_both_adjustments(self):
        trainer = self.trainer(uplink_first=True, slow_peer=True)
        result = self.step(trainer)
        self.assertEqual(result["slow_rank_probe"]["action"], "probe")
        self.assertEqual(result["slow_rank_probe"]["rank"], 1)
        self.assertFalse(result["uplink_dispatch"]["applied"])
        self.assertNotIn("warm_allocation", result)
        self.assertEqual(result["next_allocations"][1], 1)
        self.assertEqual(sum(result["next_allocations"]), sum(self._ordinary))

    def test_mixed_caps_preserve_uplink_sample_floors_and_deadline(self):
        cases = (
            # The local CPU would get four rows instead of its six-row floor.
            ("floor", [9, 6, 4, 7], [5, 7, 19, 1], [9, 9, 5, 12], 9., 7,
             [10, 8, 10, 7], [14, 4, 10, 7]),
            # The local CPU would take 11 s when the solved deadline is less than 9 s.
            ("deadline", [9, 7, 3, 4], [16, 1, 17, 19], [5, 11, 4, 12], 8., 7,
             [17, 8, 3, 4], [14, 11, 3, 4]),
        )
        for name, caps, rates, ordinary, delay, width, uplink, legacy_warm in cases:
            current = [width, sum(ordinary[:2]) - width, *ordinary[2:]]
            for group_bounds in (True, False):
                with self.subTest(bound=name, negotiated=group_bounds):
                    trainer = self.trainer(uplink_first=True, group_bounds=group_bounds, caps=caps, rates=rates,
                                           legacy_group_paced=True, ordinary=ordinary, current=current, delay=delay,
                                           widths=[width])
                    args = dict(microbatch_size=caps[0], sequence_length=8)
                    first = trainer.step(sum(ordinary), None, **args)
                    expected = uplink if group_bounds else legacy_warm
                    self.assertTrue(first["uplink_dispatch"]["applied"])
                    self.assertEqual(first["next_allocations"], expected)
                    self.assertEqual(trainer.step(sum(ordinary), None, **args)["allocations"], expected)

    def test_mixed_caps_search_other_warm_width_when_nearest_misses_deadline(self):
        # Seven M5 rows would send 16 to the CPU, which takes 3.2 s. Nine M5 rows
        # keep the original ~3.056 s deadline and still execute familiar widths.
        for legacy_group_paced in (True, False):
            with self.subTest(legacy_group_paced=legacy_group_paced):
                trainer = self.trainer(uplink_first=True, group_bounds=True, legacy_group_paced=legacy_group_paced,
                                       current=[3, 17, 6, 12], ordinary=[14, 6, 6, 12], caps=[3, 8, 6, 5],
                                       rates=[3, 5, 19, 9], delay=2.5, widths=[3], earlier_widths=[1])
                first = trainer.step(38, None, microbatch_size=3, sequence_length=8)
                self.assertEqual(first["next_allocations"], [9, 14, 10, 5])
                self.assertEqual(first["uplink_dispatch"]["cap_tail"],
                                 dict(length=8, original=[8, 15, 10, 5], warm_m5_widths=True))
                following = trainer.step(38, None, microbatch_size=3, sequence_length=4)
                self.assertEqual(following["allocations"], [8, 15, 10, 5])

    def test_confirmed_cold_tail_cost_allows_only_the_m5_move(self):
        ordinary = [9, 11, 10, 10]
        caps = [8, 6, 4, 4]
        uplink = [15, 12, 7, 6]
        full_m5 = [16, 11, 7, 6]

        def cost(confirmed):
            model = hybrid._warm_allocation.ColdTailCost()
            model.observe(7, 8, [8, 1], caps, [33, 3, 2, 2],
                          [.40, 3 / 120, 2 / 150, 2 / 140], 0, {8})
            if confirmed:
                model.observe(8, 8, [8], caps, [32, 4, 2, 2],
                              [.16, 4 / 120, 2 / 150, 2 / 140], 0, {8, 1})
            return model

        for evidence in ("none", "cold_only", "confirmed"):
            with self.subTest(evidence=evidence):
                trainer = self.trainer(uplink_first=True, group_bounds=True, current=[16, 10, 7, 7],
                                       ordinary=ordinary, caps=caps, rates=[140, 120, 150, 140],
                                       delay=.06, widths=[8])
                if evidence != "none":
                    trainer._warm_cold_cost = cost(evidence == "confirmed")
                args = dict(microbatch_size=8, sequence_length=8)
                result = trainer.step(sum(ordinary), None, **args)
                dispatch = result["uplink_dispatch"]
                self.assertTrue(dispatch["applied"])
                if evidence == "confirmed":
                    self.assertEqual(result["next_allocations"], full_m5)
                    self.assertEqual(dispatch["cap_tail"]["original"], uplink)
                    self.assertGreater(dispatch["cap_tail"]["cold_tail_allowance_s"], 0)
                    self.assertLess(full_m5[1] / 120, uplink[1] / 120)
                    self.assertEqual(full_m5[2:], uplink[2:])
                    self.assertGreater(trainer._warm_cold_cost.for_shape(10, 8, caps), 0)
                    exchange = trainer._exchange

                    def change_cpu_team(phase, compute, reduce):
                        record = exchange(phase, compute, reduce)
                        self.assertNotIn(hybrid._warm_allocation.CAPABILITY, record)
                        record["changed_cpu_teams"] = [1]
                        return record

                    trainer._exchange = change_cpu_team
                else:
                    self.assertEqual(result["next_allocations"], uplink)
                    self.assertNotIn("cap_tail", dispatch)
                self.assertEqual(trainer.step(sum(ordinary), None, **args)["allocations"],
                                 result["next_allocations"])
                if evidence == "confirmed":
                    self.assertEqual(trainer._warm_cold_cost.for_shape(10, 8, caps), 0)

        # A move to the familiar one-row M5 tail would add a CPU row past its deadline.
        trainer = self.trainer(uplink_first=True, group_bounds=True, current=[17, 9, 7, 7],
                               ordinary=ordinary, caps=caps, rates=[120, 120, 150, 140],
                               delay=.01, widths=[8, 1])
        trainer._warm_cold_cost = cost(confirmed=True)
        result = trainer.step(sum(ordinary), None, microbatch_size=8, sequence_length=8)
        self.assertTrue(result["uplink_dispatch"]["applied"])
        self.assertEqual(result["next_allocations"], [10, 10, 10, 10])
        self.assertNotIn("cap_tail", result["uplink_dispatch"])


class _CPUTrainer(hybrid.HybridTrainer):
    """Advertise accelerators in the real init exchange with CPU tensors."""

    warm_rank = 1
    cuda_rank = None
    legacy_cap_rank = None
    legacy_uplink_first_rank = None
    legacy_group_bounds_rank = None
    legacy_cold_tail_cost_rank = None

    def _exchange(self, phase, local, combine):
        if phase != "init":
            return super()._exchange(phase, local, combine)
        if self.rank == self.warm_rank:
            self._warm_tail = hybrid.WarmTailPlanner()

        def describe():
            header, data = local()
            if self.rank == self.warm_rank:
                header["device"] = "mps"
            if self.rank == self.cuda_rank:
                header["device"] = "cuda:0"
            if self.rank == self.legacy_cap_rank:
                header.pop(hybrid._warm_allocation.CAP_AGNOSTIC, None)
            if self.rank == self.legacy_uplink_first_rank:
                header.pop(hybrid._warm_allocation.UPLINK_FIRST, None)
            if self.rank == self.legacy_group_bounds_rank:
                header.pop(hybrid._warm_allocation.GROUP_BOUNDS, None)
            if self.rank == self.legacy_cold_tail_cost_rank:
                header.pop(hybrid._warm_allocation.COLD_TAIL_COST, None)
            return header, data

        return super()._exchange(phase, describe, combine)


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridWarmAllocationTests(unittest.TestCase):
    def run_case(self, grouped, first, ordinary, lengths, caps, hints, *, legacy_cap=None, error=None):
        total = sum(first)
        self.assertEqual(sum(ordinary), total)
        store = local_test_store(timeout=5)
        groups = [[0], [1, 2]]
        slots = {i: SimpleNamespace(buf=bytearray(4), size=4) for i in groups[1]}

        class Trainer(_CPUTrainer):
            legacy_cap_rank = legacy_cap

        def discover(store, prefix, rank, world_size, weights, gradients, *, group_fallback):
            self.assertTrue(group_fallback)
            bus = hybrid._HostMemory(rank, store)
            if rank in groups[1]:
                bus.slots = slots.copy()
            return groups, bus

        def worker(rank):
            model = torch.nn.ParameterDict({"weight": torch.nn.Parameter(torch.tensor(.25))})
            optimizer = torch.optim.SGD(model.parameters(), lr=.25, momentum=.5) if rank == 0 else None
            trainer = Trainer(model, optimizer, store, rank=rank, world_size=3,
                              device="cpu", prefix="warm-allocation", dynamic=True)
            try:
                self.assertEqual(trainer._warm_allocation_rank, 1)
                self.assertEqual(trainer._groups, groups if grouped else None)
                # Keep the ordinary dispatcher reproducible while letting the negotiated override,
                # host packing, sample checks, optimizer update and full ACK all run normally.
                trainer._plan = lambda samples, index: list(first if index == 0 else ordinary)
                spans = []

                def loss(start, stop):
                    spans.append((start, stop))
                    target = torch.arange(start, stop, dtype=torch.float32) / total
                    return (model["weight"] - target).square().mean()

                initial = trainer.step(total, loss, microbatch_size=16, sequence_length=48, next_sequence_length=48)
                self.assertEqual(initial["allocations"], list(first))
                self.assertEqual(initial["warm_allocation"], dict(ordinary=list(ordinary), sequence_length=48, cap=16))
                self.assertEqual(initial["next_allocations"], list(first))
                self.assertEqual(trainer._warm_allocation_history.known_widths(48), {16, 8})
                self.assertEqual(spans, self.ranges(first, rank, 16))
                spans.clear()
                step_args = dict(microbatch_size=caps[rank], sequence_length=lengths[rank],
                                 next_sequence_length=hints[rank])
                weight_before = model["weight"].item()
                mean_target = (total - 1) / (2 * total)
                first_gradient = 2 * (.25 - mean_target)
                self.assertAlmostEqual(weight_before, .25 - .25 * first_gradient, places=6)
                if error is not None:
                    if optimizer is not None:
                        momentum = optimizer.state[model["weight"]]["momentum_buffer"].clone()
                    with self.assertRaisesRegex(RuntimeError, error) as failure:
                        trainer.step(total, loss, **step_args)
                    self.assertEqual(model["weight"].item(), weight_before)
                    if optimizer is not None:
                        torch.testing.assert_close(optimizer.state[model["weight"]]["momentum_buffer"], momentum,
                                                   rtol=0, atol=0)
                    self.assertEqual(trainer.report()["steps"], 1)
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        trainer.step(total, loss)
                    return str(failure.exception)

                second = trainer.step(total, loss, **step_args)
                revised_cap = caps == (16,) * 3 or legacy_cap is None
                chosen = first if lengths == (48,) * 3 and revised_cap else ordinary
                self.assertEqual(second["allocations"], list(chosen))
                self.assertEqual(spans, self.ranges(chosen, rank, caps[rank]))
                momentum = .5 * first_gradient + 2 * (weight_before - mean_target)
                self.assertAlmostEqual(model["weight"].item(), weight_before - .25 * momentum, places=6)
                return model["weight"].item()
            finally:
                trainer.close()

        with (patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0 if grouped else 1_000),
              patch.object(hybrid, "_discover_host_memory", side_effect=discover) as probed,
              ThreadPoolExecutor(max_workers=3) as pool):
            results = list(pool.map(worker, range(3)))
        self.assertEqual(probed.call_count, 3 if grouped else 0)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(store.num_keys(), 0)

    @staticmethod
    def ranges(counts, rank, cap):
        start = sum(counts[:rank])
        end = start + counts[rank]
        width = counts[rank] if cap is None else cap
        return [(i, min(i + width, end)) for i in range(start, end, width)]

    def check_uplink_warm_handshake(self, world_size, *, cuda=None, legacy_uplink=None, legacy_bounds=None,
                                   legacy_cold_cost=None):
        groups = [[0, 1], list(range(2, world_size))]
        nodes = (0, 0) + (1,) * (world_size - 2)
        size = 1 << 20
        slots = {rank: SimpleNamespace(buf=bytearray(size), size=size) for rank in range(world_size)}

        def discover(store, prefix, rank, size_world, weight_bytes, gradient_bytes, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((size_world, weight_bytes, gradient_bytes), (world_size, size, size))
            memory = hybrid._HostMemory(rank, store)
            members = next(group for group in groups if rank in group)
            memory.slots = {member: slots[member] for member in members}
            return groups, memory

        store = local_test_store(timeout=5)

        class Trainer(_CPUTrainer):
            warm_rank = 0
            cuda_rank = cuda
            legacy_uplink_first_rank = legacy_uplink
            legacy_group_bounds_rank = legacy_bounds
            legacy_cold_tail_cost_rank = legacy_cold_cost

        def worker(rank):
            vector = torch.nn.Parameter(torch.full((size // 4,), .25 + rank, dtype=torch.float32))
            model = torch.nn.ParameterDict({"weight": vector})
            optimizer = torch.optim.SGD(model.parameters(), lr=.25) if rank == 0 else None
            trainer = Trainer(model, optimizer, store, rank=rank, world_size=world_size, device="cpu",
                              prefix="warm-uplink-init", _cluster_nodes=nodes, _native_libuv=True)
            try:
                self.assertEqual(trainer._groups, groups)
                self.assertEqual(trainer._uplink_bytes, size)
                self.assertEqual(trainer._warm_allocation_rank, 0)
                self.assertIs(trainer._warm_allocation_uplink_first, legacy_uplink is None)
                bounded = legacy_uplink is None and legacy_bounds is None
                self.assertIs(trainer._warm_allocation_group_bounds, bounded)
                if bounded and legacy_cold_cost is None:
                    self.assertIsInstance(trainer._warm_cold_cost, hybrid._warm_allocation.ColdTailCost)
                else:
                    self.assertIsNone(trainer._warm_cold_cost)
                if cuda is not None:
                    self.assertFalse(trainer._warm_allocation_group_paced)
                self.assertEqual(vector[0].item(), .25)
            finally:
                trainer.close()

        with (patch.object(hybrid, "_native_tcp_connection", return_value=True),
              patch.object(hybrid, "_discover_host_memory", side_effect=discover),
              ThreadPoolExecutor(max_workers=world_size) as pool):
            list(pool.map(worker, range(world_size)))
        self.assertEqual(store.num_keys(), 0)

    def test_uplink_first_requires_every_init_offer(self):
        for legacy_rank in (None, 2):
            with self.subTest(legacy_rank=legacy_rank):
                self.check_uplink_warm_handshake(3, legacy_uplink=legacy_rank)

    def test_bounded_warming_requires_every_init_offer_in_two_gpu_topology(self):
        for legacy_rank in (None, 2):
            with self.subTest(legacy_rank=legacy_rank):
                self.check_uplink_warm_handshake(4, cuda=2, legacy_bounds=legacy_rank)

    def test_strict_bounds_still_negotiated_when_one_rank_lacks_cold_tail_cost(self):
        self.check_uplink_warm_handshake(4, cuda=2, legacy_cold_cost=2)

    def test_forecast_applies_and_common_length_changes_use_ordinary_shards(self):
        for grouped in (False, True):
            for length, cap in ((48, 16), (64, 16), (48, 8)):
                with self.subTest(grouped=grouped, length=length, cap=cap):
                    self.run_case(grouped, (30, 24, 30), (32, 20, 32), (length,) * 3, (cap,) * 3, (None,) * 3)

    def test_each_rank_can_change_or_remove_its_cap_after_a_common_plan(self):
        for grouped in (False, True):
            for caps in ((16, 8, 16), (16, 16, None), (8, 16, 16)):
                with self.subTest(grouped=grouped, caps=caps):
                    self.run_case(grouped, (79, 40, 73), (80, 39, 73), (48,) * 3, caps, (None,) * 3)

    def test_legacy_rank_retains_original_guard_even_when_its_local_count_matches(self):
        # Rank 2 still owns 73 samples. Checking only n on each rank would incorrectly commit this step.
        for grouped in (False, True):
            for legacy in (0, 2):
                with self.subTest(grouped=grouped, legacy=legacy):
                    self.run_case(grouped, (79, 40, 73), (80, 39, 73), (48,) * 3, (16, 16, 8),
                                  (None,) * 3, legacy_cap=legacy, error="warm allocation sample plan")

    def test_replicas_with_disagreeing_lengths_fail_before_the_optimizer(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                self.run_case(grouped, (79, 40, 73), (80, 39, 73), (48, 48, 64), (16, 16, 8),
                              (None,) * 3, error="assigned samples|warm allocation sample plan")

    def test_invalid_next_length_is_a_collective_failure_before_the_optimizer(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                self.run_case(grouped, (30, 24, 30), (32, 20, 32), (48,) * 3, (16,) * 3,
                              (48, 48, True), error="next_sequence_length")


if __name__ == "__main__":
    unittest.main()
