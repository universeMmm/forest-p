"""CPU checks for cross-device sample assignment, Store transport and FP32 reduction."""

from concurrent.futures import ThreadPoolExecutor
from sys import float_info
from threading import Event, local
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _cpu_cap_rate
from forest_p.hybrid import HybridTrainer, _HostMemory, _allocate, _m5_split_copy, _tensor_bytes


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridTests(unittest.TestCase):
    def run_group(self, workers, fn):
        store = local_test_store()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn, rank, store) for rank in range(workers)]
            results = [f.result(timeout=25) for f in futures]
        self.assertEqual(store.num_keys(), 0)
        return results

    def test_partition_limits_empty_small_and_skewed_batches(self):
        for n in (0, 1, 2, 4, 7, 128):
            for step in range(4):
                counts = _allocate(n, [1., 1000., 1., 20.], step)
                self.assertEqual(sum(counts), n)
                if n >= 4:
                    self.assertGreaterEqual(min(counts), 1)
        self.assertEqual([_allocate(1, [1.] * 4, i).index(1) for i in range(4)], list(range(4)))
        self.assertGreater(_allocate(100, [1., 10.], 0)[1], 80)

    def test_partition_handles_finite_rates_with_overflowing_intermediates(self):
        peak = float_info.max
        for rates in ([peak, peak / 4], [peak / 4, peak / 16]):
            with self.subTest(rates=rates):
                self.assertEqual(_allocate(100, rates, 0), [79, 21])

    def test_large_integer_batch_covers_every_sample_and_rotates_remainders(self):
        total = 2**63 - 1
        leading, extra = divmod(total, 3)

        def worker(rank, store):
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.zero_()
            opt = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
            trainer = HybridTrainer(model, opt, store, rank=rank, world_size=3, device="cpu",
                                    prefix="large-sample-count", dynamic=False)
            try:
                for step in range(3):
                    expected = [leading + int((i - step) % 3 < extra) for i in range(3)]
                    calls = []

                    def compute(begin, end):
                        calls.append((begin, end))
                        return model.weight.sum()

                    record = trainer.step(total, compute)
                    self.assertEqual(record["allocations"], expected)
                    self.assertEqual(calls, [(sum(expected[:rank]), sum(expected[:rank + 1]))])
                self.assertEqual(trainer.report()["samples_by_rank"], [total] * 3)
                self.assertEqual(model.weight.item(), -.375)
            finally:
                trainer.close()

        self.run_group(3, worker)

    def test_large_sample_rate_observations_preserve_committed_training(self):
        clock = local()
        large = 10**308
        batches = ((large, .5), (large, .5), (large, .125), (10 * large, .5), (4, .5))

        def worker(rank, store):
            clock.seconds = 0.
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.ones(()))
            opt = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
            trainer = HybridTrainer(model, opt, store, rank=rank, world_size=2, device="cpu",
                                    prefix="extreme-sample-rate")
            try:
                for step, (total, seconds) in enumerate(batches, 1):
                    chunk = total // 2

                    def compute(begin, end):
                        self.assertEqual((begin, end), (rank * chunk, (rank + 1) * chunk))
                        clock.seconds += seconds
                        return model.weight.square()

                    record = trainer.step(total, compute)
                    self.assertEqual(record["step"], step)
                    self.assertEqual(record["allocations"], [chunk, chunk])
                    self.assertEqual(record["next_allocations"], [chunk, chunk])
                    self.assertAlmostEqual(record["loss"], .75 ** (2 * (step - 1)))
                    self.assertEqual(model.weight.item(), .75 ** step)
                    self.assertTrue(all(0 < rate <= float_info.max for rate in trainer._rates))
                report = trainer.report()
                self.assertEqual(report["steps"], len(batches))
                self.assertEqual(report["samples_by_rank"], [sum(total // 2 for total, _ in batches)] * 2)
            finally:
                trainer.close()

        with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
            self.run_group(2, worker)

    def test_mutating_diagnostics_does_not_change_history_or_later_training(self):
        clock = local()

        def worker(rank, store):
            clock.seconds = 0.
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.zero_()
            opt = torch.optim.SGD(model.parameters(), lr=.25) if rank == 0 else None
            trainer = HybridTrainer(model, opt, store, rank=rank, world_size=3, device="cpu",
                                    prefix="diagnostic-snapshot", _cluster_nodes=(0, 1, 2))

            def compute(begin, end):
                clock.seconds += end - begin
                return model.weight.sum()

            try:
                first = trainer.step(6, compute)
                first.pop("allocations")
                first["slow_rank_probe"]["public_next"].clear()
                interim = trainer.report()["history"][0]
                self.assertEqual(interim["allocations"], [2, 2, 2])
                self.assertEqual(interim["slow_rank_probe"]["public_next"], [2, 2, 2])
                interim["allocations"][0] = 123
                interim["slow_rank_probe"]["public_next"].clear()
                second = trainer.step(6, compute)
                self.assertEqual(second["allocations"], [2, 2, 2])
                self.assertEqual(model.weight.item(), -.5)
                report = trainer.report()
                self.assertEqual(report["steps"], 2)
                self.assertEqual(report["dispatch_changes"], 0)
                self.assertEqual(report["history"][0]["allocations"], [2, 2, 2])
                self.assertEqual(report["history"][0]["slow_rank_probe"]["public_next"], [2, 2, 2])
            finally:
                trainer.close()

        with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
            self.run_group(3, worker)

    def test_grouped_gradient_reduction_keeps_shared_slots_private_under_dispatch(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class DispatchMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        trainer = HybridTrainer.__new__(HybridTrainer)
        trainer.torch = torch
        trainer._trainable = [torch.nn.Parameter(torch.zeros(4))]
        frame = _tensor_bytes(torch.arange(4, dtype=torch.float32))
        with memoryview(bytearray(frame)) as shared, shared.toreadonly() as readonly:
            with patch.object(torch, "frombuffer", wraps=torch.frombuffer) as frombuffer:
                _, ordinary = trainer._sum_gradients([([True], shared, .5)])
                source = frombuffer.call_args.args[0]
                if trainer._can_reduce_gradient_buffer():
                    self.assertIs(source, shared)
                else:
                    self.assertIs(type(source), bytearray)
                _, mapped = trainer._sum_gradients([([True], readonly, .5)])
                self.assertIs(type(frombuffer.call_args.args[0]), bytearray)
                with DispatchMode():
                    self.assertFalse(trainer._can_reduce_gradient_buffer())
                    _, dispatched = trainer._sum_gradients([([True], shared, .5)])
                self.assertIs(type(frombuffer.call_args.args[0]), bytearray)
                with patch.object(torch._ops, "_len_torch_dispatch_stack_pre_dispatch", return_value=1, create=True):
                    _, pre_dispatched = trainer._sum_gradients([([True], shared, .5)])
                self.assertIs(type(frombuffer.call_args.args[0]), bytearray)
            self.assertEqual(bytes(shared), frame)
        expected = torch.tensor([0., .5, 1., 1.5])
        for value in (ordinary, mapped, dispatched, pre_dispatched):
            self.assertTrue(torch.equal(value, expected))

    def test_large_gradient_frames_are_only_borrowed_by_plain_cpu_operations(self):
        trainer = HybridTrainer.__new__(HybridTrainer)
        trainer.torch = torch
        parameter = torch.nn.Parameter(torch.zeros(4))
        trainer._trainable = [parameter]
        values = torch.tensor([1., -2., 3., -4.])
        frame = _tensor_bytes(values)

        def individual():
            trainer._install_individual_gradients([({"mask": [True]}, frame)], [1], 1)
            return parameter.grad

        def grouped():
            return trainer._sum_gradients([([True], frame, 1.)])[1]

        with patch("forest_p.hybrid._CHUNK", len(frame)), \
             patch.object(torch, "frombuffer", wraps=torch.frombuffer) as frombuffer:
            for reduce in (individual, grouped):
                result = reduce()
                if trainer._can_reduce_gradient_buffer():
                    self.assertIs(frombuffer.call_args.args[0], frame)
                else:
                    self.assertIs(type(frombuffer.call_args.args[0]), bytearray)
                torch.testing.assert_close(result, values, rtol=0., atol=0.)
                result.zero_()
                self.assertEqual(frame, _tensor_bytes(values))

                with patch.object(torch._ops, "_len_torch_dispatch_stack_pre_dispatch", return_value=1, create=True):
                    torch.testing.assert_close(reduce(), values, rtol=0., atol=0.)
                self.assertIs(type(frombuffer.call_args.args[0]), bytearray)

    def test_root_optimizer_accepts_model_subsets_and_checks_parameter_identity(self):
        model = torch.nn.ParameterList(torch.nn.Parameter(torch.ones(1)) for _ in range(3))
        model.append(model[2])
        groups = [{"params": [model[3]]}, {"params": [model[0]]}]
        optimizer = torch.optim.SGD(groups, lr=.25)

        def trainer(opt):
            return HybridTrainer(model, opt, local_test_store(), rank=0, world_size=1,
                                 device="cpu", prefix="membership")

        session = trainer(optimizer)
        session.step(1, lambda begin, end: model[0].sum() + 2 * model[2].sum())
        self.assertEqual([p.item() for p in model], [.75, 1., .5, .5])
        foreign = torch.nn.Parameter(model[0].detach().clone())
        for invalid in (None, torch.optim.SGD([model[2], foreign], lr=.25)):
            with self.assertRaisesRegex(RuntimeError, "Rank 0 needs an optimizer"):
                trainer(invalid)
        model[0] = foreign
        with self.assertRaisesRegex(RuntimeError, "rebound"):
            session.step(1, lambda begin, end: model[0].sum())

    def test_m5_dense_gradient_ownership_and_oom_fallback(self):
        if not torch.backends.mps.is_available() or _m5_split_copy(torch) is None:
            self.skipTest("requires the M5 split copy")

        def worker(rank, store):
            device = "mps" if rank == 0 else "cpu"
            model = torch.nn.ParameterList(
                torch.nn.Parameter(torch.ones(131_072, device=device)) for _ in range(2))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False, fused=False) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=3,
                                    device=device, prefix="dense", dynamic=False)
            try:
                if rank == 0:
                    original = trainer._split_copy
                    self.assertIsNotNone(original)

                    def split(flat, sizes):
                        if trainer.report()["steps"]:
                            raise MemoryError("allocation failed")
                        return original(flat, sizes)

                    trainer._split_copy = Mock(side_effect=split)

                def loss(start, stop):
                    self.assertEqual(stop, start + 1)
                    return (model[0].sum() + 3 * model[1].sum()) * (start + 1)

                trainer.step(3, loss)
                if rank == 0:
                    retained = model[0].grad
                    self.assertIsNone(retained._base)
                    self.assertNotEqual(retained.untyped_storage().data_ptr(),
                                        model[1].grad.untyped_storage().data_ptr())
                    retained.detach_().fill_(23)
                    self.assertTrue(torch.all(model[1].grad == 6).item())
                trainer.step(3, loss)
                if rank == 0:
                    self.assertEqual(trainer._split_copy.call_count, 2)
                    self.assertTrue(torch.all(retained == 23).item())
                    self.assertTrue(torch.all(model[0].grad == 2).item())
                    self.assertTrue(torch.all(model[1].grad == 6).item())
                return trainer._weights()
            finally:
                trainer.close()

        with patch("forest_p.hybrid._discover_host_memory", return_value=(None, None)):
            results = self.run_group(3, worker)
        self.assertEqual(len(set(results)), 1)

    def test_m5_grouped_dense_gradient_install_and_fallback(self):
        split_copy = _m5_split_copy(torch) if torch.backends.mps.is_available() else None
        if split_copy is None:
            self.skipTest("requires the M5 split copy")

        size = 60_288  # A 482,304-byte grouped gradient is below the flat-path threshold.
        params = torch.nn.ParameterList(torch.nn.Parameter(torch.ones(size, device="mps")) for _ in range(2))
        trainer = HybridTrainer.__new__(HybridTrainer)
        trainer.torch = torch
        trainer.model = params
        trainer._frozen_base = None
        trainer._parameter_ids = tuple(map(id, params))
        trainer._schema = trainer._current_schema()
        trainer.world_size = 3
        trainer._trainable = trainer._state = list(params)
        trainer._groups = [[0], [1, 2]]
        trainer._host_counts = [1, 1, 1]
        trainer._slow_probe_enabled = False
        trainer._route_feedback = False
        trainer._operator_routing = None
        trainer.optimizer = torch.optim.AdamW(params.parameters(), foreach=False, fused=False)

        def split_then_fail(flat, sizes):
            if trainer._split_copy.call_count == 2:
                raise MemoryError("simulated split allocation failure")
            self.assertEqual(flat.device.type, "mps")
            self.assertEqual(sizes, [size, size])
            return split_copy(flat, sizes)

        trainer._split_copy = Mock(side_effect=split_then_fail)
        local = torch.zeros(size * 2, dtype=torch.float32, device="cpu")
        local[:size].fill_(1)
        local[size:].fill_(3)
        remote = _tensor_bytes(torch.full_like(local, 2))
        reports = [(dict(total=3, trainable=[True, True], mask=[True, True],
                         members=[(rank, 1, 0., 0., len(remote)) for rank in group]), data)
                   for group, data in zip(trainer._groups, (local, remote))]

        trainer._finish_groups(reports)
        first, second = (p.grad for p in params)
        self.assertEqual(trainer._split_copy.call_count, 1)
        self.assertIsNone(first._base)
        self.assertNotEqual(first.untyped_storage().data_ptr(), second.untyped_storage().data_ptr())
        self.assertTrue(torch.all(first == 3).item())
        self.assertTrue(torch.all(second == 5).item())
        first.fill_(0)
        self.assertTrue(torch.all(second == 5).item())

        trainer._finish_groups(reports)
        self.assertEqual(trainer._split_copy.call_count, 2)
        self.assertTrue(torch.all(params[0].grad == 3).item())
        self.assertTrue(torch.all(params[1].grad == 5).item())
        self.assertTrue(torch.all(first == 0).item())

    def test_disjoint_shards_weighted_partial_grads_and_initial_buffer_broadcast(self):
        class Net(torch.nn.Module):
            def __init__(self, rank):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(float(rank + 1)))
                self.optional = torch.nn.Parameter(torch.tensor(float(2 * rank + 1)))
                self.unused = torch.nn.Parameter(torch.tensor(float(3 * rank + 2)))
                self.register_buffer("marker", torch.tensor([rank], dtype=torch.int64))

            def loss(self, ids):
                y = self.w * ids
                if (ids == 2).any():
                    y = y + self.optional * (ids == 2)
                return (y - .25).square().mean()

        budgets = [6, 5, 1, 0, 8]
        reference = Net(0)
        opt = torch.optim.SGD(reference.parameters(), lr=.005, momentum=.2, weight_decay=.1)
        losses = []
        for n in budgets:
            opt.zero_grad(set_to_none=True)
            if n:
                loss = reference.loss(torch.arange(n, dtype=torch.float32))
                losses.append(float(loss.detach()))
                loss.backward()
                opt.step()
            else:
                losses.append(None)

        def worker(rank, store):
            model = Net(rank)
            optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.2, weight_decay=.1) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=3, device="cpu", prefix="b", dynamic=False)
            slices = []
            for n in budgets:
                owned = []

                def compute(begin, end):
                    owned.extend(range(begin, end))
                    return model.loss(torch.arange(begin, end, dtype=torch.float32))

                trainer.step(n, compute)
                slices.append(owned)
            return trainer.report(), slices, model.state_dict()

        # Also exercise multi-chunk messages with this tiny model.
        with patch("forest_p.hybrid._CHUNK", 16):
            results = self.run_group(3, worker)
        for r, _, state in results:
            self.assertEqual(r, results[0][0])
            self.assertEqual(sum(r["samples_by_rank"]), sum(budgets))
            for a, b in zip(r["history"], losses):
                if b is None:
                    self.assertIsNone(a["loss"])
                else:
                    self.assertAlmostEqual(a["loss"], b, places=5)
            for name, expected in reference.state_dict().items():
                torch.testing.assert_close(state[name], expected, atol=1e-6, rtol=1e-6)
        for i, n in enumerate(budgets):
            self.assertEqual([s for _, runs, _ in results for s in runs[i]], list(range(n)))

    def test_optimizer_rebound_buffer_is_synchronized_on_every_update(self):
        groups = [[0, 1], [2, 3]]
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                slots = [SimpleNamespace(buf=bytearray(32), size=32) for _ in range(4)]

                def discover(store, prefix, rank, *args, **kwargs):
                    bus = _HostMemory(rank, store)
                    bus.slots = {member: slots[member] for member in groups[rank // 2]}
                    return groups, bus

                def worker(rank, store):
                    model = torch.nn.Linear(1, 1, bias=False)
                    with torch.no_grad():
                        model.weight.fill_(1.)
                    model.register_buffer("updates", torch.tensor(rank))
                    optimizer = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
                    if optimizer is not None:
                        def replace_buffer(*_):
                            model.updates = model.updates + 1

                        optimizer.register_step_post_hook(replace_buffer)
                    trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=4, device="cpu",
                                            prefix="optimizer-buffer", dynamic=False)
                    try:
                        self.assertEqual(trainer._groups, groups if grouped else None)
                        observations = []
                        for _ in range(2):
                            trainer.step(4, lambda _start, _stop: model.weight.sum())
                            observations.append((model.updates.item(), model.weight.item()))
                        return observations
                    finally:
                        trainer.close()

                with (patch("forest_p.hybrid._MIN_HOST_STATE_BYTES", 0 if grouped else 1024),
                      patch("forest_p.hybrid._discover_host_memory", discover)):
                    results = self.run_group(4, worker)
                self.assertEqual(results, [[(1, .875), (2, .75)]] * 4)

    def test_collective_mean_handles_finite_losses_whose_weighted_sums_overflow(self):
        peak = float_info.max
        tiny = 1e-300
        cases = (
            (6, (peak, peak, peak), peak),
            (6, (peak, -peak, tiny), tiny / 3),
            (0, (None, None, None), None),
            (1, (peak, None, None), peak),
        )
        groups = [[0], [1, 2]]

        def worker(rank, store):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                model.weight.zero_()
            optimizer = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=3, device="cpu",
                                    prefix="finite-loss", dynamic=False)
            try:
                self.assertEqual(trainer._groups, groups if grouped else None)
                for total, local_losses, expected in cases:
                    def compute(begin, end):
                        self.assertIsNotNone(local_losses[rank])
                        value = model.weight.sum()
                        return (value - value.detach()) + local_losses[rank]

                    self.assertEqual(trainer.step(total, compute)["loss"], expected)
                self.assertEqual(model.weight.item(), -.375)
            finally:
                trainer.close()

        for grouped in (False, True):
            slots = [SimpleNamespace(buf=bytearray(8), size=8) for _ in range(3)]

            def discover(store, prefix, rank, world_size, weight_bytes, grad_bytes, *, group_fallback):
                if not grouped:
                    return None, None
                local = _HostMemory(rank, store)
                local.slots = {i: slots[i] for i in groups[int(rank > 0)]}
                return groups, local

            with (self.subTest(grouped=grouped), patch("forest_p.hybrid._MIN_HOST_STATE_BYTES", 0),
                  patch("forest_p.hybrid._discover_host_memory", discover)):
                self.run_group(3, worker)

    def test_single_gradient_frame_preserves_strided_negative_values(self):
        def worker(rank, store):
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.ones(4))
            optimizer = torch.optim.SGD(model.parameters(), lr=.25, foreach=False) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=2, device="cpu",
                                    prefix="single-gradient", dynamic=False)
            try:
                def compute(begin, end):
                    values = torch.arange(rank + 1, rank + 9, dtype=torch.float32)[::2]
                    model.weight.grad = torch._neg_view(values)
                    return model.weight.detach().sum()

                trainer.step(4, compute)
                torch.testing.assert_close(model.weight, torch.tensor([1.375, 1.875, 2.375, 2.875]),
                                           rtol=0., atol=0.)
            finally:
                trainer.close()

        with patch.object(HybridTrainer, "_plain_tensor_ops", return_value=True), \
             patch.object(torch, "cat", wraps=torch.cat) as cat:
            self.run_group(2, worker)
        cat.assert_not_called()

    def test_empty_gradient_frame_uses_cpu_even_with_a_different_default_device(self):
        def worker(rank, store):
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.empty((0, 3), dtype=torch.float32, device="cpu"))
            optimizer = torch.optim.SGD(model.parameters(), lr=.25) if rank == 0 else None
            updates, ranges = [], []
            if optimizer is not None:
                optimizer.register_step_post_hook(lambda *_: updates.append(True))
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=2, device="cpu",
                                    prefix="empty-gradient", dynamic=False)
            try:
                def compute(begin, end):
                    ranges.append((begin, end))
                    return model.weight.sum()

                with torch.device("meta"):
                    self.assertIsNone(trainer.step(0, compute)["loss"])
                    self.assertEqual(ranges, [])
                    self.assertEqual(updates, [])
                    self.assertIsNone(model.weight.grad)
                    self.assertEqual(trainer.step(2, compute)["loss"], 0.)

                self.assertEqual(ranges, [(rank, rank + 1)])
                self.assertEqual(len(updates), int(rank == 0))
                grad = model.weight.grad
                self.assertEqual((grad.shape, grad.dtype, grad.device),
                                 (model.weight.shape, model.weight.dtype, model.weight.device))
            finally:
                trainer.close()

        self.run_group(2, worker)

    def test_singleton_and_empty_strided_state_is_broadcast(self):
        def worker(rank, store):
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.tensor([2. + rank, -99.])[::2])
            model.register_buffer("tag", torch.tensor([rank], dtype=torch.uint8))
            model.register_buffer("marker", torch.tensor([-1., 3. + rank, -2.])[1::2])
            model.register_buffer("empty", torch.arange(6, dtype=torch.int16)[::2][:0])
            optimizer = torch.optim.SGD(model.parameters(), lr=.25) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=2,
                                    device="cpu", prefix="strided-state", dynamic=False)
            self.assertEqual((model.weight.item(), model.tag.item(), model.marker.item()), (2., 0, 3.))

            def compute(begin, end):
                model.marker.add_(rank + 1)
                return model.weight.mean()

            trainer.step(2, compute)
            self.assertEqual((model.weight.item(), model.tag.item(), model.marker.item()), (1.75, 0, 4.))
            self.assertEqual(model.empty.numel(), 0)
            for value in (model.weight, model.marker, model.empty):
                self.assertEqual(value.stride(), (2,))
            trainer.close()

        self.run_group(2, worker)

    def test_observed_compute_rates_change_the_next_real_assignment(self):
        import threading
        clock = threading.local()

        def worker(rank, store):
            model = torch.nn.Linear(1, 1)
            trainer = HybridTrainer(model, torch.optim.SGD(model.parameters(), lr=.01), store, rank=rank,
                                    world_size=2, device="cpu", prefix="rates")
            clock.value = 0.
            iteration = 0
            def compute(start, stop):
                slower_rank = 0 if iteration < 3 else 1
                clock.value += (stop - start) * (8 if rank == slower_rank else 1)
                return model(torch.ones(stop-start, 1)).sum() / (stop-start)
            samples = []
            for iteration in range(7):
                samples.append(trainer.step(36, compute))
            return samples

        with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.value)):
            runs = self.run_group(2, worker)
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0][0]["allocations"], [18, 18])
        self.assertEqual(runs[0][0]["times_s"], [144., 18.])
        self.assertEqual(runs[0][1]["allocations"], runs[0][0]["next_allocations"])
        self.assertGreater(runs[0][1]["allocations"][1], 29)
        self.assertGreater(runs[0][-1]["allocations"][0], 26)
        self.assertTrue(all(min(r["allocations"]) >= 1 for r in runs[0]))

    def test_cpu_thread_change_updates_the_next_distributed_assignment(self):
        import threading
        local = threading.local()

        def worker(rank, store):
            local.seconds = 0.
            local.threads = 4
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=2,
                                    device="cpu", prefix="thread-change", _cluster_nodes=(0, 1))

            def compute(start, stop):
                local.seconds += (stop - start) / speed
                return model(torch.ones(stop - start, 1)).mean()

            try:
                speed = 1.
                initial = trainer.step(32, compute)
                if rank == 1:
                    local.threads, speed = 8, 4.
                empty = trainer.step(0, compute)
                changed = trainer.step(32, compute)
                following = trainer.step(32, compute)
                return initial, empty, changed, following
            finally:
                trainer.close()

        with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: local.seconds)), \
             patch.object(torch, "get_num_threads", lambda: local.threads):
            runs = self.run_group(2, worker)
        self.assertEqual(runs[0], runs[1])
        initial, empty, changed, following = runs[0]
        for record in (initial, empty, following):
            self.assertNotIn("changed_cpu_teams", record)
        self.assertEqual(changed["changed_cpu_teams"], [1])
        self.assertEqual(changed["allocations"], [16, 16])
        self.assertEqual(changed["times_s"], [16., 4.])
        self.assertEqual(changed["next_allocations"], [13, 19])
        self.assertEqual(following["allocations"], changed["next_allocations"])

    def test_cpu_cap_rate_follows_the_acknowledged_shared_shape(self):
        import threading
        clock = threading.local()

        for case in ("shared", "conflicting forecast", "old follower", "failed application"):
            with self.subTest(case=case):
                class Trainer(HybridTrainer):
                    def _exchange(self, phase, make, combine):
                        if case == "old follower" and phase == "init" and self.rank == 2:
                            def old_offer():
                                header, data = make()
                                header.pop(_cpu_cap_rate.CAPABILITY, None)
                                return header, data
                            return super()._exchange(phase, old_offer, combine)
                        return super()._exchange(phase, make, combine)

                    def _load(self, data):
                        if case == "failed application" and self.rank == 2 and len(self._history) == 1:
                            raise ValueError("planned cap-test application failure")
                        return super()._load(data)

                def worker(rank, store):
                    clock.seconds = 0.
                    model = torch.nn.Linear(1, 1, bias=False)
                    with torch.no_grad():
                        model.weight.fill_(1.)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
                    trainer = Trainer(model, optimizer, store, rank=rank, world_size=3, device="cpu",
                                      prefix="cpu-cap", _cluster_nodes=(0, 1, 1))
                    visits = []

                    def compute(start, stop):
                        clock.seconds += (stop - start) * (2 if rank == 2 and phase else 1)
                        visits[-1].extend(range(start, stop))
                        return model(torch.ones(stop - start, 1)).mean()

                    try:
                        rows = []
                        for phase in range(3):
                            visits.append([])
                            cap = 4 if rank == 2 and phase else 8
                            forecast = 6 if case == "conflicting forecast" and rank == 1 and phase == 1 else 8
                            if case == "failed application" and phase == 1:
                                prior = tuple(trainer._rates)
                                with self.assertRaisesRegex(RuntimeError, "cap-test application failure"):
                                    trainer.step(48, compute, microbatch_size=cap, sequence_length=8,
                                                 next_sequence_length=forecast)
                                self.assertEqual(tuple(trainer._rates), prior)
                                self.assertEqual(len(trainer._history), 1)
                                return rows, visits, None
                            rows.append(trainer.step(48, compute, microbatch_size=cap, sequence_length=8,
                                                     next_sequence_length=forecast))
                        return rows, visits, model.weight.item()
                    finally:
                        trainer.close()

                with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
                    runs = self.run_group(3, worker)
                rows = runs[0][0]
                self.assertTrue(all(peer_rows == rows for peer_rows, _, _ in runs))
                for phase in range(len(rows)):
                    self.assertEqual([i for _, groups, _ in runs for i in groups[phase]], list(range(48)))
                if case == "failed application":
                    self.assertEqual(len(rows), 1)
                    continue
                self.assertEqual(rows[2]["allocations"], rows[1]["next_allocations"])
                self.assertTrue(all(weight == runs[0][2] for _, _, weight in runs))
                if case == "old follower":
                    self.assertTrue(all(_cpu_cap_rate.STATUS not in row for row in rows))
                else:
                    self.assertEqual(rows[1][_cpu_cap_rate.STATUS], {
                        "applied_ranks": [2] if case == "shared" else [],
                        "lengths": [8, 8 if case == "shared" else None],
                    })
                if case == "shared":
                    adjusted_count = rows[2]["allocations"][2]
                else:
                    self.assertLess(adjusted_count, rows[2]["allocations"][2])

    def test_cpu_cap_expansion_requires_every_rank_and_retains_v1_narrowing(self):
        import threading
        clock = threading.local()

        for old_follower in (False, True):
            with self.subTest(old_follower=old_follower):
                class Trainer(HybridTrainer):
                    def _exchange(self, phase, make, combine):
                        if old_follower and phase == "init" and self.rank == 1:
                            def legacy_offer():
                                header, data = make()
                                header.pop(_cpu_cap_rate.CAPABILITY_V2, None)
                                return header, data
                            return super()._exchange(phase, legacy_offer, combine)
                        return super()._exchange(phase, make, combine)

                def worker(rank, store):
                    clock.seconds = 0.
                    model = torch.nn.Linear(1, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
                    trainer = Trainer(model, optimizer, store, rank=rank, world_size=3, device="cpu",
                                      prefix="cpu-cap-recovery", _cluster_nodes=(0, 1, 1))
                    rows, visits = [], []
                    try:
                        for phase, cost in enumerate((1., 2., .8, .8)):
                            visits.append([])

                            def compute(start, stop):
                                visits[-1].extend(range(start, stop))
                                clock.seconds += (stop - start) * (cost if rank == 2 else 1.)
                                return model.weight.mean()

                            rows.append(trainer.step(48, compute, microbatch_size=4 if rank == 2 and phase == 1 else 8,
                                                     sequence_length=8, next_sequence_length=8))
                        return rows, visits, model.weight.item()
                    finally:
                        trainer.close()

                with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
                    runs = self.run_group(3, worker)
                rows, _, weight = runs[0]
                self.assertTrue(all(replica == rows and final == weight for replica, _, final in runs))
                for phase in range(len(rows)):
                    self.assertEqual([sample for _, visits, _ in runs for sample in visits[phase]], list(range(48)))
                self.assertEqual(rows[1][_cpu_cap_rate.STATUS]["applied_ranks"], [2])
                self.assertEqual(rows[3]["allocations"], rows[2]["next_allocations"])
                status = rows[2][_cpu_cap_rate.STATUS]
                if old_follower:
                    self.assertEqual(status, {"applied_ranks": [], "lengths": [8, 8]})
                else:
                    self.assertEqual(status, {"applied_ranks": [2], "expanded_ranks": [2], "lengths": [8, 8]})

    def test_cluster_probe_retains_one_sample_until_the_slow_rank_is_rechecked(self):
        import threading
        clock = threading.local()

        for still_slow in (False, True):
            with self.subTest(still_slow=still_slow):
                def worker(rank, store):
                    clock.seconds = 0.
                    model = torch.nn.Linear(1, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
                    trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=3,
                                            device="cpu", prefix="slow-rank", _cluster_nodes=(0, 0, 1))
                    rows = []

                    def compute(start, stop):
                        slow = rank == 2 and (phase == 3 or phase == 4 and still_slow)
                        clock.seconds += (stop - start) * (16 if slow else 1)
                        return model.weight.square().mean()

                    try:
                        for phase in range(6):
                            rows.append(trainer.step(48, compute, microbatch_size=4 if phase < 5 else None))
                        rows.append(trainer.step(0, compute, microbatch_size=4))
                        return rows
                    finally:
                        trainer.close()

                with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
                    histories = self.run_group(3, worker)
                self.assertTrue(all(history == histories[0] for history in histories))
                trigger, probe, following, empty = histories[0][3:]
                self.assertEqual(trigger["slow_rank_probe"]["action"], "probe")
                self.assertEqual(trigger["slow_rank_probe"]["rank"], 2)
                self.assertGreater(trigger["slow_rank_probe"]["public_next"][2], 1)
                self.assertEqual(probe["allocations"], trigger["next_allocations"])
                self.assertEqual(probe["allocations"][2], 1)
                expected = "use_shock_observation" if still_slow else "restore_healthy"
                self.assertEqual(probe["slow_rank_probe"]["action"], expected)
                self.assertEqual(following["allocations"][2], 2 if still_slow else 16)
                self.assertEqual(following["slow_rank_probe"]["caps"], [None, None, None])
                self.assertEqual(empty["allocations"], [0, 0, 0])
                self.assertEqual(empty["slow_rank_probe"]["action"], "public")

    def test_cluster_confirms_recovery_with_the_next_ordinary_allocation(self):
        import threading
        clock = threading.local()

        def worker(rank, store):
            clock.seconds = 0.
            model = torch.nn.Linear(1, 1, bias=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=3,
                                    device="cpu", prefix="recovery", _cluster_nodes=(0, 0, 1))
            rows = []

            def compute(start, stop):
                factor = 16 if rank == 2 and 3 <= phase < 6 else 1
                clock.seconds += (stop - start) * factor
                return model.weight.square().mean()

            try:
                for phase in range(9):
                    rows.append(trainer.step(48, compute, microbatch_size=4))
                return rows
            finally:
                trainer.close()

        with patch("forest_p.hybrid.time", SimpleNamespace(perf_counter=lambda: clock.seconds)):
            histories = self.run_group(3, worker)
        self.assertTrue(all(history == histories[0] for history in histories))
        rows = histories[0]
        self.assertEqual(rows[3]["slow_rank_probe"]["action"], "probe")
        self.assertEqual(rows[4]["slow_rank_probe"]["action"], "use_shock_observation")
        short, confirmed, restored = rows[6:9]
        self.assertLess(short["allocations"][2], 4)
        self.assertEqual(short["slow_rank_probe"]["action"], "recovery_observed")
        self.assertEqual(short["next_allocations"], short["slow_rank_probe"]["public_next"])
        self.assertEqual(confirmed["allocations"], short["next_allocations"])
        self.assertGreaterEqual(confirmed["allocations"][2], 8)
        self.assertEqual(confirmed["slow_rank_probe"]["action"], "restore_recovered")
        self.assertEqual(confirmed["slow_rank_probe"]["rank"], 2)
        self.assertEqual(confirmed["next_allocations"], restored["allocations"])
        self.assertEqual(restored["allocations"], [16, 16, 16])

    def test_worker_failure_reaches_every_rank_before_optimizer_update(self):
        def worker(rank, store):
            model = torch.nn.Linear(1, 1)
            trainer = HybridTrainer(model, torch.optim.SGD(model.parameters(), lr=.1), store, rank=rank,
                                    world_size=2, device="cpu", prefix="error")
            old = model.weight.detach().clone()
            def compute(start, stop):
                if rank == 1:
                    raise ValueError("broken shard")
                return model(torch.ones(1, 1)).mean()
            with self.assertRaisesRegex(RuntimeError, "broken shard"):
                trainer.step(2, compute)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                trainer.step(2, compute)
            torch.testing.assert_close(old, model.weight)
        self.run_group(2, worker)

    def test_unindexed_cuda_uses_model_card_for_timing_and_weight_copies(self):
        # Keep the actual storage on CPU and exercise the public constructor with CUDA device metadata.
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        store = local_test_store()
        model_card = torch.device("cuda:1")
        other_card = torch.device("cuda:0")
        transfers = []

        def stage(tensor, device):
            transfers.append(device)
            return tensor

        def trainer(device):
            return HybridTrainer(model, optimizer, store, rank=0, world_size=1, device=device, prefix="device")

        with patch.object(torch.nn.Parameter, "device", model_card), patch.object(torch.cuda, "current_device", return_value=0):
            session = trainer("cuda")
            self.assertEqual(session.report()["devices"], ["cuda:1"])
            with patch.object(torch.cuda, "synchronize") as sync, patch.object(torch.Tensor, "to", stage):
                session._sync()
                session._load(session._weights())
            sync.assert_called_once_with(model_card)
            self.assertEqual(transfers, [model_card])
            with self.assertRaisesRegex(RuntimeError, "on the local device"):
                trainer(other_card)
            model.register_buffer("marker", torch.ones(1))
            with patch.object(torch.Tensor, "device", other_card), self.assertRaisesRegex(RuntimeError, "on the local device"):
                trainer("cuda")

    def test_unindexed_cuda_on_actual_noncurrent_card(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA devices")
        with torch.cuda.device(0):
            model = torch.nn.Linear(1, 1).to("cuda:1")
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            session = HybridTrainer(model, optimizer, local_test_store(), rank=0, world_size=1,
                                    device="cuda", prefix="other-gpu")
            self.assertEqual(session.device, torch.device("cuda:1"))
            snapshot = session._weights()
            with torch.no_grad():
                model.weight.fill_(2.)
            session._load(snapshot)
            session._sync()
            self.assertEqual(session._weights(), snapshot)
            self.assertEqual(torch.cuda.current_device(), 0)

    def test_unfreezing_a_complex_parameter_fails_before_fp32_reduction(self):
        def worker(rank, store):
            model = torch.nn.Linear(1, 1)
            model.register_parameter("phase", torch.nn.Parameter(torch.ones(1, dtype=torch.complex64),
                                                              requires_grad=False))
            optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, store, rank=rank, world_size=2, device="cpu", prefix="complex")
            before = model.phase.detach().clone()
            model.phase.requires_grad_()

            def compute(start, stop):
                return model(torch.ones(stop - start, 1)).mean() + model.phase.imag.sum()

            with self.assertRaisesRegex(RuntimeError, "real floating-point"):
                trainer.step(2, compute)
            self.assertTrue(trainer._failed)
            torch.testing.assert_close(model.phase, before)

        self.run_group(2, worker)

    def test_replica_apply_error_marks_all_four_lanes_terminal(self):
        def worker(rank, store):
            model = torch.nn.Linear(2, 1)
            trainer = HybridTrainer(model, torch.optim.SGD(model.parameters(), lr=.1), store, rank=rank,
                                    world_size=4, device="cpu", prefix="apply")
            if rank == 2:
                def fail(data):
                    raise RuntimeError("copy failed")
                trainer._load = fail
            with self.assertRaisesRegex(RuntimeError, "rank 2 could not apply weights: copy failed"):
                trainer.step(9, lambda a, b: model(torch.ones(b-a, 2)).mean())
            self.assertTrue(trainer._failed)
        self.run_group(4, worker)

    def test_flat_result_read_failure_is_acknowledged_by_all_ranks(self):
        for phase, diagnostic in (("init", "Invalid hybrid Store message"), ("0", "injected Store read failure")):
            with self.subTest(phase=phase), patch("forest_p.hybrid._CHUNK", 64):
                def worker(rank, store):
                    peer = Mock(wraps=store) if rank == 1 else store
                    if rank == 1:
                        def receive(key):
                            value = store.get(key)
                            if phase == "init" and key == "receive/init/result":
                                return b"invalid-result"
                            if phase == "0" and key == "receive/0/result/1":
                                raise OSError(diagnostic)
                            return value

                        peer.get.side_effect = receive
                    model = torch.nn.Linear(16, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
                    expected = f"rank 1 could not receive weights: {diagnostic}"

                    def initialize():
                        return HybridTrainer(model, optimizer, peer, rank=rank, world_size=3,
                                             device="cpu", prefix="receive", dynamic=False)

                    if phase == "init":
                        with self.assertRaisesRegex(RuntimeError, expected):
                            initialize()
                    else:
                        trainer = initialize()
                        try:
                            with self.assertRaisesRegex(RuntimeError, expected):
                                trainer.step(3, lambda start, stop: model.weight.sum())
                            self.assertTrue(trainer._failed)
                            self.assertEqual(trainer.report()["steps"], 0)
                        finally:
                            trainer.close()

                self.run_group(3, worker)

    def test_flat_input_read_failure_reaches_all_ranks_without_an_update(self):
        for phase, diagnostic in (("init", "Invalid hybrid Store message"), ("0", "injected gradient read failure")):
            with self.subTest(phase=phase), patch("forest_p.hybrid._CHUNK", 64):
                failure_published = Event()

                def worker(rank, store):
                    peer = Mock(wraps=store) if rank == 0 else store
                    if rank == 0:
                        def receive(key):
                            value = store.get(key)
                            if phase == "init" and key == "collect/init/rank1":
                                return b"invalid-input"
                            if phase == "0" and key == "collect/0/rank1/1":
                                raise OSError(diagnostic)
                            return value

                        peer.get.side_effect = receive

                        def publish(key, value):
                            store.set(key, value)
                            if key == "collect/0/result":
                                failure_published.set()

                        peer.set.side_effect = publish
                    model = torch.nn.Linear(32, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
                    expected = f"rank 0 could not collect input from rank 1: {diagnostic}"

                    def initialize():
                        return HybridTrainer(model, optimizer, peer, rank=rank, world_size=3,
                                             device="cpu", prefix="collect", dynamic=False)

                    if phase == "init":
                        with self.assertRaisesRegex(RuntimeError, expected):
                            initialize()
                    else:
                        trainer = initialize()
                        weight = model.weight.detach().clone()

                        def compute(start, stop):
                            if rank == 2:
                                self.assertTrue(failure_published.wait(3))
                            return model.weight.sum()

                        try:
                            with self.assertRaisesRegex(RuntimeError, expected):
                                trainer.step(3, compute)
                            self.assertTrue(trainer._failed)
                            self.assertEqual(trainer.report()["steps"], 0)
                            self.assertTrue(torch.equal(model.weight, weight))
                        finally:
                            trainer.close()

                self.run_group(3, worker)

    def test_flat_input_body_write_failure_is_reported_and_retired(self):
        from forest_p.hybrid import _put_coalesced

        for phase in ("init", "0"):
            with (self.subTest(phase=phase), patch("forest_p.hybrid._CHUNK", 64),
                  patch("forest_p.hybrid._MAX_INLINE_VALUE", 128)):
                failure_published = Event()
                late_peer_saw_abort = Event()
                base = f"failed-put/{phase}"
                expected = "rank 1 could not publish input: OSError: injected chunk write failure"

                def worker(rank, store):
                    peer = Mock(wraps=store)
                    injected = False

                    def publish(key, value):
                        nonlocal injected
                        if rank == 2 and key == f"{base}/rank2/0" and failure_published.wait(3):
                            late_peer_saw_abort.set()
                        store.set(key, value)
                        if rank == 1 and key == f"{base}/rank1/1" and not injected:
                            # Simulate a write that reached the Store but failed before the manifest.
                            injected = True
                            raise OSError("injected chunk write failure")
                        if rank == 0 and key == f"{base}/result":
                            failure_published.set()

                    peer.set.side_effect = publish
                    model = torch.nn.Linear(32, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None

                    def initialize():
                        return HybridTrainer(model, optimizer, peer, rank=rank, world_size=3,
                                             device="cpu", prefix="failed-put", dynamic=False)

                    if phase == "init":
                        with self.assertRaisesRegex(RuntimeError, expected):
                            initialize()
                    else:
                        trainer = initialize()
                        if rank == 1:
                            trainer._flat_put = _put_coalesced
                        weight = model.weight.detach().clone()
                        try:
                            with self.assertRaisesRegex(RuntimeError, expected):
                                trainer.step(3, lambda start, stop: model.weight.sum())
                            self.assertTrue(trainer._failed)
                            self.assertEqual(trainer.report()["steps"], 0)
                            self.assertTrue(torch.equal(model.weight, weight))
                        finally:
                            trainer.close()

                self.run_group(3, worker)
                self.assertTrue(late_peer_saw_abort.is_set(), "Root waited for a late peer before publishing its error")

    def test_success_ack_requires_every_rank_to_advertise_support(self):
        from forest_p.hybrid import _put

        def worker(rank, store):
            observed = Mock(wraps=store)
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
            trainer = HybridTrainer(model, optimizer, observed, rank=rank, world_size=2,
                                    device="cpu", prefix="ack", dynamic=False)
            trainer.step(2, lambda a, b: model.weight.sum())
            trainer.close()
            return [call.args for call in observed.set.call_args_list if call.args[0].endswith("/ack1")]

        for legacy_peer, success in ((False, b"\xff"), (True, b"")):
            def send(store, key, header, payload, **kwargs):
                if legacy_peer and key == "ack/init/rank1":
                    header = dict(header)
                    header.pop("ack_protocol", None)
                return _put(store, key, header, payload, **kwargs)

            with self.subTest(legacy_peer=legacy_peer), patch("forest_p.hybrid._put", send):
                self.assertEqual(self.run_group(2, worker), [
                    [], [("ack/init/ack1", b""), ("ack/0/ack1", success)]])

    def test_freeze_mask_and_rebound_buffers_are_refreshed_or_rejected_collectively(self):
        for mode in ("unfreeze", "inconsistent", "replace"):
            def worker(rank, store):
                model = torch.nn.Linear(1, 1, bias=True)
                model.weight.data.fill_(1.)
                model.bias.requires_grad_(False).fill_(0.)
                model.register_buffer("counter", torch.tensor(0))
                trainer = HybridTrainer(model, torch.optim.SGD(model.parameters(), lr=.2), store, rank=rank,
                                        world_size=2, device="cpu", prefix=mode)
                if mode == "replace":
                    model.weight = torch.nn.Parameter(model.weight.detach().clone())
                elif mode == "unfreeze" or rank == 0:
                    model.bias.requires_grad_()
                def compute(a, b):
                    model.counter = model.counter + rank + 1
                    return model(torch.arange(a+1., b+1.).view(-1, 1)).mean()
                if mode == "unfreeze":
                    trainer.step(2, compute)
                    self.assertAlmostEqual(model.bias.item(), -.2, places=6)
                    self.assertEqual(model.counter.item(), 1)
                else:
                    with self.assertRaisesRegex(RuntimeError, "rebound|require gradients"):
                        trainer.step(2, compute)
                    self.assertTrue(trainer._failed)
            with self.subTest(mode=mode):
                self.run_group(2, worker)
