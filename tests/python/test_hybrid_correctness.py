"""Collective optimizer invariants on one rank, flat peers, and grouped hosts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid
from forest_p._training_safety import check_finite_gradients


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridCorrectnessTests(unittest.TestCase):
    def run_ranks(self, size, work, *, dtype=None, shape=(), root="cpu"):
        store = local_test_store(timeout=5 if root == "cpu" else 30)
        groups = [[0, 1], [2, 3]]
        slots = [SimpleNamespace(buf=bytearray(512), size=512) for _ in range(size)]

        def discover(store, prefix, rank, world_size, weights, gradients, **kwargs):
            bus = hybrid._HostMemory(rank, store)
            bus.slots = {i: slots[i] for i in groups[rank // 2]}
            return groups, bus

        def worker(rank):
            device = "cpu" if rank else root
            model = torch.nn.Module()
            model.p = torch.nn.Parameter(torch.zeros(shape, dtype=dtype or torch.float32, device=device))
            optimizer = torch.optim.SGD(model.parameters(), lr=1., momentum=.5) if rank == 0 else None
            trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=size,
                                           device=device, prefix="checks")
            try:
                self.assertEqual(trainer._groups, groups if size == 4 else None)
                return work(trainer, model.p, optimizer)
            finally:
                trainer.close()

        with ExitStack() as stack:
            if size == 4:
                stack.enter_context(patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0))
                stack.enter_context(patch.object(hybrid, "_discover_host_memory", discover))
            with ThreadPoolExecutor(size) as pool:
                results = list(pool.map(worker, range(size)))
        self.assertEqual(store.num_keys(), 0)
        return results

    def test_guard_accepts_finite_extremes_rejects_nan_inf_and_sparse_overflow(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            p = torch.nn.Parameter(torch.zeros(2, dtype=dtype))
            p.grad = torch.tensor([torch.finfo(dtype).min, torch.finfo(dtype).max], dtype=dtype)
            check_finite_gradients(torch, [p])
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(dtype=dtype, value=value):
                    p.grad[0] = value
                    with self.assertRaisesRegex(ValueError, "Non-finite training gradient"):
                        check_finite_gradients(torch, [p])
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.sparse_coo_tensor([[1, 1]], [2.e38, 2.e38], (2,), check_invariants=True)
        with self.assertRaisesRegex(ValueError, "Non-finite training gradient"):
            check_finite_gradients(torch, [p])

    def test_finite_fp32_sum_overflowing_final_fp16_cast_aborts(self):
        def worker(trainer, p, optimizer):
            # Inject a finite wire value. Exercise the real reduction and final cast.
            with patch.object(trainer, "_gradient_source", return_value=torch.tensor([1.e6])):
                with self.assertRaisesRegex(RuntimeError, "Non-finite training gradient"):
                    trainer.step(2, lambda a, b: (p, 1), normalization="tokens")
            self.assertEqual(p.item(), 0.)
            if optimizer:
                self.assertFalse(optimizer.state)
        self.run_ranks(2, worker, dtype=torch.float16)

    def test_nonfinite_gradient_aborts_before_optimizer_or_history_commit(self):
        def worker(trainer, p, optimizer):
            trainer.step(size, lambda a, b: p.square())
            previous = deepcopy(optimizer.state_dict()) if optimizer else None
            with self.assertRaisesRegex(RuntimeError, "Non-finite training gradient") as error:
                trainer.step(size, lambda a, b: p.sqrt() if a == size - 1 else p)
            self.assertEqual(p.item(), 0.)
            if optimizer:
                self.assertEqual(optimizer.state_dict(), previous)
            self.assertEqual(trainer.report()["steps"], 1)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                trainer.step(size, lambda a, b: p)
            return str(error.exception)

        for size in (1, 2, 4):
            with self.subTest(size=size):
                self.assertEqual(len(set(self.run_ranks(size, worker))), 1)

    def test_freezing_after_a_microbatch_cannot_hide_a_pending_gradient(self):
        def worker(trainer, p, optimizer):
            def objective(first, last):
                # Freezing p does not clear the gradient from the first backward.
                if p.grad is not None:
                    p.requires_grad_(False)
                    return p.detach(), 1
                return p.sqrt(), 1

            with self.assertRaisesRegex(RuntimeError, "frozen parameter"):
                trainer.step(2 * size, objective, microbatch_size=1, normalization="tokens")
            self.assertEqual(trainer.report()["steps"], 0)
            self.assertEqual(p.item(), 0.)
            if optimizer:
                self.assertFalse(optimizer.state)

        for size in (1, 2, 4):
            with self.subTest(size=size):
                self.run_ranks(size, worker)

    def test_token_sums_match_global_reference_across_uneven_partitions(self):
        lengths = (1, 9, 0, 0, 0, 2, 4, 0, 3, 5, 7)
        targets = torch.tensor([float(i + 1) for i, n in enumerate(lengths) for _ in range(n)])
        initial = torch.zeros((), requires_grad=True)
        reference = (initial - targets).square().mean()
        reference.backward()

        def worker(trainer, p, optimizer):
            def compute(start, stop):
                window = targets[sum(lengths[:start]):sum(lengths[:stop])]
                n = window.numel()
                return (p - window).square().sum(), torch.tensor(n) if start % 2 else n

            record = trainer.step(len(lengths), compute, normalization="tokens",
                                  microbatch_size=1 + trainer.rank % 3)
            self.assertEqual(record["valid_tokens"], len(targets))
            self.assertAlmostEqual(record["loss"], reference.item(), places=5)
            torch.testing.assert_close(p, -initial.grad)
            self.assertEqual(sum(record["allocations"]), len(lengths))
            previous = p.item()
            state = deepcopy(optimizer.state_dict()) if optimizer else None
            for n in (0, 1, 8):
                empty = trainer.step(n, lambda a, b: (p * 0., 0), normalization="tokens", microbatch_size=1)
                self.assertIsNone(empty["loss"])
                self.assertEqual(empty["valid_tokens"], 0)
                self.assertEqual(p.item(), previous)
                if optimizer:
                    self.assertEqual(state, optimizer.state_dict())
            # A rank may have no assigned rows. The next nonempty step must still update once.
            result = trainer.step(1, lambda a, b: (p * 3., 3), normalization="tokens")
            self.assertEqual(result["valid_tokens"], 3)
            self.assertAlmostEqual(p.item(), previous * 1.5 - 1., places=5)
            default = trainer.step(1, lambda a, b: p)
            self.assertNotIn("valid_tokens", default)
            return p.item()

        for size in (1, 2, 4):
            with self.subTest(size=size):
                self.assertEqual(len(set(self.run_ranks(size, worker))), 1)

    def test_accelerator_with_cpu_uses_valid_tokens_and_aborts_together(self):
        roots = []
        if torch.backends.mps.is_available():
            roots.append("mps")
        if torch.cuda.is_available():
            roots.append("cuda:0")
        if not roots:
            self.skipTest("requires MPS or CUDA")

        def worker(trainer, p, optimizer):
            def compute(start, stop):
                # Per-row means 1 and 4, with one and nine valid tokens.
                self.assertEqual(stop - start, 1)
                y = torch.full((1 if start == 0 else 9,), float(start + 1), device=p.device)
                return (p - y).square().sum(), y.numel()

            record = trainer.step(2, compute, normalization="tokens", microbatch_size=1)
            self.assertEqual(record["valid_tokens"], 10)
            self.assertAlmostEqual(record["loss"], 3.7, places=5)
            self.assertAlmostEqual(p.item(), 3.8, places=5)
            before = p.detach().clone()
            momentum = optimizer.state[p]["momentum_buffer"].clone() if optimizer else None
            trainer.step(2, lambda a, b: (p * 0, 0), normalization="tokens")
            with self.assertRaisesRegex(RuntimeError, "Non-finite training gradient"):
                trainer.step(2, lambda a, b: (p - before).sqrt() if not trainer.rank else p)
            self.assertTrue(torch.equal(p, before))
            if optimizer:
                self.assertTrue(torch.equal(optimizer.state[p]["momentum_buffer"], momentum))

        for root in roots:
            with self.subTest(root=root):
                self.run_ranks(2, worker, root=root)

    def test_invalid_tokens_and_modes_fail_collectively(self):
        def worker(trainer, p, optimizer):
            last = trainer.rank == size - 1
            mode = normalization if last else "tokens"
            with self.assertRaisesRegex(RuntimeError, pattern) as error:
                trainer.step(size, lambda a, b: invalid(p) if last else (p, 1), normalization=mode)
            self.assertEqual(p.item(), 0.)
            self.assertEqual(trainer.report()["steps"], 0)
            if optimizer:
                self.assertFalse(optimizer.state)
            return str(error.exception)

        for size in (2, 4):
            for normalization, invalid, pattern in (
                ("tokens", lambda p: p, "loss_sum"),
                ("tokens", lambda p: (p, -1), "valid_count"),
                ("tokens", lambda p: (p, True), "valid_count"),
                ("tokens", lambda p: (p, torch.tensor(2.)), "valid_count"),
                ("tokens", lambda p: (p + 1, 0), "valid_count"),
                ("invalid", lambda p: p, "normalization"),
                ("samples", lambda p: p, "normalization"),
            ):
                with self.subTest(size=size, mode=normalization, error=pattern):
                    self.assertEqual(len(set(self.run_ranks(size, worker))), 1)

    def test_missing_peer_capability_preserves_sample_mode_only(self):
        class LegacyPeer(hybrid.HybridTrainer):
            def _exchange(self, phase, local, combine):
                def without_tokens():
                    head, body = local()
                    head.pop(hybrid._TOKEN_SUMS, None)
                    return head, body
                legacy = phase == "init" and self.rank == 1
                return super()._exchange(phase, without_tokens if legacy else local, combine)

        def worker(trainer, p, optimizer):
            trainer.step(2, lambda a, b: p)
            self.assertEqual(p.item(), -1.)
            with self.assertRaisesRegex(RuntimeError, "support from all workers"):
                trainer.step(2, lambda a, b: (p, 1), normalization="tokens")
            self.assertEqual(p.item(), -1.)

        with patch.object(hybrid, "HybridTrainer", LegacyPeer):
            self.run_ranks(2, worker)

    def test_token_mode_declines_sample_only_first_batch_pilot_collectively(self):
        def worker(trainer, p, optimizer):
            # Simulate a successfully negotiated pilot on a CPU-only test host.
            caps = hybrid._first_batch_pilot.CAPS
            trainer._first_batch_calibration_session = "1" * 32
            trainer._first_batch_calibration_caps = caps
            result = trainer.step(8192, lambda a, b: (p * (b - a), b - a),
                                  microbatch_size=caps[trainer.rank], sequence_length=8,
                                  normalization="tokens")
            self.assertEqual(result["first_batch_calibration"]["mode"], "ordinary_preflight")
            self.assertEqual(result["valid_tokens"], 8192)
            self.assertEqual(p.item(), -1.)
        self.run_ranks(4, worker)

    def test_masked_cross_entropy_matches_full_batch_across_updates(self):
        rng = torch.Generator().manual_seed(321)
        x = torch.randn(11, 9, 4, generator=rng)
        target = torch.randint(0, 5, (11, 9), generator=rng)
        lengths = torch.tensor([1, 9, 3, 0, 0, 0, 2, 6, 7, 2, 1])
        target[torch.arange(9)[None, :] >= lengths[:, None]] = -100
        valid = int(lengths.sum())
        reference = torch.nn.Parameter(torch.zeros(4, 5))
        opt = torch.optim.SGD([reference], lr=1., momentum=.5)
        expected = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            objective = torch.nn.functional.cross_entropy((x @ reference).flatten(0, 1), target.flatten())
            objective.backward()
            opt.step()
            expected.append((objective.item(), reference.detach().clone()))

        def worker(trainer, p, optimizer):
            def loss_sum(a, b):
                y = target[a:b].flatten()
                scores = (x[a:b] @ p).flatten(0, 1)
                return torch.nn.functional.cross_entropy(scores, y, reduction="sum"), (y != -100).sum()

            for expected_loss, expected_p in expected:
                record = trainer.step(len(x), loss_sum, normalization="tokens", microbatch_size=trainer.rank + 1)
                self.assertEqual(record["valid_tokens"], valid)
                self.assertAlmostEqual(record["loss"], expected_loss, places=5)
                torch.testing.assert_close(p, expected_p, atol=1.e-6, rtol=1.e-6)
        for size in (1, 2, 4):
            with self.subTest(size=size):
                self.run_ranks(size, worker, shape=(4, 5))
