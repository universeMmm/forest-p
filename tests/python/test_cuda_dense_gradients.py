"""Check CUDA gradient installation separately from the optional forest-p CUDA wheel."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid


def runtime(split, *, cuda="12.8", available=True):
    gate = Mock(return_value=available)
    return SimpleNamespace(version=SimpleNamespace(cuda=cuda), split_with_sizes_copy=split,
                           _C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=gate))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class CUDADenseGradientTests(unittest.TestCase):
    def test_requires_native_cuda_out_dispatch(self):
        missing = runtime(Mock(), available=False)
        self.assertIsNone(hybrid._cuda_split_copy(missing))
        probe = missing._C._dispatch_has_kernel_for_dispatch_key
        probe.assert_called_once_with("aten::split_with_sizes_copy.out", "CUDA")
        probe.side_effect = RuntimeError("operator missing")
        self.assertIsNone(hybrid._cuda_split_copy(missing))
        for backend in (runtime(None), runtime(Mock(), cuda=None)):
            self.assertIsNone(hybrid._cuda_split_copy(backend))
            backend._C._dispatch_has_kernel_for_dispatch_key.assert_not_called()

    def trainer(self, device="cpu", **kwargs):
        model = torch.nn.ParameterList(torch.nn.Parameter(torch.ones(shape, device=device))
                                       for shape in ((256, 1024), (256,)))
        optimizer = (torch.optim.AdamW(model.parameters(), foreach=False, fused=False)
                     if not kwargs.get("rank", 0) else None)
        return hybrid.HybridTrainer(model, optimizer, device=device, prefix="split", dynamic=False, **kwargs)

    def cpu_trainer(self):
        trainer = self.trainer(store=local_test_store(), rank=0, world_size=1, cuda_bulk_gradients=True)
        self.addCleanup(trainer.close)
        self.assertIsNone(trainer._split_copy)
        self.assertEqual(trainer.report()["cuda_bulk_gradient_steps"], 0)
        return trainer

    def test_cpu_out_copy_matches_individual_adamw_updates(self):
        # Simulate only the dispatch claim. Reduction, out buffers and AdamW are real CPU operations.
        if not callable(getattr(torch, "split_with_sizes_copy", None)):
            self.skipTest("requires split_with_sizes_copy")
        baseline, candidate = self.cpu_trainer(), self.cpu_trainer()
        split = Mock(wraps=torch.split_with_sizes_copy)
        candidate._split_copy = hybrid._cuda_split_copy(runtime(split))
        rng = torch.Generator().manual_seed(444)
        elements = sum(p.numel() for p in baseline.model)
        retained = None
        for counts in ((32, 32), (410, 102), (1, 18)):
            messages = [({"mask": [True, True]}, hybrid._tensor_bytes(torch.randn(elements, generator=rng)))
                        for _ in counts]
            baseline._install_individual_gradients(messages, counts, sum(counts))
            self.assertTrue(candidate._install_dense_gradients(messages, counts, sum(counts)))
            grads = [p.grad for p in candidate.model]
            self.assertEqual([g.data_ptr() for g in grads], [p.data_ptr() for p in split.call_args.kwargs["out"]])
            self.assertTrue(all(g._base is None for g in grads))
            self.assertNotEqual(grads[0].untyped_storage().data_ptr(), grads[1].untyped_storage().data_ptr())
            if retained is not None:
                self.assertTrue(torch.equal(retained, previous))
            retained, previous = grads[0], grads[0].clone()
            baseline.optimizer.step()
            candidate.optimizer.step()
            for a, b in zip(baseline.model, candidate.model, strict=True):
                self.assertTrue(torch.equal(a.grad, b.grad))
                self.assertTrue(torch.equal(a, b))
                for name, value in baseline.optimizer.state[a].items():
                    self.assertTrue(torch.equal(value, candidate.optimizer.state[b][name]))

    def test_failed_and_ineligible_splits_leave_gradients_intact(self):
        trainer = self.cpu_trainer()
        payload = bytes(sum(p.numel() * 4 for p in trainer.model))
        messages = [({"mask": [True, True]}, payload) for _ in range(2)]
        trainer._install_individual_gradients(messages, (1, 1), 2)
        retained = [p.grad for p in trainer.model]
        for failure in (MemoryError(), torch.OutOfMemoryError(), NotImplementedError()):
            trainer._split_copy = Mock(side_effect=failure)
            self.assertFalse(trainer._install_dense_gradients(messages, (1, 1), 2))
            trainer._split_copy.assert_called_once()
            for p, grad in zip(trainer.model, retained, strict=True):
                self.assertIs(p.grad, grad)
        trainer._split_copy = Mock(side_effect=RuntimeError("unrelated failure"))
        with self.assertRaisesRegex(RuntimeError, "unrelated failure"):
            trainer._install_dense_gradients(messages, (1, 1), 2)
        trainer._split_copy.reset_mock()
        self.assertFalse(trainer._install_dense_gradients(messages, (2, 0), 2))
        messages[1][0]["mask"][0] = False
        self.assertFalse(trainer._install_dense_gradients(messages, (1, 1), 2))
        trainer._split_copy.assert_not_called()

    def test_cuda_root_pair_on_nondefault_stream(self):
        if not torch.cuda.is_available() or torch.version.cuda is None:
            self.skipTest("requires NVIDIA CUDA")
        dispatch = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
        if (not callable(getattr(torch, "split_with_sizes_copy", None)) or dispatch is None
                or not dispatch("aten::split_with_sizes_copy.out", "CUDA")):
            self.skipTest("requires CUDA split_with_sizes_copy.out")
        stream = torch.cuda.Stream()

        def worker(rank, options):
            trainer = self.trainer("cpu" if rank else stream.device, store=store, rank=rank, world_size=2, **options)
            try:
                if trainer._pair is None:
                    self.skipTest("requires shared memory between local workers")
                original = trainer._split_copy
                if rank or not options:
                    self.assertIsNone(original)
                else:
                    self.assertIsNotNone(original)

                    def split(flat, sizes):
                        self.assertEqual(flat.device, stream.device)
                        self.assertEqual(torch.cuda.current_stream(flat.device), stream)
                        if trainer._split_copy.call_count == 2:
                            raise RuntimeError("CUDA out of memory. Simulated allocation failure")
                        return original(flat, sizes)

                    trainer._split_copy = Mock(side_effect=split)
                a, b = trainer.model
                for step in range(2):
                    trainer.step(2, lambda start, stop: (a.sum() + 3 * b.sum()) * (start + step + 1))
                if not rank and options:
                    self.assertEqual(trainer._split_copy.call_count, 2)
                    self.assertEqual(trainer.report()["cuda_bulk_gradient_steps"], 1)
                else:
                    self.assertNotIn("cuda_bulk_gradient_steps", trainer.report())
                return trainer._weights()
            finally:
                trainer.close()

        results = []
        for options in ({}, {"cuda_bulk_gradients": True}):
            store = local_test_store()
            with ThreadPoolExecutor(max_workers=1) as pool, torch.cuda.stream(stream):
                follower = pool.submit(worker, 1, options)
                weights = worker(0, options)
                self.assertEqual(weights, follower.result(timeout=25))
            self.assertEqual(store.num_keys(), 0)
            results.append(weights)
        self.assertEqual(results[0], results[1])
