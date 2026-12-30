"""Admission, byte accounting and collective rejection for immutable bases."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p.hybrid import HybridTrainer


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch Store")
class FrozenBaseTests(unittest.TestCase):
    def train(self, compact=True, error=None):
        store = local_test_store(timeout=10)

        def worker(rank):
            model = torch.nn.Module()
            model.base = torch.nn.Parameter(torch.arange(1024, dtype=torch.float32), requires_grad=False)
            model.tied = model.base
            model.adapter = torch.nn.Parameter(torch.tensor(float(rank)))
            model.register_buffer("count", torch.tensor(rank), persistent=False)
            if rank and error == "mismatch":
                model.base[33] = -1.
            if rank and error == "alias":
                model.register_buffer("view", model.base[:1])
            if rank and error == "ties":
                del model.tied
            opt = None if rank else torch.optim.SGD([model.adapter], lr=.125)
            trainer = HybridTrainer(model, opt, store, rank=rank, world_size=2, device="cpu",
                                    frozen_base=compact and not (rank and error == "mixed"),
                                    dynamic=False, prefix="immutable")
            try:
                self.assertEqual(model.adapter.item(), 0.)
                self.assertEqual(model.count.item(), 0)
                size = len(trainer._weights())
                def compute(start, stop):
                    if rank and error == "updated":
                        model.base.add_(1.)
                    if rank and error == "unfreeze":
                        model.base.requires_grad_(True)
                    if rank and error == "rebind":
                        del model.tied
                    model.count.add_(1 + rank)
                    targets = model.base[start:stop]
                    return (targets - model.adapter).square().sum(), len(targets)

                try:
                    for _ in range(3):
                        trainer.step(5, compute, normalization="tokens")
                except RuntimeError:
                    self.assertEqual(model.adapter.item(), 0.)
                    self.assertEqual(trainer.report()["steps"], 0)
                    raise
                self.assertEqual(model.count.item(), 3)
                self.assertTrue(torch.equal(model.base, torch.arange(1024, dtype=torch.float32)))
                return size, model.adapter.item(), trainer.report().get("frozen_base")
            finally:
                trainer.close()

        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(worker, rank) for rank in range(2)]
        if error:
            for job in jobs:
                with self.assertRaisesRegex(RuntimeError, "Frozen base"):
                    job.result()
            return
        first, second = (job.result() for job in jobs)
        self.assertEqual(first, second)
        return first

    def test_only_adapter_and_mutable_buffers_are_sent(self):
        normal, ref, info = self.train(False)
        compact, actual, report = self.train()
        self.assertIsNone(info)
        self.assertEqual((normal, compact), (4108, 12))
        self.assertEqual(report["omitted_bytes"], 4096)
        self.assertEqual(report["raw_state_bytes"], compact)
        self.assertEqual(actual, ref)

    def test_mismatch_and_mutation_rejected_collectively(self):
        for error in ("mismatch", "mixed", "ties", "alias", "updated", "unfreeze", "rebind"):
            with self.subTest(error=error):
                self.train(error=error)

    def test_base_cannot_be_in_optimizer(self):
        model = torch.nn.Linear(4, 2)
        model.weight.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaisesRegex(RuntimeError, "optimizer containing only trainable"):
            HybridTrainer(model, optimizer, None, rank=0, world_size=1, device="cpu",
                          prefix="invalid", frozen_base=True)

    def test_overlapping_distinct_storage_wrappers_are_not_safe(self):
        backing = bytearray(20)
        model = torch.nn.Module()
        base = torch.frombuffer(backing, dtype=torch.float32, count=4)
        writable = torch.frombuffer(backing, dtype=torch.float32, offset=12)
        model.base = torch.nn.Parameter(base, requires_grad=False)
        model.adapter = torch.nn.Parameter(writable)
        opt = torch.optim.SGD([model.adapter], lr=.1)
        with self.assertRaisesRegex(RuntimeError, "share storage"):
            HybridTrainer(model, opt, None, rank=0, world_size=1, device="cpu", prefix="overlap", frozen_base=True)
