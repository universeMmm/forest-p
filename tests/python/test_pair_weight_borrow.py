"""A same-host pair can borrow each other's slots until publishing a response."""

from concurrent.futures import ThreadPoolExecutor
import mmap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class PairWeightBorrowTests(unittest.TestCase):
    def _run_pair(self, fail=None):
        store = local_test_store(timeout=5)
        views, released_at_ack = [], []
        gradient_views, released_at_result = [], []
        size = 256

        def discover(control, prefix, rank, world, weights, gradients, *, pair):
            self.assertTrue(pair)
            self.assertEqual((world, weights, gradients), (2, size, size))
            memory = hybrid._HostMemory(rank, control)
            memory.slots = {i: SimpleNamespace(buf=buf, size=size) for i, buf in enumerate(slots)}
            return [[0, 1]], memory

        def released(view):
            try:
                len(view)
            except ValueError:
                return True
            return False

        def publish(key, value):
            if views and key.endswith("/ack1"):
                released_at_ack.append(released(views[-1]))
            if gradient_views and key.endswith("/result"):
                released_at_result.append(released(gradient_views[-1]))
            store.set(key, value)

        def worker(rank):
            model = torch.nn.Linear(size // 4, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(.5 + rank)
            optimizer = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
            peer = Mock(wraps=store)
            peer.set.side_effect = publish
            trainer = hybrid.HybridTrainer(model, optimizer, peer, rank=rank, world_size=2, device="cpu",
                                           prefix="pair", dynamic=False)
            try:
                # Isolate the two synchronous host copies with real CPU tensors and mapped slots.
                self.assertFalse(trainer._local_cuda_pair)
                trainer._local_cuda_pair = True
                if rank:
                    load = trainer._load

                    def observe(data):
                        views.append(data)
                        self.assertIsInstance(data, memoryview)
                        self.assertIs(data.obj, slots[0])
                        load(data)
                        if fail == "weight":
                            raise OSError("injected weight failure")

                    trainer._load = observe
                else:
                    source = trainer._gradient_source

                    def observe_gradient(data, *, borrow_slot=False):
                        result = source(data, borrow_slot=borrow_slot)
                        if type(data) is memoryview:
                            gradient_views.append(data)
                            self.assertIs(data.obj, slots[1])
                            self.assertEqual(result.data_ptr(), torch.frombuffer(gradients, dtype=torch.float32).data_ptr())
                            if fail == "gradient":
                                raise OSError("injected gradient failure")
                        return result

                    trainer._gradient_source = observe_gradient

                def compute(begin, end):
                    return model.weight.sum()

                if fail:
                    with self.assertRaisesRegex(RuntimeError, f"injected {fail} failure"):
                        trainer.step(2, compute)
                    self.assertTrue(trainer._failed)
                    self.assertEqual(trainer.report()["steps"], 0)
                else:
                    for _ in range(2):
                        trainer.step(2, compute)
                return model.weight, model.weight.grad
            finally:
                trainer.close()

        probe = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        probe.torch = torch
        if not probe._plain_tensor_ops():
            self.skipTest("PyTorch lacks plain tensor dispatch checks")
        # Anonymous shared mappings detect leaked exports on close, even on the failure path.
        with (mmap.mmap(-1, size) as weights, mmap.mmap(-1, size) as gradients,
              patch.object(hybrid, "_CHUNK", size), patch.object(hybrid, "_discover_host_memory", discover),
              ThreadPoolExecutor(2) as pool):
            slots = weights, gradients
            replicas = list(pool.map(worker, (0, 1)))
            weights[:] = gradients[:] = bytes(size)
            for result, grad in replicas:
                expected = {None: .25, "weight": .375, "gradient": .5}[fail]
                torch.testing.assert_close(result, torch.full_like(result, expected), rtol=0., atol=0.)
                torch.testing.assert_close(grad, torch.ones_like(grad), rtol=0., atol=0.)
        self.assertEqual(released_at_ack, [True] * {None: 2, "weight": 1, "gradient": 0}[fail])
        self.assertEqual(released_at_result, [True] * (1 if fail else 2))
        self.assertEqual(store.num_keys(), 0)

    def test_pair_releases_weights_before_each_ack(self):
        self._run_pair()

    def test_failed_application_releases_weights_and_stops_both_ranks(self):
        self._run_pair("weight")

    def test_failed_reduction_releases_gradients_before_publishing_failure(self):
        self._run_pair("gradient")

    def test_private_payload_for_dispatch_overrides_accelerators_and_gradients(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class Dispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("cpu")
        weight = torch.nn.Parameter(torch.ones(4))
        trainer._state = [weight]
        trainer._trainable = [weight]
        slot = SimpleNamespace(buf=bytearray(range(16)), size=16)
        pair = SimpleNamespace(slots={0: slot, 1: slot})

        def receive():
            return hybrid._pair_payload(pair, {hybrid._PAIR_BYTES: 16}, b"", 0,
                                        can_borrow=trainer._can_apply_weight_buffer)

        with patch.object(hybrid, "_CHUNK", 16):
            with Dispatch():
                dispatched = receive()
            with patch.object(weight, "copy_", wraps=weight.copy_):
                overridden = receive()
            for cls in (torch.nn.Parameter, torch.Tensor):
                with patch.object(cls, "copy_", wraps=cls.copy_):
                    self.assertIs(type(receive()), bytes)
            with patch.object(torch.Tensor, "add_", wraps=torch.Tensor.add_):
                self.assertFalse(trainer._can_reduce_gradient_buffer())
            trainer.device = torch.device("cuda:0")
            accelerator = receive()
            gradient = hybrid._pair_payload(pair, {hybrid._PAIR_BYTES: 16}, b"", 1)
        slot.buf[:] = bytes(16)
        for value in (dispatched, overridden, accelerator, gradient):
            self.assertIs(type(value), bytes)
            self.assertEqual(value, bytes(range(16)))

    def test_only_valid_slot_frames_can_borrow(self):
        slot = SimpleNamespace(buf=bytes(range(16)), size=16)
        pair = SimpleNamespace(slots={0: slot})
        check = Mock(return_value=True)
        with patch.object(hybrid, "_CHUNK", 8):
            self.assertEqual(hybrid._pair_payload(pair, {}, b"inline", 0, can_borrow=check), b"inline")
            for size, data in ((7, b""), (17, b""), (8., b""), (8, b"extra")):
                with self.assertRaisesRegex(ValueError, "Invalid local pair payload length"):
                    hybrid._pair_payload(pair, {hybrid._PAIR_BYTES: size}, data, 0, can_borrow=check)
            check.assert_not_called()
            with hybrid._pair_payload(pair, {hybrid._PAIR_BYTES: 8}, b"", 0, can_borrow=check) as view:
                self.assertTrue(view.readonly)
                self.assertEqual(bytes(view), bytes(range(8)))
