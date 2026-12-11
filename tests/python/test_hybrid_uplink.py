"""Exercise the grouped uplink protocol using CPU tensors and a local Store."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import struct
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _gradient_uplink, _uplink_dispatch, hybrid


_GROUPS = [[0, 1], [2, 3]]
_NODES = (0, 0, 1, 1)
_SIZE = 1 << 20
_BASE = (9, 8, 14, 8)
_CAP = 8
_UPLOAD_S = .25


@unittest.skipUnless(_gradient_uplink.array_backend() is not None, "requires little-endian NumPy")
class GroupedBF16PacketTests(unittest.TestCase):
    def test_rounds_ties_and_keeps_finite_check(self):
        np = _gradient_uplink.array_backend()
        source = (0x00000000, 0x80000000, 0x3F807FFF, 0x3F808000, 0x3F808001,
                  0x3F818000, 0xBF818000, 0x7F7F7FFF, 0x00008001, 0x80008001)
        bf16 = (0x0000, 0x8000, 0x3F80, 0x3F80, 0x3F81, 0x3F82, 0xBF82, 0x7F7F, 0x0001, 0x8001)
        raw = struct.pack("<10I", *source).ljust(_SIZE, b"\0")
        body = struct.pack("<10H", *bf16).ljust(_SIZE // 2, b"\0")
        checksum = sha256(body)
        packet = struct.pack("<4sQII32s", b"FPG1", 3, 2, _SIZE // 4, checksum.digest()) + body
        self.assertEqual(_gradient_uplink.encode(np, 3, 2, raw), packet)
        decoded = struct.pack("<10I", *(word << 16 for word in bf16)).ljust(_SIZE, b"\0")
        self.assertEqual(_gradient_uplink.decode(np, 3, 2, _SIZE, packet), (decoded, checksum.hexdigest()))
        for word in (0x7F800001, 0xFFFFFFFF, 0x7F7F8000, 0xFF7F8000):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "finite BF16"):
                _gradient_uplink.encode(np, 3, 2, struct.pack("<I", word) + raw[4:])


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridUplinkTests(unittest.TestCase):
    def collective(self, *, provenance=True, native=True, legacy=None, legacy_cap=None,
                   failure=None, cap_change=False, next_cap=None):
        failed_write = failure == "publication"
        shared = local_test_store(timeout=2 if failed_write else 10)
        lane = local()
        slots = {rank: SimpleNamespace(buf=bytearray(_SIZE), size=_SIZE) for rank in range(4)}
        negotiated = provenance and native and legacy is None
        broken_key = "uplink/0/host2/1"
        failed_writes = []

        class Store:
            def __getattr__(self, name):
                return getattr(shared, name)

            def set(self, key, value):
                shared.set(key, value)
                if failed_write and key == broken_key:
                    failed_writes.append(key)
                    raise OSError("injected grouped gradient chunk write failure")

            def check(self, keys):
                key, = keys
                if key.endswith("/host2"):
                    lane.checks.append(int(key.split('/')[-2]))
                    lane.seconds += _UPLOAD_S
                    # The native ordered check can return false after the root retired its read.
                    return False
                raise AssertionError(f"Unexpected Store check: {key}")

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                self.phase = phase
                if phase == "init" and self.rank in (legacy, legacy_cap):
                    def describe_legacy():
                        header, body = make()
                        if self.rank == legacy:
                            header.pop(_uplink_dispatch.CAPABILITY, None)
                        if self.rank == legacy_cap:
                            header.pop(_uplink_dispatch.CAP_AGNOSTIC, None)
                        return header, body

                    return super()._exchange(phase, describe_legacy, combine)
                return super()._exchange(phase, make, combine)

            def _load(self, data):
                if failure == "application" and self.phase == "0" and self.rank == 3:
                    raise ValueError("injected application error")
                return super()._load(data)

        def discover(store, prefix, rank, world_size, weight_bytes, grad_bytes, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((world_size, weight_bytes, grad_bytes), (4, _SIZE, _SIZE))
            bus = hybrid._HostMemory(rank, store)
            bus.slots = {member: slots[member] for member in _GROUPS[rank // 2]}
            return _GROUPS, bus

        def worker(rank):
            lane.seconds, lane.checks = 1., []
            vector = torch.nn.Parameter(torch.full((_SIZE // 4,), .25 + rank, dtype=torch.float32))
            model = torch.nn.ParameterDict({"weight": vector})
            optimizer = torch.optim.SGD(model.parameters(), lr=.25, momentum=.5) if rank == 0 else None
            trainer = Trainer(model, optimizer, Store(), rank=rank, world_size=4, device="cpu",
                              prefix="uplink", dynamic=True, _cluster_nodes=_NODES, _native_libuv=provenance)
            try:
                self.assertEqual(trainer._groups, _GROUPS)
                self.assertEqual(trainer._uplink_bytes, _SIZE if negotiated else 0)
                sender, dispatcher = trainer._uplink_sender, trainer._uplink_dispatcher
                self.assertEqual(sender is not None, negotiated and rank == 2)
                self.assertEqual(dispatcher is not None, negotiated and rank == 0)
                self.assertEqual(vector[0].item(), .25)

                # Keep ordinary counts reproducible. Sample transport, the solver and ACKs stay real.
                trainer._plan = lambda total, phase: list(_BASE)
                ranges = []
                target_offset = 0.

                def loss(start, stop):
                    ranges.append((start, stop))
                    lane.seconds += (stop - start) / 512
                    target = (start + stop - 1) / (2 * sum(_BASE)) + target_offset
                    return (vector[0] - target).square()

                if failed_write:
                    with self.assertRaisesRegex(RuntimeError, "rank 2 could not publish gradients: OSError: "
                                                "injected grouped gradient chunk write failure") as caught:
                        trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                    self.assertTrue(trainer._failed)
                    self.assertEqual(lane.checks, [])
                    self.assertEqual(trainer.report()["steps"], 0)
                    torch.testing.assert_close(vector, torch.full_like(vector, .25), rtol=0., atol=0.)
                    if optimizer is not None:
                        self.assertFalse(optimizer.state)
                    return str(caught.exception)

                if failure == "application":
                    with self.assertRaisesRegex(RuntimeError, "injected application error") as caught:
                        trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                    self.assertEqual(lane.checks, [0] if rank == 2 else [])
                    if sender is not None:
                        self.assertIsNone(sender.offer(1))
                        self.assertTrue(sender.due(0))
                    if dispatcher is not None:
                        self.assertEqual(dispatcher._phase, -1)
                        self.assertIsNone(trainer._uplink_clock)
                    self.assertEqual(trainer.report()["steps"], 0)
                    return str(caught.exception)

                first = trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                self.assertNotIn("uplink_dispatch", first)
                self.assertEqual(lane.checks, [0] if sender is not None else [])
                if sender is not None:
                    self.assertEqual(sender.offer(1), [1, 0, _SIZE, _UPLOAD_S])
                if not cap_change:
                    return vector[0].item()

                second = trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                third = trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                self.assertNotIn("uplink_dispatch", second)
                self.assertTrue(third["uplink_dispatch"]["applied"])
                self.assertEqual(third["uplink_dispatch"]["delays_s"], [0., _UPLOAD_S])
                planned = third["next_allocations"]
                self.assertNotEqual(planned, list(_BASE))
                self.assertEqual(planned[3], _BASE[3])
                self.assertEqual(sum(planned[:3]), sum(_BASE[:3]))

                before = vector[0].item()
                momentum = optimizer.state[vector]["momentum_buffer"][0].item() if rank == 0 else None
                ranges.clear()
                cap = next_cap if rank == 3 else _CAP
                target_offset = .125
                if legacy_cap is None:
                    fourth = trainer.step(sum(_BASE), loss, microbatch_size=cap)
                    start = sum(planned[:rank])
                    stop = start + planned[rank]
                    width = cap if cap is not None else planned[rank]
                    self.assertEqual(ranges, [(i, min(i + width, stop)) for i in range(start, stop, width)])
                    self.assertEqual(fourth["allocations"], planned)
                    self.assertNotEqual(vector[0].item(), before)
                    if rank == 0:
                        mean_target = (sum(_BASE) - 1) / (2 * sum(_BASE)) + target_offset
                        expected = before - .25 * (.5 * momentum + 2 * (before - mean_target))
                        self.assertAlmostEqual(vector[0].item(), expected, places=6)
                    self.assertEqual(trainer.report()["steps"], 4)
                    return vector[0].item()

                with self.assertRaisesRegex(RuntimeError, "uplink sample plan") as caught:
                    trainer.step(sum(_BASE), loss, microbatch_size=cap)
                if rank == 3:
                    start = sum(_BASE[:3])
                    self.assertEqual(ranges, [(start, start + 4), (start + 4, start + 8)])
                self.assertEqual(vector[0].item(), before)
                if rank == 0:
                    self.assertEqual(optimizer.state[vector]["momentum_buffer"][0].item(), momentum)
                self.assertEqual(trainer.report()["steps"], 3)
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    trainer.step(sum(_BASE), loss, microbatch_size=_CAP)
                return str(caught.exception)
            finally:
                trainer.close()

        with (patch.object(hybrid, "_native_tcp_connection", return_value=native),
              patch.object(hybrid, "_discover_host_memory", discover),
              patch.object(hybrid, "time", SimpleNamespace(perf_counter=lambda: lane.seconds)),
              patch.object(hybrid, "_CHUNK", _SIZE // 4 if failed_write else hybrid._CHUNK),
              patch.object(hybrid, "_MAX_INLINE_VALUE", _SIZE // 2 if failed_write else hybrid._MAX_INLINE_VALUE),
              ThreadPoolExecutor(max_workers=4) as pool):
            result = list(pool.map(worker, range(4)))
        self.assertEqual(len(set(result)), 1)
        if failed_write:
            self.assertEqual(failed_writes, [broken_key])
        self.assertEqual(shared.num_keys(), 0)

    def test_negotiation_requires_native_provenance_and_every_rank(self):
        for options in ({}, {"provenance": False}, {"native": False}, {"legacy": 3}):
            with self.subTest(options=options):
                self.collective(**options)

    def test_unacknowledged_application_does_not_commit_a_sample(self):
        self.collective(failure="application")

    def test_grouped_gradient_body_failure_is_reported_before_optimizer_update(self):
        for provenance in (False, True):
            with self.subTest(provenance=provenance):
                self.collective(provenance=provenance, failure="publication")

    def test_current_cap_controls_subdivision_of_the_common_plan(self):
        for cap in (4, None):
            with self.subTest(cap=cap):
                self.collective(cap_change=True, next_cap=cap)

    def test_legacy_cap_disagreement_rejects_the_full_vector_before_the_optimizer(self):
        for rank in (0, 3):
            with self.subTest(legacy_cap=rank):
                self.collective(legacy_cap=rank, cap_change=True, next_cap=4)


if __name__ == "__main__":
    unittest.main()
