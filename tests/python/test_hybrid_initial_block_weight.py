"""An acknowledged constructor becomes the exact first grouped block basis."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _block_weight, _block_weight_policy, _weight_link, hybrid


_SIZE = 32 * 1024
_BLOCK = _SIZE // 4
_RECORD = _BLOCK // 2
_INIT_RATE = 32_000
_GROUPS = [[0, 1], [2, 3]]


def xor(first, second):
    return bytes(a ^ b for a, b in zip(first, second, strict=True))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridInitialBlockWeightTests(unittest.TestCase):
    def collective(self, *, older_rank=None, failed_init_rank=None, shared_init=True):
        store = local_test_store(timeout=5)
        slots = {rank: SimpleNamespace(buf=bytearray(size), size=size)
                 for rank, size in enumerate((_SIZE, 4, _SIZE, 4))}
        lane, events = local(), []
        original_arm = _weight_link.WeightLink.arm_initial
        original_sample = hybrid.ConstructorSample.observed_download

        def encoder(before, target):
            events.append(("encode", lane.rank, sha256(before).hexdigest()))

            def block(offset):
                end = offset + _BLOCK
                delta = zlib.compress(xor(before[offset:end], target[offset:end]))
                self.assertLess(len(delta), _RECORD)
                return delta.ljust(_RECORD, b"\0")

            return SimpleNamespace(encode_block=block)

        def decoder(before, count, expected, *, owned):
            events.append(("decode", lane.rank, sha256(before).hexdigest()))
            received = bytearray()

            def finish():
                self.assertEqual(len(received), count)
                delta = b"".join(zlib.decompress(received[start:start + _RECORD])
                                 for start in range(0, count, _RECORD))
                restored = xor(before, delta)
                self.assertEqual(sha256(restored).hexdigest(), expected)
                return _block_weight._OwnedWeights(restored) if owned else restored

            return SimpleNamespace(feed=received.extend, finish=finish)

        codec = SimpleNamespace(encoder=encoder, decoder=decoder)

        def discover_slots(store, prefix, rank, world_size, weights, gradients, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((world_size, weights, gradients), (4, _SIZE, 4))
            bus = hybrid._HostMemory(rank, store)
            leader = rank - rank % 2
            bus.slots = {rank: slots[rank]}
            peer = rank ^ 1
            if rank == leader:
                bus.slots[peer] = slots[peer]
            else:
                bus.slots[peer] = SimpleNamespace(buf=memoryview(slots[peer].buf).toreadonly(), size=_SIZE)
            return _GROUPS, bus

        def observe(sample, count, elapsed, phase):
            return original_sample(sample, count, count / _INIT_RATE, phase)

        def arm(link, data, *, rate_Bps=None):
            self.assertTrue(data is lane.initial_buffer
                            or type(lane.initial_buffer) is memoryview and data is lane.initial_buffer.obj)
            events.append(("arm", lane.rank, sha256(data).hexdigest(), rate_Bps))
            return original_arm(link, data, rate_Bps=rate_Bps)

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                lane.phase = phase
                if phase == "init" and self.rank == older_rank:
                    def older_offer():
                        header, data = make()
                        header.pop(hybrid._HOST_INITIAL_BLOCK_WEIGHT, None)
                        return header, data

                    return super()._exchange(phase, older_offer, combine)
                return super()._exchange(phase, make, combine)

            def _weights(self):
                data = super()._weights()
                if lane.phase == "init" and self.rank == 0:
                    lane.initial_buffer = data
                return data

            def _load(self, data):
                if lane.phase == "init" and self.rank == failed_init_rank:
                    raise ValueError("injected initial weight application failure")
                if lane.phase == "init" and self.rank == 2:
                    lane.initial_buffer = data
                return super()._load(data)

            def _check_acks(self, statuses):
                super()._check_acks(statuses)
                events.append(("acked", self.rank, lane.phase))

        def worker(rank):
            lane.rank, lane.initial_buffer = rank, None
            model = torch.nn.Module()
            model.register_parameter("weight", torch.nn.Parameter(torch.tensor(.25 + rank)))
            model.register_buffer("state", torch.zeros((_SIZE - 4) // 4))
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None

            def initialize():
                return Trainer(model, optimizer, store, rank=rank, world_size=4, device="cpu", dynamic=False,
                               prefix="initial-block", _cluster_nodes=(0, 0, 1, 1), _native_libuv=True)

            if failed_init_rank is not None:
                with self.assertRaisesRegex(RuntimeError, "injected initial weight application failure"):
                    initialize()
                return None

            trainer = initialize()
            lane.initial_buffer = None
            try:
                initial = sha256(trainer._weights()).hexdigest()
                self.assertAlmostEqual(model.weight.item(), .25)
                if rank in (0, 2):
                    self.assertIsNotNone(trainer._weight_link._block)
                if rank == 0:
                    publish = trainer._group_weight_put

                    def witness(store, key, header, data, **kwargs):
                        events.append(("wire", key, dict(header["weight_frame"]), len(data)))
                        return publish(store, key, header, data, **kwargs)

                    trainer._group_weight_put = witness
                row = trainer.step(8, lambda start, stop: model.weight.square(), microbatch_size=2)
                updated = sha256(trainer._weights()).hexdigest()
                self.assertAlmostEqual(model.weight.item(), .245)
                self.assertNotEqual(initial, updated)
                return initial, updated, row["weight_wire"]["mode"]
            finally:
                trainer.close()

        with ExitStack() as scope:
            if not shared_init:
                scope.enter_context(patch.object(hybrid._host_initial_state, "offer", return_value=None))
            for module, name, value in (
                (hybrid, "_MIN_HOST_STATE_BYTES", _SIZE),
                (hybrid, "_MIN_WEIGHT_BYTES", _SIZE),
                (hybrid, "_CHUNK", 4096),
                (hybrid, "_native_tcp_connection", lambda *_: True),
                (hybrid, "_discover_host_memory", discover_slots),
                (hybrid.ConstructorSample, "observed_download", observe),
                (_block_weight, "BLOCK_BYTES", _BLOCK),
                (_block_weight, "discover", lambda: codec if lane.rank in (0, 2) else None),
                (_block_weight_policy, "supported_size", lambda size: size == _SIZE),
                (_weight_link, "_optional_numpy", lambda: None),
                (_weight_link.WeightLink, "arm_initial", arm),
            ):
                scope.enter_context(patch.object(module, name, value))
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(worker, range(4)))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(store.num_keys(), 0)
        return results[0], events

    def test_verified_pairs_use_the_acknowledged_constructor_for_phase_zero(self):
        (initial, updated, mode), events = self.collective()
        self.assertEqual(mode, _block_weight.MODE)
        arms = [event for event in events if event[0] == "arm"]
        self.assertEqual(sorted((rank, digest) for _, rank, digest, _ in arms), [(0, initial), (2, initial)])
        for arm in arms:
            self.assertLess(events.index(("acked", arm[1], "init")), events.index(arm))
        rates = {rank: rate for _, rank, _, rate in arms}
        self.assertIsNone(rates[0])
        self.assertAlmostEqual(rates[2], _INIT_RATE)
        wire = [event for event in events if event[0] == "wire"]
        self.assertEqual(len(wire), 1)
        _, key, frame, body_bytes = wire[0]
        self.assertEqual(key, "initial-block/0/result")
        self.assertEqual((frame["phase"], frame["base"], frame["sha256"]), ("0", initial, updated))
        self.assertEqual(frame["base_phase"], "-1")
        self.assertTrue(frame["keep"])
        self.assertEqual(frame["encoded_bytes"], body_bytes)
        self.assertLess(body_bytes, _SIZE)
        self.assertIn(("encode", 0, initial), events)
        self.assertIn(("decode", 2, initial), events)

    def test_flat_constructor_rate_accounts_for_two_remote_readers(self):
        (_, _, mode), events = self.collective(shared_init=False)
        self.assertEqual(mode, _block_weight.MODE)
        rate, = (row[3] for row in events if row[:2] == ("arm", 2))
        self.assertAlmostEqual(rate, 2 * _INIT_RATE)

    def test_one_older_follower_keeps_first_update_raw_and_exact(self):
        cold, _ = self.collective()
        ordinary, events = self.collective(older_rank=3)
        self.assertEqual(cold[:2], ordinary[:2])
        self.assertEqual(ordinary[2], "raw")
        self.assertFalse(any(row[0] in ("arm", "decode") for row in events))
        wire = [event for event in events if event[0] == "wire"]
        self.assertEqual([(row[2]["mode"], row[3]) for row in wire], [("raw", _SIZE)])

    def test_failed_initial_application_never_arms_the_constructor(self):
        _, events = self.collective(failed_init_rank=3)
        self.assertFalse(any(row[0] in ("arm", "decode", "wire") for row in events))
