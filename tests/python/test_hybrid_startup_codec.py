"""Real CPU collectives for first-update encoding from the acknowledged constructor."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid, _startup_link, _weight_link


_COLD = "cold-fixed-three-ulp-zrle-v1"
_GROUPS = [[0], [1, 2], [3]]
_NODES = (0, 1, 1, 2)
_SIZE = 4 * 1024 * 1024 + 4


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridStartupCodecTests(unittest.TestCase):
    def collective(self, *, old=None, multinode=True, ordinary_optimizer=False, fast=(), zero=False, fail=None):
        if _weight_link._optional_numpy() is None:
            self.skipTest("startup weight codec requires NumPy")
        shared = local_test_store(timeout=10)
        lane = local()
        slots = {i: SimpleNamespace(buf=bytearray(n), size=n) for i, n in ((1, _SIZE), (2, 4))}

        class Store:
            def __getattr__(self, name):
                return getattr(shared, name)

            def get(self, key):
                data = shared.get(key)
                # The real reader has already obtained the manifest before these chunk reads.
                initial_body = "/init/result/" in key or "/init/state/" in key
                if "/result/" in key or initial_body:
                    rate = 200_000_000 if lane.rank in fast else 1_000_000 + 200_000 * lane.rank
                    lane.seconds += len(data) / rate
                    if initial_body:
                        lane.init_bytes += len(data)
                return data

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                self.phase = phase
                if phase == "init" and self.rank == old:
                    def older_offer():
                        head, payload = make()
                        head.pop("cold_constructor_v1", None)
                        return head, payload
                    return super()._exchange(phase, older_offer, combine)
                return super()._exchange(phase, make, combine)

            def _load(self, data):
                if self.rank == 2 and fail == self.phase:
                    raise ValueError("injected application error")
                return super()._load(data)

            def _check_acks(self, statuses):
                super()._check_acks(statuses)
                lane.events.append(("ack", self.phase))

        def discover(store, prefix, rank, world_size, weights, gradients, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((weights, gradients), (_SIZE, 4))
            bus = hybrid._HostMemory(rank, store)
            if rank in (1, 2):
                bus.slots = slots.copy()
            return _GROUPS, bus

        real_arm = _startup_link.StartupWeightLink.arm
        real_commit = _weight_link.WeightLink.commit

        def arm(link, data, sample):
            real_arm(link, data, sample)
            lane.events.append(("arm", "init"))

        def commit(link, frame, data):
            # This records the actual native predecessor commit, including the startup subclass.
            lane.events.append(("commit", frame["phase"]))
            return real_commit(link, frame, data)

        def worker(rank):
            lane.rank, lane.seconds, lane.init_bytes, lane.events = rank, 0., 0, []
            model = torch.nn.Module()
            model.register_parameter("bias", torch.nn.Parameter(torch.tensor(.25 + rank)))
            model.register_buffer("padding", torch.frombuffer(bytearray(_SIZE - 4), dtype=torch.float32))
            optimizer = None
            if rank == 0:
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001 if ordinary_optimizer else .0003,
                                               weight_decay=.01, foreach=False)
            try:
                trainer = Trainer(model, optimizer, Store(), rank=rank, world_size=4, device="cpu",
                                  dynamic=False, prefix="startup", _cluster_nodes=_NODES if multinode else None)
            except RuntimeError as error:
                if fail != "init":
                    raise
                self.assertIn("injected application error", str(error))
                self.assertNotIn(("arm", "init"), lane.events)
                return str(error)
            try:
                self.assertEqual(model.bias.item(), .25)
                link = trainer._weight_link
                self.assertEqual(link is not None, rank != 2)
                initial = link.offer().get("cold_constructor") if link is not None else None
                eligible = old is None and multinode and not ordinary_optimizer
                expected_events = [("ack", "init")]
                if eligible and rank != 2:
                    expected_events.append(("arm", "init"))
                self.assertEqual(lane.events, expected_events)
                if eligible and rank != 2:
                    self.assertEqual(initial["base"], sha256(trainer._weights()).hexdigest())
                    self.assertEqual(initial["size"], _SIZE)
                    self.assertEqual(initial["bytes"], lane.init_bytes)
                    if rank:
                        self.assertGreaterEqual(initial["bytes"], _SIZE)
                        self.assertAlmostEqual(initial["bytes"]/initial["seconds"],
                                               200_000_000 if rank in fast else 1_000_000 + 200_000 * rank)
                    else:
                        self.assertEqual((initial["bytes"], initial["seconds"]), (0, 0))
                else:
                    self.assertIsNone(initial)

                def loss(start, stop):
                    target = torch.arange(start, stop, dtype=torch.float32).mean()
                    return (model.bias - target).square()

                if rank == 0 and fail == "0":
                    publish = trainer._group_weight_put

                    def check_failed_frame(store, key, header, data, **kwargs):
                        self.assertEqual(header["weight_frame"]["mode"], _COLD)
                        return publish(store, key, header, data, **kwargs)

                    trainer._group_weight_put = check_failed_frame

                if fail == "0":
                    with self.assertRaisesRegex(RuntimeError, "injected application error") as err:
                        trainer.step(8, loss, microbatch_size=2)
                    self.assertNotIn(("commit", "0"), lane.events)
                    self.assertEqual(trainer.report()["steps"], 0)
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        trainer.step(8, loss)
                    if rank == 0:
                        self.assertNotEqual(model.bias.item(), .25)  # AdamW already ran before remote installation.
                    if rank == 2:
                        self.assertEqual(model.bias.item(), .25)
                    return str(err.exception)

                if zero:
                    def empty_callback(*_):
                        self.fail("empty step invoked the callback")
                    first = trainer.step(0, empty_callback, microbatch_size=2)
                    self.assertEqual(model.bias.item(), .25)
                else:
                    first = trainer.step(8, loss, microbatch_size=2)
                    self.assertNotEqual(model.bias.item(), .25)
                if link is not None:
                    self.assertIsNone(link.offer().get("cold_constructor"))
                    self.assertLess(lane.events.index(("ack", "0")), lane.events.index(("commit", "0")))
                if rank in (1, 3):
                    raw_observation = link.offer()["sparse_weight"]["raw"]
                    self.assertEqual(raw_observation is None, first["weight_wire"]["mode"] == _COLD)
                state0 = model.bias.item()
                second = trainer.step(8, loss, microbatch_size=2)
                if first["weight_wire"]["mode"] == _COLD:
                    # Only this tiny correction fits inline. Its reads did not yield a body-rate sample.
                    self.assertEqual(second["weight_wire"]["reason"], "no_download_sample")
                    if link is not None:
                        self.assertIsNone(link._first_raw_deadline)
                    if rank in (1, 3):
                        actual = link.offer()["sparse_weight"]["raw"]
                        self.assertEqual(actual["sample_phase"], 1)
                        self.assertGreaterEqual(actual["sample_bytes"], _SIZE)
                        self.assertGreater(actual["sample_s"], 0)
                return (first["weight_wire"]["mode"], second["weight_wire"]["mode"],
                        state0, model.bias.item())
            finally:
                trainer.close()

        with (patch.object(hybrid, "_discover_host_memory", discover),
              patch.object(hybrid, "time", SimpleNamespace(perf_counter=lambda: lane.seconds)),
              patch.object(_startup_link.StartupWeightLink, "arm", arm),
              patch.object(_weight_link.WeightLink, "commit", commit),
              ThreadPoolExecutor(max_workers=4) as pool):
            rows = list(pool.map(worker, range(4)))
        self.assertEqual(len(set(rows)), 1)
        self.assertEqual(shared.num_keys(), 0)
        return rows[0]

    def test_both_constructor_receipts_enable_exact_first_update(self):
        first, second, before, after = self.collective()
        self.assertEqual((first, second), (_COLD, "raw"))
        self.assertNotEqual(before, after)

    def test_one_fast_receiver_or_legacy_member_uses_normal_frames(self):
        for case in ({"fast": (3,)}, {"old": 0}, {"old": 1}, {"old": 2},
                     {"multinode": False}, {"ordinary_optimizer": True}):
            with self.subTest(case=case):
                first, second, _, _ = self.collective(**case)
                self.assertEqual(first, "raw")
                self.assertEqual(second, "xor4-planes-zlib1-v1")

    def test_empty_first_step_consumes_constructor(self):
        first, second, original, updated = self.collective(zero=True)
        self.assertEqual((first, second), ("raw", "xor4-planes-zlib1-v1"))
        self.assertNotEqual(original, updated)

    def test_failed_init_or_first_application_is_collective_and_never_commits(self):
        for phase in ("init", "0"):
            with self.subTest(phase=phase):
                self.collective(fail=phase)


if __name__ == "__main__":
    unittest.main()
