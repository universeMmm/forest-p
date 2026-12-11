"""Actual FileStore constructor collectives with two simulated host memory domains."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _block_weight, _block_weight_policy, _host_initial_state, _weight_link, hybrid


_PREFIX = "host-initial-state"
_SIZE = 32 * 1024
_CHUNK = 4096


class StoreWitness:
    """Retain only keys and byte lengths after the real FileStore operations."""

    def __init__(self, store, rank, events, failed_key=None):
        self.store, self.rank, self.events = store, rank, events
        self.failed_key = failed_key

    def __getattr__(self, name):
        return getattr(self.store, name)

    def set(self, key, data):
        self.events.append(("set", self.rank, key, len(data)))
        return self.store.set(key, data)

    def get(self, key):
        self._check_read(key)
        result = self.store.get(key)
        self.events.append(("get", self.rank, key, len(result)))
        return result

    def multi_get(self, keys):
        for key in keys:
            self._check_read(key)
        items = self.store.multi_get(keys)
        self.events.extend(("get", self.rank, key, len(item)) for key, item in zip(keys, items, strict=True))
        return items

    def _check_read(self, key):
        if key == self.failed_key:
            self.events.append(("read-error", self.rank, key))
            raise RuntimeError("injected init Store body error")


class SlotArena:
    """Model only which host can map which slot. Run the release and collective code normally."""

    def __init__(self, lane, fail_mapping):
        self.lane = lane
        self.fail_mapping = fail_mapping
        self.failed = False
        self.slots = {}
        self.views = set()
        self.names = count()

    def offer(self, resources, size):
        name, rank = str(next(self.names)), self.lane.rank
        data = bytearray(max(size, 32))
        slot = SimpleNamespace(buf=data, size=size, close=lambda: None)
        self.slots[name] = (rank, slot)
        resources.callback(self.slots.pop, name)
        return slot, [name, sha256(data[:32]).hexdigest()]

    def attach(self, descriptor):
        if descriptor is None:
            return None
        owner, slot = self.slots[descriptor[0]]
        rank = self.lane.rank
        if rank // 2 != owner // 2:
            return None
        if self.fail_mapping and not self.failed and (rank, owner) == (3, 2) and slot.size >= _SIZE:
            self.failed = True
            return None
        name = next(self.names)
        alias = memoryview(slot.buf).toreadonly()
        self.views.add(name)

        def close():
            alias.release()
            self.views.remove(name)

        return SimpleNamespace(buf=alias, size=slot.size, close=close)


def make_model(rank):
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.tensor(.375 + rank)))
    model.register_buffer("padding", torch.arange((_SIZE - 4) // 4, dtype=torch.float32).add_(3 * rank))
    return model


def model_digest(model):
    state = [*model.parameters(), *model.buffers()]
    return sha256(hybrid._tensor_bytes(torch.cat([tensor.detach().reshape(-1).view(torch.uint8)
                                                  for tensor in state]))).hexdigest()


@unittest.skipUnless(torch is not None and torch.distributed.is_available()
                     and hasattr(torch.distributed, "FileStore"), "requires torch.distributed FileStore")
class HostInitialStateTests(unittest.TestCase):
    def collective(self, *, world_size=4, older_rank=None, fail_mapping=False, fail_apply=None, fail_body=False):
        lane, events = local(), []
        arena = SlotArena(lane, fail_mapping)
        expected = model_digest(make_model(0))
        nodes = tuple(rank // 2 for rank in range(world_size))

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                lane.phase = phase
                if phase == "init" and self.rank == older_rank:
                    def older_offer():
                        header, payload = make()
                        header.pop(_host_initial_state.CAPABILITY, None)
                        return header, payload

                    return super()._exchange(phase, older_offer, combine)
                return super()._exchange(phase, make, combine)

            def _load(self, data):
                if lane.phase == "init" and self.rank == fail_apply:
                    raise ValueError("injected init application error")
                result = super()._load(data)
                if lane.phase == "init":
                    events.append(("apply", self.rank, sha256(data).hexdigest(), len(data)))
                    if type(data) is memoryview:
                        events.append(("borrow", self.rank, data.readonly))
                return result

            def _check_acks(self, statuses):
                super()._check_acks(statuses)
                if lane.phase == "init":
                    events.append(("acked", self.rank))

        def worker(rank):
            lane.rank = rank
            model = make_model(rank)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None

            def initialize():
                return Trainer(model, optimizer, stores[rank], rank=rank, world_size=world_size,
                               device="cpu", dynamic=False, prefix=_PREFIX, _cluster_nodes=nodes, _native_libuv=True)

            if fail_apply is not None or fail_body:
                detail = "application error" if fail_apply is not None else "Store body error"
                with self.assertRaisesRegex(RuntimeError, f"injected init {detail}"):
                    initialize()
                return None
            trainer = initialize()
            try:
                return model_digest(model)
            finally:
                trainer.close()

        with TemporaryDirectory() as scratch, ExitStack() as scope:
            path = str(Path(scratch) / "collective-store")
            clients = [torch.distributed.FileStore(path, world_size) for _ in range(world_size)]
            for client in clients:
                client.set_timeout(timedelta(seconds=5))
            del client
            failed_key = f"{_PREFIX}/init/state/1" if fail_body else None
            stores = [StoreWitness(client, rank, events, failed_key if rank == 2 else None)
                      for rank, client in enumerate(clients)]
            initial_keys = clients[0].num_keys()
            for module, name, value in (
                (hybrid, "_MIN_HOST_STATE_BYTES", _SIZE),
                (hybrid, "_MIN_WEIGHT_BYTES", _SIZE),
                (hybrid, "_CHUNK", _CHUNK),
                (hybrid, "_native_tcp_connection", lambda *_: True),
                (hybrid, "_offer", arena.offer),
                (hybrid, "_attach", arena.attach),
                (_block_weight, "discover", lambda: SimpleNamespace() if lane.rank in (0, 2) else None),
                (_block_weight_policy, "supported_size", lambda size: size == _SIZE),
                (_weight_link, "_optional_numpy", lambda: None),
            ):
                scope.enter_context(patch.object(module, name, value))
            try:
                with ThreadPoolExecutor(max_workers=world_size) as pool:
                    results = list(pool.map(worker, range(world_size)))
                self.assertEqual(clients[0].num_keys(), initial_keys)
                for key in {event[2] for event in events if event[0] == "set"}:
                    self.assertFalse(clients[0].check([key]), key)
            finally:
                stores.clear()
                clients.clear()
        self.assertEqual(arena.slots, {})
        self.assertEqual(arena.views, set())
        self.assertEqual(arena.failed, fail_mapping)
        if fail_apply is not None or fail_body:
            self.assertEqual(results, [None] * world_size)
            self.assertFalse(any(event[0] == "acked" for event in events))
        else:
            self.assertEqual(results, [expected] * world_size)
            applications = [events.index(("apply", rank, expected, _SIZE)) for rank in range(1, world_size)]
            acknowledgements = [events.index(("acked", rank)) for rank in range(world_size)]
            self.assertLess(max(applications), min(acknowledgements))
        return events

    def assert_body_readers(self, events, body_name, ranks):
        key = f"{_PREFIX}/init/{body_name}/"
        body = [event for event in events if event[0] in ("set", "get")
                and event[2].startswith(key) and event[2][len(key):].isdecimal()]
        self.assertEqual({rank for action, rank, _, _ in body if action == "set"}, {0})
        writes = [(name, size) for action, _, name, size in body if action == "set"]
        self.assertGreater(len(writes), 1)
        self.assertEqual([name for name, _ in writes], [f"{key}{i}" for i in range(len(writes))])
        self.assertTrue(all(size == _CHUNK for _, size in writes[:-1]))
        self.assertLessEqual(sum(size for _, size in writes), _SIZE + _CHUNK)
        self.assertGreater(sum(size for _, size in writes), _SIZE)
        reads = [(rank, name, size) for action, rank, name, size in body if action == "get"]
        self.assertCountEqual(reads, [(rank, name, size) for rank in ranks for name, size in writes])

    def assert_shared_fanout(self, events, leader=2):
        key = f"{_PREFIX}/init/local/result-{leader}"
        writes = [event for event in events if event[:3] == ("set", leader, key)]
        reads = [event for event in events if event[:3] == ("get", leader + 1, key)]
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(reads), 1)
        self.assertLess(events.index(writes[0]), events.index(reads[0]))

    def test_one_remote_store_reader_applies_the_packed_initial_state_to_both_replicas(self):
        events = self.collective()
        self.assert_body_readers(events, "state", (2,))
        self.assert_shared_fanout(events)
        self.assertIn(("borrow", 3, True), events)

    def test_older_rank_continues_to_read_the_legacy_raw_result(self):
        events = self.collective(older_rank=3)
        self.assert_body_readers(events, "result", (1, 2, 3))
        marker = f"{_PREFIX}/init/state"
        self.assertFalse(any(event[0] == "set" and event[2].startswith(marker) for event in events))

    def test_failed_remote_mapping_reads_the_same_global_payload_directly(self):
        events = self.collective(fail_mapping=True)
        self.assert_body_readers(events, "state", (1, 2, 3))
        local = f"{_PREFIX}/init/local/"
        self.assertFalse(any(event[0] == "set" and event[2].startswith(local) for event in events))

    def test_one_failed_remote_group_keeps_the_other_remote_fanout(self):
        events = self.collective(world_size=6, fail_mapping=True)
        self.assert_body_readers(events, "state", (2, 3, 4))
        self.assert_shared_fanout(events, leader=4)
        self.assertIn(("borrow", 5, True), events)

    def test_remote_follower_application_failure_is_collective_and_cleans_keys_and_slots(self):
        events = self.collective(fail_apply=3)
        self.assert_body_readers(events, "state", (2,))
        self.assert_shared_fanout(events)
        self.assertFalse(any(event[:2] == ("apply", 3) for event in events))

    def test_remote_leader_body_error_is_forwarded_to_follower_and_all_acks(self):
        events = self.collective(fail_body=True)
        self.assertIn(("read-error", 2, f"{_PREFIX}/init/state/1"), events)
        self.assert_shared_fanout(events)
        self.assertFalse(any(event[0] == "apply" and event[1] in (2, 3) for event in events))
