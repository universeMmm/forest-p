"""Numerical and topology checks for the grouped transport, using in-process host slots."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event, local
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridHostMemoryTests(unittest.TestCase):
    def test_host_attachment_requires_a_full_readable_proof(self):
        valid = bytes(range(32))
        short = valid[:9]
        unreadable = memoryview(valid)
        unreadable.release()
        cases = (
            ("valid", valid, sha256(valid).hexdigest(), True),
            ("short", short, sha256(short).hexdigest(), False),
            ("unreadable", unreadable, sha256(valid).hexdigest(), False),
        )
        for label, proof, digest, accepted in cases:
            with self.subTest(proof=label):
                handle = SimpleNamespace(buf=proof, close=Mock())
                with patch.object(hybrid, "_open", return_value=handle):
                    attached = hybrid._attach(["slot", digest])
                self.assertIs(attached, handle if accepted else None)
                self.assertEqual(handle.close.call_count, int(not accepted))

    def test_failed_group_preserves_independent_shared_slots(self):
        current = local()
        for failure in ("slot", "one-way"):
            for negotiated in (False, True):
                with self.subTest(failure=failure, negotiated=negotiated):
                    store = local_test_store(timeout=5)
                    islands = (0, 1, 1, 2, 2)
                    slots = {}

                    def offer(resources, size):
                        rank = current.rank
                        if failure == "slot" and rank == 4 and size != 32:
                            return None, None
                        key = (rank, size)
                        handle = SimpleNamespace(close=lambda: None)
                        slots[key] = handle
                        resources.callback(slots.pop, key)
                        return handle, key

                    def attach(descriptor):
                        if descriptor is None:
                            return None
                        sender, size = descriptor
                        if islands[current.rank] != islands[sender]:
                            return None
                        if failure == "one-way" and (current.rank, sender) == (4, 3):
                            return None
                        return slots[sender, size]

                    def discover(rank):
                        current.rank = rank
                        return hybrid._discover_host_memory(
                            store, "islands", rank, 5, 128, 256, group_fallback=negotiated)

                    with (patch.object(hybrid, "_offer", offer), patch.object(hybrid, "_attach", attach),
                          ThreadPoolExecutor(max_workers=5) as pool):
                        results = list(pool.map(discover, range(5)))
                    try:
                        for rank, (groups, memory) in enumerate(results):
                            if negotiated:
                                self.assertEqual(groups, [[0], [1, 2], [3], [4]])
                                self.assertEqual(set(memory.slots), {1, 2} if rank in (1, 2) else set())
                            else:
                                self.assertIsNone(groups)
                                self.assertIsNone(memory)
                        self.assertEqual(set(slots), {(1, 128), (2, 256)} if negotiated else set())
                    finally:
                        for _, memory in results:
                            if memory is not None:
                                memory.close()
                    self.assertFalse(slots)
                    self.assertEqual(store.num_keys(), 0)

    def test_singleton_without_shared_memory_and_remote_peers(self):
        def model_for(rank):
            model = torch.nn.Linear(1, 1)
            with torch.no_grad():
                model.weight.fill_(.5 + rank)
                model.bias.fill_(rank)
            return model

        def loss(model, start, stop):
            x = torch.arange(start, stop, dtype=torch.float32).view(-1, 1)
            return (model(x) - x.square()).square().mean()

        reference = model_for(0)
        optimizer = torch.optim.SGD(reference.parameters(), lr=.01, momentum=.5)
        sizes = (5, 4)
        expected = []
        for size in sizes:
            optimizer.zero_grad(set_to_none=True)
            objective = loss(reference, 0, size)
            objective.backward()
            optimizer.step()
            expected.append((objective.item(), [p.detach().clone() for p in reference.parameters()]))

        # Rank 0 cannot allocate or attach. Exercise both successful and failed peer negotiations.
        for scenario in ("mutual", "one-way", "slot unavailable", "damaged descriptor", "unreadable proof", "map exhausted"):
            with self.subTest(scenario=scenario):
                current = local()
                slots = {}
                store = local_test_store(timeout=10)
                result_readers = {f"mixed/{step}/result": [] for step in range(len(sizes))}
                get = hybrid._get

                def offer(resources, size):
                    rank = current.rank
                    if rank == 0 or (scenario == "slot unavailable" and rank == 2 and size != 32):
                        return None, None
                    name = f"slot-{rank}-{size}"
                    capacity = max(32, size)
                    slot = SimpleNamespace(buf=bytearray(capacity), size=capacity, close=lambda: None)
                    slots[name] = slot
                    resources.callback(slots.pop, name)
                    if scenario == "damaged descriptor" and rank == 1 and size != 32:
                        return slot, [name]
                    return slot, [name, sha256(slot.buf[:32]).hexdigest()]

                def open_peer(name):
                    if current.rank == 0 or (scenario == "one-way" and current.rank == 2 and name.startswith("slot-1-")):
                        raise FileNotFoundError(name)
                    if current.rank == 2 and name.startswith("slot-1-"):
                        if scenario == "map exhausted":
                            raise MemoryError("map capacity exhausted")
                        if scenario == "unreadable proof":
                            view = memoryview(slots[name].buf)
                            view.release()
                            return SimpleNamespace(buf=view, close=lambda: None)
                    return slots[name]

                def read(control, key, *args, **kwargs):
                    if key in result_readers:
                        result_readers[key].append(current.rank)
                    return get(control, key, *args, **kwargs)

                def worker(rank):
                    current.rank = rank
                    model = model_for(rank)
                    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.5) if rank == 0 else None
                    trainer = hybrid.HybridTrainer(model, opt, store, rank=rank, world_size=3,
                                                   device="cpu", prefix="mixed", dynamic=False)
                    observations = []
                    try:
                        for size in sizes:
                            shard = []

                            def compute(start, stop):
                                shard.extend(range(start, stop))
                                return loss(model, start, stop)

                            record = trainer.step(size, compute)
                            observations.append((shard, record["loss"], [p.detach().clone() for p in model.parameters()]))
                        return trainer._groups, observations
                    finally:
                        trainer.close()

                with (patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0), patch.object(hybrid, "_offer", offer),
                      patch.object(hybrid, "_open", open_peer), patch.object(hybrid, "_get", read),
                      ThreadPoolExecutor(max_workers=3) as pool):
                    results = list(pool.map(worker, range(3)))

                self.assertEqual(store.num_keys(), 0)
                self.assertFalse(slots)
                grouped = scenario == "mutual"
                for groups, observations in results:
                    self.assertEqual(groups, [[0], [1, 2]] if grouped else None)
                    for (_, value, weights), (target_loss, target_weights) in zip(observations, expected):
                        self.assertAlmostEqual(value, target_loss, places=5)
                        torch.testing.assert_close(weights, target_weights)
                for step, size in enumerate(sizes):
                    self.assertEqual([i for _, runs in results for i in runs[step][0]], list(range(size)))
                    self.assertEqual(sorted(result_readers[f"mixed/{step}/result"]), [1] if grouped else [1, 2])

    def test_root_grouped_read_failure_reaches_all_ranks_and_retires_unread_frames(self):
        failure_cases = (
            ("receive/0/host1", "Invalid hybrid Store message"),
            ("receive/0/host1/1", "injected grouped gradient read error"),
        )
        for broken_key, message in failure_cases:
            with self.subTest(key=broken_key):
                self._check_grouped_failure_retirement(
                    f"rank 0 could not receive grouped gradients: .*{message}", broken_key=broken_key)

    def test_grouped_worker_failure_reaches_all_ranks_before_later_writes(self):
        for broken_rank, leader in ((0, 0), (2, 1)):
            with self.subTest(rank=broken_rank):
                self._check_grouped_failure_retirement(
                    f"RuntimeError: host leader {leader}: rank {broken_rank}: ValueError: grouped callback failed",
                    broken_rank=broken_rank)

    def test_result_body_write_failure_reports_the_root_error_and_retires_chunks(self):
        groups = [[0, 1], [2, 3]]
        expected = "rank 0 could not publish weights: OSError: injected result chunk write failure"
        for phase, grouped in (("init", False), ("0", False), ("0", True)):
            with self.subTest(phase=phase, grouped=grouped):
                store = local_test_store(timeout=1)
                slots = {rank: SimpleNamespace(buf=bytearray(128), size=128) for rank in range(4)}
                broken = f"failed-result/{phase}/result/1"
                failed_writes = []

                def discover(control, prefix, rank, *shape, **kwargs):
                    bus = hybrid._HostMemory(rank, control)
                    bus.slots = {member: slots[member] for member in groups[rank // 2]}
                    return groups, bus

                def publish(key, value):
                    store.set(key, value)
                    if key == broken and not failed_writes:
                        failed_writes.append(key)
                        raise OSError("injected result chunk write failure")

                def worker(rank):
                    peer = store
                    if rank == 0:
                        peer = Mock(wraps=store)
                        peer.set.side_effect = publish
                    model = torch.nn.Linear(32, 1, bias=False)
                    with torch.no_grad():
                        model.weight.fill_(rank + .5)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
                    trainer = None
                    try:
                        trainer = hybrid.HybridTrainer(model, optimizer, peer, rank=rank, world_size=4,
                                                       device="cpu", prefix="failed-result", dynamic=False)
                        self.assertEqual(trainer._groups, groups if grouped else None)
                        trainer.step(4, lambda start, stop: model.weight.sum())
                    except (OSError, RuntimeError, TimeoutError) as exc:
                        if trainer is not None:
                            self.assertTrue(trainer._failed)
                            self.assertEqual(trainer.report()["steps"], 0)
                        return str(exc), model.weight.detach().clone()
                    finally:
                        if trainer is not None:
                            trainer.close()
                    self.fail("Expected the unpublished result body to terminate the collective")

                with (patch.object(hybrid, "_CHUNK", 64),
                      patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0 if grouped else 1024),
                      patch.object(hybrid, "_discover_host_memory", discover), ThreadPoolExecutor(max_workers=4) as pool):
                    results = list(pool.map(worker, range(4)))
                self.assertEqual(failed_writes, [broken])
                self.assertEqual([message for message, _ in results], [expected] * 4)
                for rank, (_, weight) in enumerate(results):
                    value = rank + .5 if phase == "init" else (.375 if rank == 0 else .5)
                    torch.testing.assert_close(weight, torch.full_like(weight, value), rtol=0., atol=0.)
                self.assertEqual(store.num_keys(), 0)

    def test_non_utf8_error_diagnostic_reaches_every_rank(self):
        groups = [[0, 1], [2, 3]]
        filename = b"bad-\xff.bin".decode(errors="surrogateescape")
        for grouped, failure in ((False, "apply"), (True, "apply"), (True, "compute")):
            with self.subTest(grouped=grouped, failure=failure):
                store = local_test_store(timeout=1)
                slots = [SimpleNamespace(buf=bytearray(64), size=64) for _ in range(4)]

                def discover(control, prefix, rank, *args, **kwargs):
                    bus = hybrid._HostMemory(rank, control)
                    bus.slots = {member: slots[member] for member in groups[rank // 2]}
                    return groups, bus

                def worker(rank):
                    model = torch.nn.Linear(1, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.125) if rank == 0 else None
                    trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=4,
                                                   device="cpu", prefix="error-text", dynamic=False)
                    try:
                        self.assertEqual(trainer._groups, groups if grouped else None)

                        def compute(start, stop):
                            if failure == "compute" and rank == 3:
                                raise OSError(f"could not read {filename}")
                            return model.weight.sum()

                        if failure == "apply" and rank == 2:
                            def load(data):
                                raise OSError(f"could not copy {filename}")

                            trainer._load = load
                        with self.assertRaises(RuntimeError) as observed:
                            trainer.step(4, compute)
                        self.assertTrue(trainer._failed)
                        self.assertEqual(trainer.report()["steps"], 0)
                        return str(observed.exception)
                    finally:
                        trainer.close()

                with (patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0 if grouped else 1024),
                      patch.object(hybrid, "_discover_host_memory", discover), ThreadPoolExecutor(max_workers=4) as pool):
                    failures = list(pool.map(worker, range(4)))
                self.assertEqual(len(set(failures)), 1)
                action = "read" if failure == "compute" else "copy"
                self.assertTrue(failures[0].endswith(fr"could not {action} bad-\udcff.bin"), failures[0])
                self.assertEqual(store.num_keys(), 0)

    def _check_grouped_failure_retirement(self, error, *, broken_key=None, broken_rank=None):
        store = local_test_store(timeout=5)
        groups = [[0], [1, 2], [3, 4]]
        seen = [f"receive/0/seen{rank}" for rank in range(1, 5)]
        published = Event()
        delayed = {rank: Event() for rank in ((1, 3) if broken_rank == 0 else (3,))}
        delayed_keys = tuple(f"receive/0/host{rank}" for rank in delayed)
        retired_after_seen = []
        slots = {rank: SimpleNamespace(buf=bytearray(64), size=64) for rank in range(1, 5)}

        def discover(control, prefix, rank, *shape, **kwargs):
            bus = hybrid._HostMemory(rank, control)
            group = next(group for group in groups if rank in group)
            if len(group) > 1:
                bus.slots = {member: slots[member] for member in group}
            return groups, bus

        def worker(rank):
            peer = Mock(wraps=store) if rank == 0 else store
            if rank == 0:
                def receive(key):
                    value = store.get(key)
                    if key == broken_key:
                        if key.endswith("/1"):
                            raise OSError("injected grouped gradient read error")
                        return b"invalid-gradient"
                    return value

                def send(key, value):
                    store.set(key, value)
                    if key == "receive/0/result":
                        published.set()

                def remove(key):
                    if key.startswith(delayed_keys):
                        retired_after_seen.append(store.check(seen))
                    return store.delete_key(key)

                peer.get.side_effect = receive
                peer.set.side_effect = send
                peer.delete_key.side_effect = remove
            model = torch.nn.Linear(16, 1, bias=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
            trainer = hybrid.HybridTrainer(model, optimizer, peer, rank=rank, world_size=5,
                                           device="cpu", prefix="receive", dynamic=False)
            before = model.weight.detach().clone()

            def loss(start, stop):
                if rank == broken_rank:
                    raise ValueError("grouped callback failed")
                return model.weight.sum()

            try:
                self.assertEqual(trainer._groups, groups)
                if rank in delayed:
                    publish = trainer._group_gradient_put

                    def publish_after_abort(*args, **kwargs):
                        if published.wait(3):
                            delayed[rank].set()
                        return publish(*args, **kwargs)

                    trainer._group_gradient_put = publish_after_abort
                with self.assertRaisesRegex(RuntimeError, error) as observed:
                    trainer.step(5, loss)
                self.assertTrue(trainer._failed)
                self.assertEqual(trainer.report()["steps"], 0)
                torch.testing.assert_close(model.weight, before, rtol=0., atol=0.)
                return str(observed.exception)
            finally:
                trainer.close()

        with (patch.object(hybrid, "_CHUNK", 64), patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0),
              patch.object(hybrid, "_discover_host_memory", discover), ThreadPoolExecutor(max_workers=5) as pool):
            failures = list(pool.map(worker, range(5)))
        self.assertEqual(len(set(failures)), 1)
        self.assertTrue(all(observed.is_set() for observed in delayed.values()),
                        "Abort was not delivered before the later write")
        self.assertTrue(retired_after_seen and all(retired_after_seen))
        self.assertEqual(store.num_keys(), 0)

    def test_local_input_retirement_failure_reaches_all_ranks(self):
        groups = [[0, 1], [2, 3]]
        for leader in (0, 2):
            with self.subTest(leader=leader):
                store = local_test_store(timeout=3)
                broken = f"retire-local/0/local/input-{leader + 1}"
                attempts = []
                slots = {rank: SimpleNamespace(buf=bytearray(64), size=64) for rank in range(4)}

                def discover(control, prefix, rank, *shape, **kwargs):
                    bus = hybrid._HostMemory(rank, control)
                    bus.slots = {member: slots[member] for member in groups[rank // 2]}
                    return groups, bus

                def remove(key):
                    if key == broken:
                        attempts.append(key)
                        if len(attempts) == 1:
                            raise OSError("injected notification deletion error")
                    return store.delete_key(key)

                def worker(rank):
                    peer = store
                    if rank == leader:
                        peer = Mock(wraps=store)
                        peer.delete_key.side_effect = remove
                    model = torch.nn.Linear(16, 1, bias=False)
                    optimizer = torch.optim.SGD(model.parameters(), lr=.1) if rank == 0 else None
                    trainer = hybrid.HybridTrainer(model, optimizer, peer, rank=rank, world_size=4,
                                                   device="cpu", prefix="retire-local", dynamic=False)
                    before = model.weight.detach().clone()
                    try:
                        with self.assertRaises(RuntimeError) as observed:
                            trainer.step(4, lambda start, stop: model.weight.sum())
                        self.assertTrue(trainer._failed)
                        self.assertEqual(trainer.report()["steps"], 0)
                        torch.testing.assert_close(model.weight, before, rtol=0., atol=0.)
                        return str(observed.exception)
                    finally:
                        trainer.close()

                with (patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0),
                      patch.object(hybrid, "_discover_host_memory", discover), ThreadPoolExecutor(max_workers=4) as pool):
                    failures = list(pool.map(worker, range(4)))
                message = (f"RuntimeError: host leader {leader}: rank {leader} could not retire local notification: "
                           "injected notification deletion error")
                self.assertEqual(failures, [message] * 4)
                self.assertEqual(attempts, [broken, broken])
                self.assertEqual(store.num_keys(), 0)

    def test_partial_gradients_and_empty_shards_match_serial_sgd(self):
        class Net(torch.nn.Module):
            def __init__(self, rank):
                super().__init__()
                for name, size in (("common", 1), ("tail", 2), ("early", 2), ("middle", 3), ("unused", 1)):
                    self.register_parameter(name, torch.nn.Parameter(torch.arange(size) * .1 + .25 + rank))
                self.register_buffer("marker", torch.tensor(rank))
                self.register_buffer("padding", torch.full((hybrid._MIN_HOST_STATE_BYTES,), rank, dtype=torch.uint8))

            def loss(self, ids):
                prediction = self.common * (ids + 1)
                for gate, p in ((ids < 4, self.early), ((4 <= ids) & (ids < 6), self.middle), (ids >= 6, self.tail)):
                    if gate.any():
                        prediction = prediction + gate * p[ids % p.numel()]
                return (prediction - .5).square().mean()

        # Global size, disjoint shard sizes, merged remote gradient bytes, unmerged remote bytes.
        cases = (
            (8, [2, 2, 2, 2], 24, 28),
            (2, [0, 1, 1, 0], 12, 12),
            (0, [0, 0, 0, 0], 0, 0),
            (1, [0, 0, 0, 1], 12, 12),
            (1, [1, 0, 0, 0], 0, 0),
            (9, [2, 3, 2, 2], 24, 36),
        )
        optimizer_settings = dict(lr=.01, momentum=.2, weight_decay=.05)
        reference = Net(0)
        reference_optimizer = torch.optim.SGD(reference.parameters(), **optimizer_settings)
        weight_bytes = sum(t.numel() * t.element_size() for t in reference.state_dict().values())
        gradient_bytes = 4 * sum(p.numel() for p in reference.parameters())

        def snapshot(model):
            weights = [p.detach().clone() for p in model.parameters()]
            gradients = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
            return weights, gradients, model.marker.item()

        expected = []
        for size, counts, _, _ in cases:
            reference_optimizer.zero_grad(set_to_none=True)
            loss = None
            if size:
                objective = reference.loss(torch.arange(size))
                loss = objective.item()
                objective.backward()
                reference_optimizer.step()
            if counts[0]:
                reference.marker.add_(1)
            expected.append((loss, snapshot(reference)))

        store = local_test_store(timeout=10)
        groups = [[0, 1], [2, 3]]
        slots = []
        buses = [None] * 4
        for rank in range(4):
            capacity = gradient_bytes if rank % 2 else weight_bytes
            slots.append(SimpleNamespace(buf=bytearray(capacity), size=capacity))

        def discover(control, prefix, rank, world_size, state_size, gradient_size, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((world_size, state_size, gradient_size), (4, weight_bytes, gradient_bytes))
            bus = hybrid._HostMemory(rank, control)
            bus.slots = {i: slots[i] for i in groups[rank // 2]}
            buses[rank] = bus
            return groups, bus

        def worker(rank):
            model = Net(rank)
            optimizer = torch.optim.SGD(model.parameters(), **optimizer_settings) if rank == 0 else None
            trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=4,
                                           device="cpu", prefix="grouped", dynamic=False)
            observed = []
            try:
                for size, _, _, _ in cases:
                    def compute(start, stop):
                        model.marker.add_(rank + 1)
                        return model.loss(torch.arange(start, stop))

                    observed.append((trainer.step(size, compute), snapshot(model)))
                self.assertEqual(torch.count_nonzero(model.padding).item(), 0)
                return observed
            finally:
                trainer.close()

        with patch.object(hybrid, "_discover_host_memory", discover), ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(4)))
        self.assertEqual(store.num_keys(), 0)
        self.assertTrue(all(bus is not None and not bus.slots for bus in buses))

        for rank, observations in enumerate(results):
            for step, ((record, actual), (loss, target)) in enumerate(zip(observations, expected)):
                with self.subTest(rank=rank, step=step):
                    _, counts, merged, unmerged = cases[step]
                    self.assertEqual(record["allocations"], counts)
                    self.assertEqual(record["transport"], dict(
                        remote_gradient_payload_bytes=merged, direct_remote_gradient_payload_bytes=unmerged,
                        remote_weight_payload_bytes=weight_bytes, direct_remote_weight_payload_bytes=2 * weight_bytes))
                    if loss is None:
                        self.assertIsNone(record["loss"])
                    else:
                        self.assertAlmostEqual(record["loss"], loss, places=5)
                    weights, grads, marker = actual
                    self.assertEqual(marker, target[2])
                    torch.testing.assert_close(weights, target[0], atol=1e-6, rtol=1e-6)
                    if rank == 0:
                        # Only the optimizer owner exposes the reduced gradients. None skips momentum and decay.
                        torch.testing.assert_close(grads, target[1], atol=1e-6, rtol=1e-6)
