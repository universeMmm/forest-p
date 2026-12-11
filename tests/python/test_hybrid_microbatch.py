"""Numerical and failure checks for sample-weighted local microbatches."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid


def model_and_optimizer(name, owner):
    model = torch.nn.ParameterDict({
        key: torch.nn.Parameter(torch.tensor(value)) for key, value in (("gain", .4), ("rare", -.5), ("unused", .8))
    })
    optimizer = None
    if owner:
        if name == "AdamW":
            optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.04)
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=.02, weight_decay=.04, momentum=.3)
    return model, optimizer


def objective(model, start, stop):
    ids = torch.arange(start, stop)
    values = (ids + 1) * .125
    for gate, parameter in ((ids % 5 == 0, model.gain), (ids == 13, model.rare)):
        if gate.any():
            values = values + gate * parameter
    # Some slices contain only constants. Their samples still count toward the mean loss.
    return values.square().mean()


def snapshot(model):
    weights = {name: p.detach().clone() for name, p in model.items()}
    gradients = {name: None if p.grad is None else p.grad.clone() for name, p in model.items()}
    return weights, gradients


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridMicrobatchTests(unittest.TestCase):
    sizes = (15, 0, 1, 14)

    def ranks(self, count, worker):
        store = local_test_store(timeout=5)
        with ThreadPoolExecutor(max_workers=count) as pool:
            runs = list(pool.map(lambda rank: worker(rank, store), range(count)))
        self.assertEqual(store.num_keys(), 0)
        return runs

    def test_pair_policies_require_compatible_devices_and_a_verified_local_probe(self):
        # Use CPU storage throughout. Only device metadata and the OS mapping primitive are simulated.
        lane = local()

        class MetadataTrainer(hybrid.HybridTrainer):
            def _weights(self):
                return b""

            def _load(self, data):
                if data:
                    raise AssertionError("Unexpected test payload")

        class OlderPeer(MetadataTrainer):
            version = None

            # Simulate a peer that omits or advertises an older version of the cold-start protocol.
            def _exchange(self, phase, local, combine):
                def without_feature(message, field):
                    header, data = message
                    header.pop("cold_fill_tail", None)
                    if self.version == 2:
                        return header, data  # This peer supports capacity negotiation without tail filling.
                    if self.version is not None and field == "cold_protocol":
                        header[field] = self.version
                    else:
                        header.pop(field, None)
                    return header, data

                return super()._exchange(phase, lambda: without_feature(local(), "cold_protocol"),
                                         lambda messages: without_feature(combine(messages), "cold_cpu"))

        class FirstVersionPeer(OlderPeer):
            version = 1

        class CapacityPeer(OlderPeer):
            version = 2

        cases = (
            # device order, GPU name, dynamic, IPC proof, older rank, alignment, cold CPU rank
            (("mps", "cpu"), "Apple M5", True, "shared", None, True, 1),
            (("cpu", "mps:0"), "Apple M5", True, "shared", None, True, 0),
            (("mps", "cpu"), "Apple M5", True, "other-namespace", None, False, None),
            (("mps", "cpu"), "Apple M5", True, "wrong-proof", None, False, None),
            (("mps", "cpu"), "Apple M5", True, "unavailable", None, False, None),
            (("mps", "cpu"), "Apple M4", True, "shared", None, False, 1),
            (("mps", "cpu"), RuntimeError("name unavailable"), True, "shared", None, False, 1),
            (("mps", "cpu"), "Apple M5", False, "shared", None, False, None),
            (("cuda:0", "cpu"), None, True, "shared", None, False, 1),
            (("cpu", "cuda:1"), None, True, "shared", None, False, 0),
            (("cuda:0", "cpu"), None, True, "other-namespace", None, False, None),
            (("cpu", "cpu"), None, True, "shared", None, False, None),
            (("mps", "cpu"), "Apple M5", True, "shared", (0, OlderPeer), True, None),
            (("mps", "cpu"), "Apple M5", True, "shared", (1, OlderPeer), True, None),
            (("mps", "cpu"), "Apple M5", True, "shared", (0, CapacityPeer), True, 1),
            (("mps", "cpu"), "Apple M5", True, "shared", (1, CapacityPeer), True, 1),
            (("cuda:0", "cpu"), None, True, "shared", (1, OlderPeer), False, None),
            (("cuda:0", "cpu"), None, True, "shared", (0, FirstVersionPeer), False, None),
            (("cuda:0", "cpu"), None, True, "shared", (1, FirstVersionPeer), False, None),
        )
        for devices, chip, dynamic, namespace, older_rank, aligned, cold_cpu in cases:
            with self.subTest(devices=devices, chip=chip, dynamic=dynamic, namespace=namespace, older_rank=older_rank):
                proof = bytes(range(32))
                owner = SimpleNamespace(close=Mock(), unlink=Mock())
                peer = SimpleNamespace(buf=proof if namespace == "shared" else bytes(32), close=Mock())

                def open_probe(name=None, size=None):
                    if namespace == "unavailable":
                        raise OSError("Cannot allocate the probe")
                    if size is not None:
                        return owner, ["probe", sha256(proof).hexdigest()]
                    if namespace == "other-namespace":
                        raise FileNotFoundError(name)
                    return peer

                def worker(rank, store):
                    lane.device = torch.device(devices[rank])
                    model = torch.nn.Linear(1, 1)
                    optimizer = SimpleNamespace(param_groups=[{"params": list(model.parameters())}]) if rank == 0 else None
                    trainer_type = older_rank[1] if older_rank and rank == older_rank[0] else MetadataTrainer
                    trainer = trainer_type(model, optimizer, store, rank=rank, world_size=2, device=lane.device,
                                           dynamic=dynamic, prefix="scope")
                    return trainer._align_local_pair, trainer._cold_cpu, trainer._cold_fill_tail

                get_name = Mock(side_effect=chip) if isinstance(chip, Exception) else Mock(return_value=chip)
                with (patch.object(hybrid, "sys", SimpleNamespace(platform="darwin")),
                      patch.object(hybrid, "_open", open_probe),
                      patch.object(torch.backends, "mps", SimpleNamespace(get_name=get_name), create=True),
                      patch.object(torch.nn.Parameter, "device", property(lambda p: lane.device))):
                    fill = aligned and cold_cpu is not None and older_rank is None
                    self.assertEqual(self.ranks(2, worker), [(aligned, cold_cpu, fill)] * 2)
                self.assertEqual(owner.close.call_count, owner.unlink.call_count)
                if aligned or cold_cpu is not None or namespace == "wrong-proof":
                    peer.close.assert_called_once_with()
                    owner.unlink.assert_called_once_with()

    def test_pair_allocations_match_frozen_finite_cap_cases(self):
        # Frozen candidate allocations include asymmetric rates, a partial solution and a rejected costly move.
        for base, rates, caps, expected in (
                ([42, 22], [2, 1], [16, 8], [48, 16]),
                ([22, 42], [1, 2], [8, 16], [16, 48]),
                ([21, 20], [2, 1], [16, 8], [25, 16]),
                ([3, 61], [.1, 6], [16, 8], [3, 61]),
                ([0, 1], [1, 2], [16, 8], [0, 1])):
            with self.subTest(base=base, caps=caps):
                self.assertEqual(hybrid._align_pair(base, rates, caps), expected)
        # The production policy keeps ordinary EWMA dispatch when either lane has no cap.
        self.assertEqual(hybrid._align_pair([1, 9], [1, 1], [None, 8]), [1, 9])

    def test_verified_pair_exchanges_caps_after_the_first_real_update(self):
        clock = local()

        def worker(rank, store):
            model, optimizer = model_and_optimizer("SGD", rank == 0)
            session = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=2, device="cpu", prefix="caps")
            # Exercise the training path selected by the topology test, with real CPU autograd.
            session._align_local_pair = True
            clock.value = 0.

            def compute(start, stop):
                clock.value += (stop - start) / (2 if rank == 0 else 1)
                return objective(model, start, stop)
            first = session.step(64, compute, microbatch_size=(16, 8)[rank])
            second = session.step(64, compute, microbatch_size=(16, None)[rank])
            return (first["allocations"], first["next_allocations"], second["allocations"],
                    second["next_allocations"], session._caps)

        with patch.object(hybrid, "time", SimpleNamespace(perf_counter=lambda: clock.value)):
            reports = self.ranks(2, worker)
        self.assertEqual(reports, [([32, 32], [48, 16], [48, 16], [42, 22], [16, None])] * 2)

    def test_only_the_first_nonempty_batch_uses_the_current_role_specific_caps(self):
        for cpu, caps, size, fill, expected in (
            (0, (8, 32), 512, False, [102, 410]),
            (1, (16, 8), 512, False, [341, 171]),
            (0, (8, 16), 512, False, [171, 341]),
            (1, (32, 8), 64, False, [32, 32]),
            (0, (8, 16), 64, False, [32, 32]),
            (0, (8, None), 512, False, [256, 256]),
            (1, (16, 8), 64, True, [48, 16]),
            (0, (8, 16), 64, True, [16, 48]),
            (1, (16, 8), 512, True, [352, 160]),
            (0, (8, 16), 512, True, [160, 352]),
        ):
            with self.subTest(cpu=cpu, caps=caps, size=size, fill=fill):
                reference, sgd = model_and_optimizer("SGD", True)
                reference_loss = objective(reference, 0, size)
                reference_loss.backward()
                sgd.step()
                expected_weights, _ = snapshot(reference)

                def worker(rank, store):
                    model, optimizer = model_and_optimizer("SGD", rank == 0)
                    session = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=2, device="cpu",
                                                   prefix="first-batch")
                    # The topology cases above cover negotiation. These lanes run the selected policy on real CPU tensors.
                    session._cold_cpu = cpu
                    session._cold_fill_tail = fill
                    empty = session.step(0, Mock(side_effect=AssertionError("empty callback")), microbatch_size=1)
                    self.assertEqual((empty["allocations"], session._cold_cpu), ([0, 0], cpu))
                    visited = []

                    def compute(start, stop):
                        visited.extend(range(start, stop))
                        return objective(model, start, stop)

                    first = session.step(size, compute, microbatch_size=caps[rank])
                    self.assertIsNone(session._cold_cpu)
                    torch.testing.assert_close(torch.tensor(first["loss"]), reference_loss.detach())
                    torch.testing.assert_close(snapshot(model)[0], expected_weights)
                    second = session.step(size, lambda a, b: objective(model, a, b), microbatch_size=64)
                    self.assertEqual(second["allocations"], first["next_allocations"])
                    return first["allocations"], visited

                runs = self.ranks(2, worker)
                self.assertEqual([counts for counts, _ in runs], [expected, expected])
                self.assertEqual(runs[0][1] + runs[1][1], list(range(size)))

    def test_small_cold_batch_uses_only_the_existing_gradient_and_weight_exchange(self):
        class Meter:
            def __init__(self, store):
                self.store = store
                self.calls = Counter()

            def __getattr__(self, operation):
                method = getattr(self.store, operation)

                def observed(key, *args):
                    self.calls[(operation, key)] += 1
                    return method(key, *args)
                return observed

        def worker(rank, store):
            model, optimizer = model_and_optimizer("SGD", rank == 0)
            measured = Meter(store)
            trainer = hybrid.HybridTrainer(model, optimizer, measured, rank=rank, world_size=2,
                                           device="cpu", prefix="messages")
            trainer._cold_cpu = 1
            measured.calls.clear()
            result = trainer.step(64, lambda a, b: objective(model, a, b), microbatch_size=(16, 8)[rank])
            self.assertEqual(result["allocations"], [32, 32])
            return measured.calls

        first, second = self.ranks(2, worker)
        self.assertEqual(first + second, Counter((op, "messages/0/" + key)
                         for op in ("set", "get", "delete_key") for key in ("rank1", "result", "ack1")))

    def test_inconsistent_first_batch_fails_both_ranks_across_the_handshake_boundary(self):
        for totals, error in (((64, 65), "disagree"), ((65, 64), "disagree"),
                              ((0, 512), "disagree"), ((512, 0), "disagree"),
                              ((None, 128), "global_samples"), ((128, None), "global_samples")):
            with self.subTest(totals=totals):
                def worker(rank, store):
                    model, optimizer = model_and_optimizer("AdamW", rank == 0)
                    trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=2,
                                                   device="cpu", prefix="unmatched")
                    trainer._cold_cpu = 1
                    original = snapshot(model)[0]
                    with self.assertRaisesRegex(RuntimeError, error) as failure:
                        trainer.step(totals[rank], lambda a, b: objective(model, a, b), microbatch_size=8)
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        trainer.step(1, Mock())
                    torch.testing.assert_close(snapshot(model)[0], original, atol=0, rtol=0)
                    self.assertFalse(optimizer.state if optimizer else {})
                    return str(failure.exception)

                errors = self.ranks(2, worker)
                self.assertEqual(errors[0], errors[1])

    def train(self, name, limits):
        def worker(rank, store):
            model, optimizer = model_and_optimizer(name, rank == 0)
            updates = Mock()
            if optimizer is not None:
                optimizer.register_step_post_hook(updates)
            session = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=len(limits),
                                           device="cpu", prefix="batch", dynamic=False)
            records = []
            for size in self.sizes:
                slices = []

                def compute(start, stop):
                    slices.append((start, stop))
                    return objective(model, start, stop)

                kwargs = {} if limits[rank] is None else {"microbatch_size": limits[rank]}
                result = session.step(size, compute, **kwargs)
                records.append((slices, result["allocations"], result["loss"], *snapshot(model), updates.call_count))
            session.close()
            return records
        if len(limits) != 4:
            return self.ranks(len(limits), worker)
        groups = [[0, 1], [2, 3]]
        model, _ = model_and_optimizer(name, False)
        capacity = sum(p.numel() * p.element_size() for p in model.parameters())
        slots = [SimpleNamespace(buf=bytearray(capacity), size=capacity) for _ in limits]

        def discover(store, prefix, rank, world_size, weights, gradients, *, group_fallback):
            self.assertTrue(group_fallback)
            bus = hybrid._HostMemory(rank, store)
            bus.slots = {i: slots[i] for i in groups[rank // 2]}
            return groups, bus

        with patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0), patch.object(hybrid, "_discover_host_memory", discover):
            return self.ranks(4, worker)

    def test_weighted_partial_gradients_and_one_update_per_global_batch(self):
        for name in ("SGD", "AdamW"):
            model, optimizer = model_and_optimizer(name, True)
            reference = []
            for size in self.sizes:
                loss = None
                optimizer.zero_grad(set_to_none=True)
                if size:
                    full = objective(model, 0, size)
                    loss = full.item()
                    full.backward()
                    optimizer.step()
                reference.append((loss, *snapshot(model)))
            for limits in ((2,), (3, 2), (2, 3, 1, 2)):
                for rank, records in enumerate(self.train(name, limits)):
                    for step, (slices, counts, loss, weights, gradients, updates) in enumerate(records):
                        with self.subTest(optimizer=name, limits=limits, rank=rank, step=step):
                            start = sum(counts[:rank])
                            stop = start + counts[rank]
                            cap = limits[rank]
                            self.assertEqual(slices, [(i, min(i + cap, stop)) for i in range(start, stop, cap)])
                            expected_loss, expected_weights, expected_gradients = reference[step]
                            if expected_loss is None:
                                self.assertIsNone(loss)
                            else:
                                self.assertAlmostEqual(loss, expected_loss, places=6)
                            torch.testing.assert_close(weights, expected_weights)
                            if rank == 0:
                                self.assertEqual(updates, sum(n > 0 for n in self.sizes[:step + 1]))
                                torch.testing.assert_close(gradients, expected_gradients)

    def test_omitted_cap_and_large_cap_match_exactly(self):
        original = self.train("SGD", (None, None))
        single = self.train("SGD", (64, 64))
        torch.testing.assert_close(single, original, atol=0, rtol=0)
        for rank, records in enumerate(original):
            for slices, counts, *_ in records:
                self.assertEqual(len(slices), int(counts[rank] > 0))

    def test_warm_tail_keeps_shards_and_invariant_objective(self):
        def run(with_hint):
            def worker(rank, store):
                model, optimizer = model_and_optimizer("SGD", rank == 0)
                trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=2,
                                               device="cpu", prefix="warm-tail", dynamic=False)
                # Exercise the rank-local planner with real Store reduction and CPU tensors.
                if rank == 1:
                    trainer._warm_tail = hybrid.WarmTailPlanner()
                reports, visited = [], []
                for size, length in ((18, 48), (0, 48), (68, 64), (68, 48)):
                    slices = []

                    def compute(first, last):
                        slices.append((first, last))
                        return objective(model, first, last)

                    report = trainer.step(size, compute, microbatch_size=16,
                                          sequence_length=length if with_hint else None)
                    reports.append((report["allocations"], report["loss"]))
                    visited.append(slices)
                trainer.close()
                return reports, visited, snapshot(model)[0]

            return self.ranks(2, worker)

        baseline, candidate = run(False), run(True)
        self.assertEqual(candidate[0][1], baseline[0][1])
        self.assertEqual(candidate[1][1][:-1], baseline[1][1][:-1])
        self.assertEqual(baseline[1][1][-1], [(34, 50), (50, 66), (66, 68)])
        self.assertEqual(candidate[1][1][-1], [(34, 50), (50, 59), (59, 68)])
        for (before, _, weights), (after, _, replanned_weights) in zip(baseline, candidate):
            torch.testing.assert_close(weights, replanned_weights)
            for (counts, loss), (new_counts, new_loss) in zip(before, after):
                self.assertEqual(new_counts, counts)
                if loss is None:
                    self.assertIsNone(new_loss)
                else:
                    self.assertAlmostEqual(new_loss, loss, delta=1e-5)

    def test_invalid_cap_or_late_callback_error_aborts_all_ranks_without_an_update(self):
        def run(cap, size, failure, cold=False, sequence=None):
            def worker(rank, store):
                model, optimizer = model_and_optimizer("AdamW", rank == 0)
                session = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=2,
                                               device="cpu", prefix="abort", dynamic=cold)
                if cold:
                    session._cold_cpu = 1
                before = snapshot(model)[0]
                calls = []

                def compute(start, stop):
                    calls.append((start, stop))
                    if failure and rank == 1 and stop == size:
                        raise ValueError("last slice failed")
                    return objective(model, start, stop)

                error = "last slice failed" if failure else "microbatch_size" if sequence is None else "sequence_length"
                with self.assertRaisesRegex(RuntimeError, error):
                    session.step(size, compute, microbatch_size=cap if rank else 2,
                                 sequence_length=sequence if rank else None)
                self.assertEqual(session.report()["steps"], 0)
                self.assertFalse(optimizer.state if optimizer is not None else {})
                torch.testing.assert_close(snapshot(model)[0], before, atol=0, rtol=0)
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    session.step(size, compute)
                if cold:
                    self.assertEqual(calls, [])
                elif rank == 1:
                    self.assertEqual(calls, [(5, 7), (7, 9)] if failure else [])
            self.ranks(2, worker)

        for invalid in (0, -1, True, 1.5):
            with self.subTest(cap=invalid):
                run(invalid, 1, False)  # Rank 1 receives no samples but still participates in validation.
            with self.subTest(sequence_length=invalid):
                run(2, 1, False, sequence=invalid)
        run(2, 9, True)
        run(0, 512, False, cold=True)
