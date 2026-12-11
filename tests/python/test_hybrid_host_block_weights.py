"""One block downlink and an acknowledged local fanout on a four-rank trainer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _block_weight, _block_weight_policy, _group_latency_balance, _uplink_dispatch
from forest_p import _warm_allocation, _weight_link, hybrid
from forest_p import _wide_gradient, _wide_uplink, _wide_uplink_policy


_SIZE = 32 * 1024
_CHUNK = 4096
_WIDE_SIZE = 72 * _CHUNK


class _FixtureGradientCodec:
    @staticmethod
    def pack(raw):
        return zlib.compress(raw).ljust(len(raw) * 4 // 5, b"\0")

    @staticmethod
    def unpack(packet, size):
        raw = zlib.decompress(packet)
        if len(raw) != size:
            raise ValueError("Invalid fixture gradient size")
        return raw


class HostBlockWeightsTests(unittest.TestCase):
    def collective(self, *, older_rank=None, failed_rank=None, custom_copy_rank=None, missing_codec=None,
                   root_slots=True, wide=False, older_wide_rank=None, missing_wide_codec=None,
                   broken_wide_header=False, latency_selected=False, periodic_refresh=False):
        size = _WIDE_SIZE if wide else _SIZE
        block = size // 4
        gradient_bytes = size if wide else 4
        store = local_test_store(timeout=5)
        slots = {rank: SimpleNamespace(buf=bytearray(size), size=size) for rank in range(4)}
        groups = [[0, 1], [2, 3]] if root_slots else [[0], [1], [2, 3]]
        lane = local()
        events = []
        original_get, original_commit = hybrid._get, _weight_link.WeightLink.commit
        original_read = _weight_link.WeightLink.observed_weight_read

        def encoder(before, target):
            def encode_block(offset):
                return zlib.compress(target[offset:offset + block]).ljust(block // 2, b"\0")
            return SimpleNamespace(encode_block=encode_block)

        def decoder(before, encoded_bytes, expected, *, owned):
            encoded = bytearray()
            events.append(("decode", lane.rank, lane.phase))

            def finish():
                self.assertEqual(len(encoded), encoded_bytes)
                decoded = b"".join(zlib.decompress(encoded[start:start + block // 2])
                                   for start in range(0, len(encoded), block // 2))
                self.assertEqual(sha256(decoded).hexdigest(), expected)
                return _block_weight._OwnedWeights(decoded) if owned else decoded

            return SimpleNamespace(feed=encoded.extend, finish=finish)

        codec = SimpleNamespace(encoder=encoder, decoder=decoder)

        def discover_codec():
            return codec if lane.rank in (0, 2) and lane.rank != missing_codec else None

        def discover_slots(store, prefix, rank, world, weight_bytes, grad_bytes, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((weight_bytes, grad_bytes), (size, gradient_bytes))
            bus = hybrid._HostMemory(rank, store)
            members = next(group for group in groups if rank in group)
            bus.slots = {member: slots[member] for member in members} if len(members) > 1 else {}
            if rank != members[0]:
                leader = members[0]
                bus.slots[leader] = SimpleNamespace(buf=memoryview(slots[leader].buf).toreadonly(), size=size)
            return groups, bus

        def read(store, key, *args, **kwargs):
            if key == f"block-test/{lane.phase}/result" and lane.phase != "init":
                events.append(("wire_read", lane.rank, lane.phase))
            return original_get(store, key, *args, **kwargs)

        def commit(link, frame, data):
            events.append(("commit", lane.rank, frame["phase"]))
            return original_commit(link, frame, data)

        test = self

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                mps_fixture = wide and self.rank == (0 if latency_selected else 2)
                if phase != "init" or (self.rank not in (older_rank, older_wide_rank) and not mps_fixture):
                    return super()._exchange(phase, make, combine)

                def older_offer():
                    header, payload = make()
                    if mps_fixture:
                        # Advertising the backend exercises the mixed-host
                        # negotiation with CPU storage in this local fixture.
                        header["device"] = "mps"
                        if latency_selected:
                            header[_warm_allocation.M5_CAPABILITY] = True
                    if self.rank == older_rank:
                        header.pop(hybrid._HOST_BLOCK_WEIGHT, None)
                    if self.rank == older_wide_rank:
                        header.pop(_wide_uplink.CAPABILITY, None)
                    return header, payload

                return super()._exchange(phase, older_offer, combine)

            def _plan(self, total, index):
                return [2] * 4 if wide else super()._plan(total, index)

            def _publish_local(self, key, header, data):
                if "/local/result-" in key:
                    events.append(("fanout", self.rank, lane.phase, len(data), sha256(data).hexdigest()))
                    if periodic_refresh and self.rank == 0 and lane.phase != "init":
                        weight = header["weight_wire"]
                        events.append(("weight_mode", lane.phase, weight["mode"], weight["reason"]))
                return super()._publish_local(key, header, data)

            def _load(self, data):
                if type(data) is memoryview:
                    test.assertTrue(data.readonly)
                    self.borrowed_weights = data
                    events.append(("borrow", self.rank, lane.phase))
                if lane.phase == "1" and self.rank == failed_rank:
                    raise ValueError("local follower rejected its model update")
                result = super()._load(data)
                events.append(("apply", self.rank, lane.phase, sha256(data).hexdigest()))
                return result

            def _check_acks(self, statuses):
                if self.rank in (1, 3) and getattr(self, "borrowed_weights", None) is not None:
                    with test.assertRaises(ValueError):
                        len(self.borrowed_weights)
                    self.borrowed_weights = None
                    events.append(("release", self.rank, lane.phase))
                super()._check_acks(statuses)
                events.append(("acked", self.rank, lane.phase))

        def worker(rank):
            lane.rank, lane.phase = rank, "init"
            model = torch.nn.Module()
            storage = torch.full((size // 4,), .25 + rank) if wide else torch.tensor(.25 + rank)
            model.register_parameter("weight", torch.nn.Parameter(storage))
            if not wide:
                model.register_buffer("state", torch.zeros((size - 4) // 4))
            if rank == custom_copy_rank:
                model.state.copy_ = model.state.copy_
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
            updates = []
            if optimizer is not None:
                optimizer.register_step_post_hook(lambda *_: updates.append(lane.phase))
            trainer = Trainer(model, optimizer, store, rank=rank, world_size=4, device="cpu", dynamic=wide,
                              prefix="block-test", _cluster_nodes=(0, 0, 1, 1), _native_libuv=True)
            try:
                link = trainer._weight_link
                self.assertEqual(link is not None, any(group[0] == rank for group in groups))
                if link is not None:
                    self.assertEqual(link._block is not None, root_slots and older_rank is None and missing_codec is None)
                if wide:
                    self.assertEqual(trainer._wide_uplink is not None, root_slots and older_wide_rank is None
                                     and missing_wide_codec is None and not latency_selected)
                    self.assertEqual(trainer._group_latency is not None, latency_selected)
                    if trainer._wide_uplink is not None:
                        self.assertFalse(trainer._wide_uplink.handoff_enabled)
                rows = []
                phases = ("0", "1", "2") if periodic_refresh else ("0", "1")
                for lane.phase in phases:
                    def loss(start, stop):
                        return model.weight.square().mean()

                    if lane.phase == "1" and broken_wide_header:
                        with self.assertRaises(RuntimeError):
                            trainer.step(8, loss, microbatch_size=2, sequence_length=8)
                        self.assertEqual(updates, ["0"] if rank == 0 else [])
                        self.assertEqual(trainer.report()["steps"], 1)
                        break
                    if lane.phase == "1" and failed_rank is not None:
                        with self.assertRaisesRegex(RuntimeError, "local follower rejected"):
                            trainer.step(8, loss, microbatch_size=2, sequence_length=8 if wide else None)
                        self.assertEqual(trainer.report()["steps"], 1)
                        self.assertTrue(link is None or link.offer()["predecessor"] is None)
                        if wide:
                            self.assertEqual(trainer._wide_uplink.phase, 1)
                            if periodic_refresh and rank == 0:
                                previous = trainer._wide_uplink.previous
                                self.assertEqual(previous.phase, 0)
                                self.assertFalse(previous.periodic_weight_refresh)
                        break
                    row = trainer.step(8, loss, microbatch_size=2, sequence_length=8 if wide else None)
                    if periodic_refresh and rank == 0:
                        previous = trainer._wide_uplink.previous
                        self.assertGreater(previous.ack, 0.)
                        events.append(("wide_committed", previous.phase, previous.mode,
                                       previous.periodic_weight_refresh))
                    weight = row["weight_wire"]
                    digest = sha256(trainer._weights()).hexdigest()
                    record = (weight["mode"], weight["encoded_bytes"], digest, row["loss"])
                    if wide:
                        gradient = row.get("gradient_wire")
                        record += (row.get("gradient_selection"), gradient[0]["mode"] if gradient else "raw")
                    rows.append(record)
                return rows
            finally:
                trainer.close()

        with ExitStack() as patches:
            for module, name, value in (
                (hybrid, "_MIN_HOST_STATE_BYTES", size), (hybrid, "_MIN_WEIGHT_BYTES", size),
                (hybrid, "_CHUNK", _CHUNK), (hybrid, "_native_tcp_connection", lambda *_: True),
                (hybrid, "_discover_host_memory", discover_slots), (hybrid, "_get", read),
                (_block_weight, "BLOCK_BYTES", block), (_block_weight, "discover", discover_codec),
                (_block_weight_policy, "supported_size", lambda count: count == size),
                (_weight_link, "_optional_numpy", lambda: None), (_weight_link.WeightLink, "commit", commit),
                (_weight_link.WeightLink, "observed_weight_read",
                 lambda link, phase, count, elapsed: original_read(link, phase, count, .5)),
            ):
                patches.enter_context(patch.object(module, name, value))
            if wide:
                advance = _wide_uplink_policy.OnlinePolicy.advance

                def issue_one_grant(policy, phase, evidence, *, eligible, context):
                    if periodic_refresh and phase == 2 and evidence is not None:
                        events.append(("wide_receipt", evidence.phase, evidence.mode,
                                       evidence.periodic_weight_refresh))
                    decision = advance(policy, phase, evidence, eligible=eligible, context=context)
                    return replace(decision, _state="trial") if eligible and phase == 0 else decision

                def native_codec():
                    self.assertIn(lane.rank, (0, 2))
                    return _FixtureGradientCodec() if lane.rank != missing_wide_codec else None

                for module, name, value in (
                    (_uplink_dispatch, "supported_size", lambda count: count == size),
                    (_uplink_dispatch, "supported_compression_size", lambda count: False),
                    (_wide_gradient, "supports", lambda count: count == size),
                    (_wide_gradient, "native_backend", native_codec),
                    (_wide_uplink_policy, "supported_size", lambda count: count == size),
                    (_wide_uplink_policy.OnlinePolicy, "advance", issue_one_grant),
                ):
                    patches.enter_context(patch.object(module, name, value))
                if periodic_refresh:
                    patches.enter_context(patch.object(_block_weight_policy, "RAW_REFRESH_STEPS", 1))
                if latency_selected:
                    def latency_offer(groups, layout, raw_bytes, *, exact):
                        if groups == [[0, 1], [2, 3]] and raw_bytes == size and exact:
                            return [layout, size]

                    patches.enter_context(patch.object(_group_latency_balance, "offer", latency_offer))
                if broken_wide_header:
                    publish = _wide_gradient.publish

                    def malformed(store, key, header, raw, backend, **kwargs):
                        return publish(store, key, {**header, _wide_uplink.SHAPE: [8]}, raw, backend, **kwargs)

                    patches.enter_context(patch.object(_wide_gradient, "publish", malformed))
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(worker, range(4)))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(store.num_keys(), 0)
        return results[0], events

    def test_exact_block_fanout_preserves_weights_and_waits_for_follower(self):
        rows, events = self.collective()
        self.assertEqual([(mode, size) for mode, size, _, _ in rows],
                         [("raw", _SIZE), (_block_weight.MODE, _SIZE // 2)])
        digest = rows[1][2]
        self.assertEqual([row for row in events if row[0] in ("wire_read", "decode")],
                         [("wire_read", 2, "0"), ("wire_read", 2, "1"), ("decode", 2, "1")])
        fanout = ("fanout", 2, "1", _SIZE, digest)
        self.assertEqual(events.count(fanout), 1)
        follower_applied = events.index(("apply", 3, "1", digest))
        self.assertLess(events.index(fanout), follower_applied)
        self.assertLess(events.index(("borrow", 3, "1")), follower_applied)
        self.assertLess(follower_applied, events.index(("release", 3, "1")))
        for leader in (0, 2):
            acknowledged = events.index(("acked", leader, "1"))
            self.assertLess(follower_applied, acknowledged)
            self.assertLess(acknowledged, events.index(("commit", leader, "1")))
        legacy, _ = self.collective(older_rank=3)
        self.assertEqual([row[2:] for row in rows], [row[2:] for row in legacy])
        self.assertEqual([row[:2] for row in legacy], [("raw", _SIZE)] * 2)

    def test_missing_codec_at_a_leader_stays_on_the_compatible_frame(self):
        for leader in (0, 2):
            with self.subTest(leader=leader):
                rows, events = self.collective(missing_codec=leader)
                self.assertEqual([row[:2] for row in rows], [("raw", _SIZE)] * 2)
                self.assertFalse(any(row[0] == "decode" for row in events))

    def test_proven_group_layout_overrides_the_admitted_node_layout(self):
        rows, events = self.collective(root_slots=False)
        self.assertEqual([row[:2] for row in rows], [("raw", _SIZE)] * 2)
        self.assertFalse(any(row[0] == "decode" for row in events))
        rows, _ = self.collective(root_slots=False, wide=True)
        self.assertEqual([(row[4], row[5]) for row in rows], [(None, "raw")] * 2)
        self.assertTrue(all(row[0] != _block_weight.MODE for row in rows))

    def test_failed_follower_application_does_not_commit_decoded_frame(self):
        for wide in (False, True):
            with self.subTest(wide=wide):
                _, events = self.collective(failed_rank=3, wide=wide)
                self.assertIn(("decode", 2, "1"), events)
                self.assertIn(("release", 3, "1"), events)
                self.assertFalse(any(row[0] == "commit" and row[2] == "1" for row in events))

    def test_periodic_raw_weights_mark_only_acknowledged_wide_receipts(self):
        for failed_rank in (None, 3):
            with self.subTest(failed_rank=failed_rank):
                _, events = self.collective(wide=True, periodic_refresh=True, failed_rank=failed_rank)
                published = ("weight_mode", "1", "raw", "block_periodic_raw")
                committed = ("wide_committed", 1, _wide_uplink.FEW1, True)
                receipt = ("wide_receipt", 1, _wide_uplink.FEW1, True)
                self.assertIn(("wide_committed", 0, _wide_uplink.RAW, False), events)
                self.assertIn(published, events)
                if failed_rank is None:
                    acked = ("acked", 0, "1")
                    self.assertLess(events.index(published), events.index(acked))
                    self.assertLess(events.index(acked), events.index(committed))
                    self.assertLess(events.index(committed), events.index(receipt))
                else:
                    self.assertNotIn(("acked", 0, "1"), events)
                    self.assertNotIn(committed, events)
                    self.assertNotIn(receipt, events)

    def test_custom_tensor_copy_uses_independent_weight_storage(self):
        ordinary, _ = self.collective()
        custom, events = self.collective(custom_copy_rank=3)
        self.assertEqual(ordinary, custom)
        self.assertIn(("borrow", 1, "1"), events)
        self.assertNotIn(("borrow", 3, "1"), events)

    def test_two_pairs_stream_wide_gradients_and_keep_block_weights(self):
        active, events = self.collective(wide=True)
        self.assertEqual([row[5] for row in active], ["raw", _wide_gradient.MODE])
        self.assertEqual(active[1][0], _block_weight.MODE)
        self.assertIn(("decode", 2, "1"), events)
        for rank in (0, 2):
            self.assertLess(events.index(("apply", 3, "1", active[1][2])), events.index(("commit", rank, "1")))

        legacy_weight, _ = self.collective(wide=True, older_rank=3)
        self.assertEqual([row[5] for row in legacy_weight], ["raw", _wide_gradient.MODE])
        self.assertNotEqual(legacy_weight[1][0], _block_weight.MODE)
        self.assertEqual([row[2:4] for row in active], [row[2:4] for row in legacy_weight])
        raw, _ = self.collective(wide=True, older_wide_rank=3)
        self.assertEqual([row[2:4] for row in active], [row[2:4] for row in raw])

    def test_missing_wide_offer_or_native_endpoint_keeps_weight_blocks(self):
        for missing in (dict(older_wide_rank=3), dict(missing_wide_codec=0), dict(missing_wide_codec=2)):
            with self.subTest(missing=missing):
                rows, events = self.collective(wide=True, **missing)
                self.assertEqual([(row[4], row[5]) for row in rows], [(None, "raw")] * 2)
                self.assertEqual(rows[1][0], _block_weight.MODE)
                self.assertIn(("decode", 2, "1"), events)

    def test_malformed_wide_context_is_rejected_before_root_update(self):
        rows, events = self.collective(wide=True, broken_wide_header=True)
        self.assertEqual(len(rows), 1)
        self.assertFalse(any(event[0] == "commit" and event[2] == "1" for event in events))

    def test_existing_latency_policy_takes_precedence_over_wide_gradients(self):
        rows, events = self.collective(wide=True, latency_selected=True)
        self.assertEqual([(row[4], row[5]) for row in rows], [(None, "raw")] * 2)
        self.assertEqual(rows[1][0], _block_weight.MODE)
        self.assertIn(("decode", 2, "1"), events)

    def test_two_remote_lanes_use_strict_context_even_at_one_tail_microbatch(self):
        def header(ranks, rows):
            return {"total": 20, "members": [(rank, count, 1., .1, _WIDE_SIZE)
                                             for rank, count in zip(ranks, rows, strict=True)],
                    "probe_caps": [4, 4], _wide_uplink.SHAPE: [8, 8]}

        # The ceilings ceil(5/4) and ceil(6/4) are equal, but each
        # device still sees a different final width.
        original = [header((0, 1), (6, 5)), header((2, 3), (5, 4))]
        changed = [header((0, 1), (5, 5)), header((2, 3), (6, 4))]
        original_context, original_local = _wide_uplink.context(original)
        changed_context, changed_local = _wide_uplink.context(changed)
        self.assertIsNone(original_local)
        self.assertIsNone(changed_local)
        self.assertNotEqual(original_context, changed_context)
        self.assertNotEqual(_wide_uplink.context((original[1],)), _wide_uplink.context((changed[1],)))
