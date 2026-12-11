"""Lossless remote weight frames and their collective failure boundaries."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

from forest_p import _block_weight, _block_weight_link, _rice_weight as rice
from forest_p import _weight_link as wire
from forest_p import hybrid

from benchmarks._test_support import local_test_store, torch


class WeightLinkTests(unittest.TestCase):
    def test_block_store_publication_matches_joined_body_and_cleans_failed_parts(self):
        class Store:
            def __init__(self, fail_at=None):
                self.values = {}
                self.fail_at = fail_at

            def set(self, key, data):
                self.values[key] = data
                if key == self.fail_at:
                    raise RuntimeError("write failed")

            def delete_key(self, key):
                self.values.pop(key, None)

        blocks = (bytes(49), bytes(range(53)), bytes(21))
        header = {"part": "value"}
        for width in (32, 128, 512):
            with self.subTest(width=width), patch.object(hybrid, "_CHUNK", width):
                joined, blocked = Store(), Store()
                payload = _block_weight_link.BlockPayload(blocks)
                expected = hybrid._put(joined, "result", header, b"".join(blocks))
                self.assertEqual(hybrid._put(blocked, "result", header, payload), expected)
                self.assertEqual(joined.values, blocked.values)
                self.assertEqual(len(payload), 123)
                self.assertEqual(list(payload.chunks(b"", width)), [])
        with patch.object(hybrid, "_CHUNK", 32):
            broken = Store("result/1")
            payload = _block_weight_link.BlockPayload(blocks)
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                hybrid._put(broken, "result", header, payload)
            self.assertEqual(broken.values, {})
            self.assertEqual(list(payload.chunks(b"", 32)), [])

    def test_block_receipts_require_application_and_old_offers_keep_legacy_raw(self):
        if _block_weight.discover() is None:
            self.skipTest("optional block weight codec unavailable")
        size = (64 << 20) + 4
        data = b"\0" * size
        sender = wire.WeightLink(block_weight_bytes=size)
        recipient = wire.WeightLink(stdlib_weight_bytes=size, block_weight_bytes=size)
        compatible = recipient.offer()
        old = {k: v for k, v in compatible.items() if k != _block_weight_link.OFFER}
        _, _, old_result = sender.prepare("0", data, [old], True)
        self.assertNotIn(_block_weight_link.OFFER, old_result)
        frame, payload, info = sender.prepare("0", data, [compatible], True)
        self.assertEqual((frame["mode"], info["reason"]), ("raw", "block_await_raw"))
        self.assertIs(recipient.receive("0", frame, payload, size), data)
        recipient.observed_weight_read("0", size + 12, size / 60_000_000)
        self.assertIsNone(recipient.offer()[_block_weight_link.OFFER]["receipt"])
        recipient.commit(frame, data)

        # A peer's receipt alone cannot stand in for the sender's past ACK.
        _, _, uncommitted = sender.prepare("1", data, [recipient.offer()], True)
        self.assertEqual(uncommitted["reason"], "block_await_raw")
        sender.prepare("0", data, [compatible], True)
        sender.commit(frame, data)

        # Mock the clock because codec admission depends on machine performance.
        times = iter(index / 100_000 for index in range(100))
        with patch.object(_block_weight_link, "perf_counter", side_effect=lambda: next(times)):
            selected, encoded, measured = sender.prepare("1", data, [recipient.offer()], True)
        self.assertEqual((selected["mode"], measured["reason"]), (_block_weight.MODE, "block_saved_time"))
        self.assertIsInstance(encoded, _block_weight_link.BlockPayload)
        parts = {}
        store = SimpleNamespace(set=parts.__setitem__, get=parts.__getitem__,
                                multi_get=lambda keys: [parts[key] for key in keys])
        count = hybrid._put(store, "result", {"weight_frame": selected}, encoded)
        parts["result"] = b"C" + (count + 1).to_bytes(8, "little")
        with self.assertRaisesRegex(ValueError, "Invalid multipart block weight chunk count"):
            hybrid._get(store, "result", recipient, "1", weight_size=size, batch_weight_chunks=True)
        parts["result"] = b"C" + count.to_bytes(8, "little")
        _, decoded, _ = hybrid._get(store, "result", recipient, "1", weight_size=size, batch_weight_chunks=True)
        self.assertEqual(decoded, data)
        self.assertEqual(recipient.offer()[_block_weight_link.OFFER]["receipt"]["mode"], "raw")
        recipient.commit(selected, decoded)
        receipt = recipient.offer()[_block_weight_link.OFFER]["receipt"]
        self.assertEqual((receipt["mode"], recipient._decode_s), (_block_weight.MODE, 0.))
        self.assertGreater(receipt["decode_s"], 0.)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_cpu_apply_keeps_the_verified_weight_basis_private(self):
        class ChangesInput(torch.Tensor):
            def copy_(self, source):
                result = super().copy_(source)
                source.zero_()
                return result

        class Passthrough(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))

        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("cpu")
        weights = torch.tensor([.25, .50, .75, 1.], dtype=torch.float32)
        data = _block_weight._OwnedWeights(bytes(weights.view(torch.uint8).tolist()))
        basis = bytes(data)
        ordinary = torch.nn.Parameter(torch.zeros_like(weights))
        trainer._state = [ordinary]
        self.assertTrue(trainer._can_apply_weight_buffer())
        with Passthrough():
            self.assertFalse(trainer._can_apply_weight_buffer())
        trainer._load(data)
        self.assertTrue(torch.equal(ordinary, weights))
        with torch.no_grad():
            ordinary.add_(1)
        self.assertEqual(bytes(data), basis)

        custom = torch.zeros_like(weights).as_subclass(ChangesInput)
        trainer._state = [custom]
        self.assertFalse(trainer._can_apply_weight_buffer())
        trainer._load(data)
        self.assertTrue(torch.equal(custom, weights))
        self.assertEqual(bytes(data), basis)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_large_cpu_store_frame_stays_private_under_custom_copy(self):
        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("cpu")
        words = (.25, -0.0, 1.5, -3.0)
        frame = struct.pack("<4f", *words)
        parameter = torch.nn.Parameter(torch.zeros(4))
        trainer._state = [parameter]

        with patch.object(hybrid, "_CHUNK", len(frame)), \
             patch.object(torch, "frombuffer", wraps=torch.frombuffer) as frombuffer:
            trainer._load(frame)
            self.assertIs(frombuffer.call_args.args[0], frame)
            self.assertEqual(trainer._weights(), frame)

            with patch.object(torch._ops, "_len_torch_dispatch_stack_pre_dispatch", return_value=1, create=True):
                trainer._load(frame)
            self.assertIs(type(frombuffer.call_args.args[0]), bytearray)

            copy = parameter.copy_

            def copy_and_clear(source):
                result = copy(source)
                source.zero_()
                return result

            parameter.copy_ = copy_and_clear
            trainer._load(frame)
            self.assertIs(type(frombuffer.call_args.args[0]), bytearray)
            self.assertEqual(trainer._weights(), frame)

        self.assertEqual(frame, struct.pack("<4f", *words))

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_single_tensor_weight_packing_copies_the_logical_values(self):
        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("cpu")
        numbers = torch.tensor([4., -0., 2.5, 8.], dtype=torch.float64)[1:3]
        trainer._state = [numbers]

        with patch.object(torch, "cat", wraps=torch.cat) as cat:
            frame = trainer._weights()
            trainer._state[0] = torch._neg_view(numbers)
            resolved = trainer._weights()
            cat.assert_not_called()
            with patch.object(torch._ops, "_len_torch_dispatch_stack_pre_dispatch", return_value=1, create=True):
                self.assertEqual(trainer._weights(), resolved)
            cat.assert_called_once()

        numbers.add_(1)
        self.assertEqual(frame, struct.pack("=2d", -0., 2.5))
        self.assertEqual(resolved, struct.pack("=2d", 0., -2.5))

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "MPS required")
    def test_mps_apply_transfers_owned_basis_without_aliasing_parameters(self):
        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("mps")
        parameter = torch.nn.Parameter(torch.zeros(4, device=trainer.device))
        trainer._state = [torch.zeros(1, dtype=torch.uint8, device=trainer.device),
                          torch.empty(0, dtype=torch.int16, device=trainer.device), parameter]
        expected = b"\xa5" + struct.pack("<4f", .25, -0.0, 1.5, -3.0)
        basis = _block_weight._OwnedWeights(expected)
        # A writable private basis can be copied to MPS. Borrowing a peer's read-only slot stays CPU-only.
        self.assertFalse(trainer._can_apply_weight_buffer())
        with patch.object(torch, "frombuffer", wraps=torch.frombuffer) as frombuffer:
            trainer._load(basis)
        self.assertIs(frombuffer.call_args.args[0], basis)
        torch.mps.synchronize()
        self.assertEqual(trainer._weights(), expected)
        with torch.no_grad():
            parameter.add_(1)
        torch.mps.synchronize()
        self.assertNotEqual(trainer._weights(), expected)
        self.assertEqual(basis, expected)

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "MPS required")
    def test_mps_apply_uses_private_copy_for_borrowed_buffers_and_custom_dispatch(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class FunctionMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))

        class DispatchMode(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))

        trainer = hybrid.HybridTrainer.__new__(hybrid.HybridTrainer)
        trainer.torch, trainer.device = torch, torch.device("mps")
        parameter = torch.nn.Parameter(torch.zeros(2, device=trainer.device))
        trainer._state = [parameter]
        expected = struct.pack("<2f", -1., 3.)
        basis = _block_weight._OwnedWeights(expected)
        for data, context, custom in ((expected, nullcontext, False),
                                      (memoryview(basis).toreadonly(), nullcontext, False),
                                      (basis, FunctionMode, False), (basis, DispatchMode, False),
                                      (basis, nullcontext, True)):
            with self.subTest(buffer=type(data), context=context, custom=custom):
                if custom:
                    copy = parameter.copy_

                    def copy_and_clear(source):
                        result = copy(source)
                        source.zero_()
                        return result

                    parameter.copy_ = copy_and_clear
                with patch.object(torch, "frombuffer", wraps=torch.frombuffer) as frombuffer, context():
                    trainer._load(data)
                storage = frombuffer.call_args.args[0]
                self.assertIs(type(storage), bytearray)
                self.assertIsNot(storage, basis)
                torch.mps.synchronize()
                self.assertEqual(trainer._weights(), expected)
                self.assertEqual(basis, expected)

    def test_missing_numpy_does_not_retain_or_encode(self):
        with patch.object(wire, "_optional_numpy", return_value=None):
            sender = wire.WeightLink()
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32), patch.object(sender, "_compress", side_effect=AssertionError):
            raw = bytes(128)
            frame, payload, info = sender.prepare("0", raw, [sender.offer()], True)
        self.assertEqual((payload, info["reason"], frame["keep"]), (raw, "capability_or_size", False))
        sender.commit(frame, payload)
        self.assertIsNone(sender.offer()["predecessor"])

    def _link_pair(self):
        sender, recipient = wire.WeightLink(), wire.WeightLink()
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        return sender, recipient

    def _exchange_raw(self, phase, data, sender, recipient):
        frame, payload, info = sender.prepare(phase, data, [recipient.offer()], True)
        self.assertEqual((frame["mode"], payload), ("raw", data))
        self.assertEqual(recipient.receive(phase, frame, payload, len(data)), data)
        recipient.observed_download(len(payload), len(payload) / 2_000_000_000, phase)
        sender.commit(frame, data)
        recipient.commit(frame, data)
        return frame, info

    def test_stdlib_stream_restores_planes_across_inflate_chunks(self):
        words = wire._INFLATE_BLOCK + 11
        before = b"abcd" * words
        after = b"azcd" * (words - 1) + b"axcy"
        delta = bytes(left ^ right for left, right in zip(before, after, strict=True))
        payload = zlib.compress(b"".join(delta[plane::4] for plane in range(4)))
        frame = dict(phase="1", mode=wire._DELTA, keep=True, size=len(before),
                     base_phase="0", base=sha256(before).hexdigest(), sha256=sha256(after).hexdigest())
        with patch.object(wire, "_optional_numpy", return_value=None):
            receiver = wire.WeightLink(stdlib_weight_bytes=len(before))
        receiver.commit(dict(keep=True, phase="0", sha256=frame["base"]), before)
        native = wire._optional_weight_scatter()
        providers = (None,) if native is None else (None, native)
        for provider in providers:
            with self.subTest(native=provider is not None):
                with patch.object(wire, "_optional_weight_scatter", return_value=provider):
                    decoder = receiver.stream("1", frame, len(before))
                    self.assertIs(decoder.scatter, provider)
                    for start in range(0, len(payload), 29):
                        decoder.feed(payload[start:start + 29])
                    self.assertEqual(decoder.finish(), after)
                    with self.assertRaises(ValueError):
                        receiver.receive("1", frame, payload + b"trailing", len(before))

    def test_native_weight_scatter_checks_bounds_and_aliases_before_writing(self):
        native = wire._optional_weight_scatter()
        if native is None:
            self.skipTest("optional native weight transform unavailable")
        before = b"abcdefgh"
        output = bytearray(before)
        native(b"\x01\x02", before, output, 3)
        self.assertEqual(output, b"abceefgj")
        for delta, base, offset in (
            (b"", before, 0),
            (b"x", before, -1),
            (b"x", before, len(before)),
            (b"xx", before, len(before) - 1),
            (b"x", output, 0),
            (memoryview(output)[:1], before, 0),
        ):
            with self.subTest(offset=offset, length=len(delta)):
                with self.assertRaises(ValueError):
                    native(delta, base, output, offset)
                self.assertEqual(output, b"abceefgj")

    def _observe_writer_rate(self, sender, phase, size, rate):
        control_s = .015
        confirmed_s = size / rate + wire._PUBLICATION_RTT_MARGIN * control_s + wire._PUBLICATION_RTT_SLACK
        sender.observed_publication(phase, size, confirmed_s, control_s)

    def _begin_writer_confirmation(self):
        sender, recipient = self._link_pair()
        base = bytes(wire.MIN_WEIGHT_BYTES)
        self.assertTrue(self._exchange_raw("0", base, sender, recipient)[0]["keep"])
        frame, info = self._exchange_raw("1", base, sender, recipient)
        self.assertEqual((info["reason"], frame["keep"]), ("fast_link", False))
        self.assertTrue(sender.publication_probe_due("1", len(base)))
        self._observe_writer_rate(sender, "1", len(base), 18_000_000)
        self.assertTrue(sender.publication_probe_due("2", len(base)))

        data = base[:4096] + b"\x80\x3f" * 2048 + base[8192:]
        with patch.object(sender, "_compress", side_effect=AssertionError):
            frame, payload, info = sender.prepare("2", data, [recipient.offer()], True)
        self.assertEqual((frame["mode"], payload), ("raw", data))
        self.assertEqual(info["reason"], "publication_confirming_reference")
        self.assertIsNone(info["publication"]["writer_Bps"])
        self.assertTrue(frame["keep"])
        self.assertEqual(frame["sha256"], sha256(data).hexdigest())
        self.assertEqual(recipient.receive("2", frame, payload, len(data)), data)
        self.assertIsNone(sender.offer()["predecessor"])
        self.assertIsNone(recipient.offer()["predecessor"])
        recipient.observed_download(len(payload), len(payload) / 2_000_000_000, "2")
        for link in (sender, recipient):
            link.commit(frame, data)
            self.assertEqual(link.offer()["predecessor"], "2")
        return sender, recipient, data

    def _assert_writer_delta(self, sender, recipient, previous, data, writer_rate):
        phase = str(int(previous) + 1)
        updated = data[:8192] + b"\x00\x40" * 2048 + data[12288:]
        with patch.object(wire.time, "perf_counter", side_effect=(1.0, 1.001)):
            frame, payload, info = sender.prepare(phase, updated, [recipient.offer()], True)
        self.assertEqual((frame["mode"], frame["base_phase"]), (wire._DELTA, previous))
        self.assertEqual(frame["base"], sha256(data).hexdigest())
        self.assertLess(len(payload), len(updated))
        self.assertAlmostEqual(info["publication"]["writer_Bps"], writer_rate)
        self.assertLess(info["publication"]["effective_Bps"][0], info["publication"]["writer_Bps"])
        self.assertEqual(recipient.receive(phase, frame, payload, len(updated)), updated)
        self.assertEqual(sender.offer()["predecessor"], previous)
        self.assertEqual(recipient.offer()["predecessor"], previous)

    def test_confirmed_slow_writer_uses_reference_from_confirmation_frame(self):
        sender, recipient, data = self._begin_writer_confirmation()
        self._observe_writer_rate(sender, "2", len(data), 18_000_000)
        self.assertEqual(sender.publication_sample["sample_phases"], [1, 2])
        self._assert_writer_delta(sender, recipient, "2", data, 18_000_000)

    def test_disagreeing_slow_writer_replaces_reference_until_confirmed(self):
        sender, recipient, data = self._begin_writer_confirmation()
        self._observe_writer_rate(sender, "2", len(data), 8_000_000)
        self.assertEqual(sender.publication_sample["sample_phases"], [2])
        fresh_data = b"\x00\x80" * 2048 + data[4096:]
        with patch.object(sender, "_compress", side_effect=AssertionError):
            frame, payload, info = sender.prepare("3", fresh_data, [recipient.offer()], True)
        self.assertEqual((frame["mode"], payload), ("raw", fresh_data))
        self.assertEqual(info["reason"], "publication_confirming_reference")
        self.assertTrue(frame["keep"])
        self.assertEqual(recipient.receive("3", frame, payload, len(fresh_data)), fresh_data)
        recipient.observed_download(len(payload), len(payload) / 2_000_000_000, "3")
        for link in (sender, recipient):
            self.assertEqual(link.offer()["predecessor"], "2")
            link.commit(frame, fresh_data)
            self.assertEqual(link.offer()["predecessor"], "3")

        self._observe_writer_rate(sender, "3", len(fresh_data), 8_500_000)
        self.assertEqual(sender.publication_sample["sample_phases"], [2, 3])
        self._assert_writer_delta(sender, recipient, "3", fresh_data, 8_500_000)

    def test_unconfirmed_slow_writer_releases_reference(self):
        for measurement in ("missing", "invalid", "stale", "different_size", "fast"):
            with self.subTest(measurement=measurement):
                sender, recipient, data = self._begin_writer_confirmation()
                if measurement == "invalid":
                    sender.observed_publication("2", len(data), .015, .015)
                elif measurement == "stale":
                    self._observe_writer_rate(sender, "1", len(data), 18_000_000)
                elif measurement == "different_size":
                    self._observe_writer_rate(sender, "2", len(data) + 4, 18_000_000)
                elif measurement == "fast":
                    self._observe_writer_rate(sender, "2", len(data), 300_000_000)

                with patch.object(sender, "_compress", side_effect=AssertionError):
                    frame, payload, info = sender.prepare("3", data, [recipient.offer()], True)
                self.assertEqual((frame["mode"], payload), ("raw", data))
                self.assertEqual((info["reason"], frame["keep"]), ("fast_link", False))
                self.assertIsNone(info["publication"]["writer_Bps"])
                self.assertEqual(recipient.receive("3", frame, payload, len(data)), data)
                for link in (sender, recipient):
                    self.assertEqual(link.offer()["predecessor"], "2")
                    link.commit(frame, data)
                    self.assertIsNone(link.offer()["predecessor"])

    def test_absent_or_failed_writer_measurement_keeps_fast_receiver_path(self):
        for control_s in (None, 0.0, .015):
            with self.subTest(control_s=control_s):
                sender, recipient = self._link_pair()
                data = bytes(wire.MIN_WEIGHT_BYTES)
                self._exchange_raw("0", data, sender, recipient)
                self._exchange_raw("1", data, sender, recipient)
                if control_s is not None:
                    sender.observed_publication("1", len(data), .015, control_s)
                    self.assertIsNone(sender.publication_sample["rate_Bps"])
                else:
                    self.assertIsNone(sender.publication_sample)

                with (patch.object(sender, "_compress", side_effect=AssertionError),
                      patch.object(wire._sparse_weight_codec, "encode", side_effect=AssertionError)):
                    frame, info = self._exchange_raw("2", data, sender, recipient)
                self.assertEqual((info["reason"], frame["keep"]), ("fast_link", False))
                self.assertIsNone(info.get("publication", {}).get("writer_Bps"))


    def test_slow_receivers_require_the_same_acknowledged_reference(self):
        sender, receiver = wire.WeightLink(), wire.WeightLink()
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        base = bytes(2048)
        # Include representations of negative zero, NaN and non-floating data; verify complete bytes.
        updated = bytes.fromhex("000000800000c07f7f000080ffef0123") * 128
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32):
            first, blob, _ = sender.prepare("0", base, [receiver.offer()], True)
            self.assertEqual(first["mode"], "raw")
            self.assertEqual(receiver.receive("0", first, blob, len(blob)), base)
            self.assertIsNone(sender.offer()["predecessor"])
            for link in (sender, receiver):
                link.commit(first, blob)
            receiver.observed_download(len(blob), 1.0, "0")
            frame, payload, info = sender.prepare("1", updated, [receiver.offer()], True)
            self.assertEqual(info["reason"], "saved_time")
            self.assertEqual(receiver.receive("1", frame, payload, len(updated)), updated)
            self.assertEqual(receiver.offer()["predecessor"], "0")
            for damaged, content in ((dict(frame, base="incorrect"), payload), (dict(frame, phase="0"), payload),
                                     (dict(frame, sha256="incorrect"), payload), (frame, payload + b"unexpected")):
                with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                    receiver.receive("1", damaged, content, len(updated))

    def test_chunked_delta_is_verified_before_the_receiver_can_retain_it(self):
        sender, receiver = wire.WeightLink(), wire.WeightLink()
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        updated = bytes.fromhex("000000800000803f") * 32768
        base = bytes(len(updated))
        initial = dict(phase="0", keep=True, sha256=sha256(base).hexdigest())
        sender.commit(initial, base)
        receiver.commit(initial, base)
        frame, payload = sender._compress(updated)
        frame.update(phase="1", size=len(updated), keep=True)
        values = {}
        store = SimpleNamespace(set=values.__setitem__, get=values.__getitem__)
        with patch.object(hybrid, "_CHUNK", 512), patch.object(receiver, "receive", side_effect=AssertionError):
            buckets = hybrid._put(store, "weights", dict(weight_frame=frame), payload)
            self.assertGreater(buckets, 2)
            meta, weights, chunks = hybrid._get(store, "weights", receiver, "1", weight_size=len(updated))
            self.assertEqual((meta, weights, chunks), (dict(weight_frame=frame), updated, buckets))
            self.assertGreater(receiver.offer()["sample_bytes"], len(payload))
            self.assertGreater(receiver.offer()["decode_s"], 0)
            for bad_frame, bad_payload in ((dict(frame, sha256=initial["sha256"]), payload),
                                           (frame, payload[:-3]), (frame, payload + b"trailing")):
                hybrid._put(store, "weights", dict(weight_frame=bad_frame), bad_payload)
                with self.assertRaises(ValueError):
                    hybrid._get(store, "weights", receiver, "1", weight_size=len(updated))
        self.assertEqual(receiver.offer()["predecessor"], "0")

    def test_all_fast_recipients_suppress_encoding(self):
        sender, receiver = wire.WeightLink(), wire.WeightLink()
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        raw = bytes(1024)
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32):
            first, _, _ = sender.prepare("0", raw, [receiver.offer()], True)
            for link in (sender, receiver):
                link.commit(first, raw)
            receiver.observed_download(len(raw), .000001, "0")
            fast = receiver.offer()
            with patch.object(sender, "_compress", side_effect=AssertionError), patch.object(wire, "_digest", side_effect=AssertionError):
                for offers in ([fast], [fast, fast]):
                    frame, blob, info = sender.prepare("1", raw, offers, True)
                    self.assertEqual((info["reason"], frame["keep"], blob), ("fast_link", False, raw))
            sender.commit(frame, blob)
            self.assertIsNone(sender.offer()["predecessor"])

    def test_sparse_frames_require_all_receivers_and_an_acknowledged_reference(self):
        sender, first, second = (wire.WeightLink() for _ in range(3))
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        base = bytes(wire.MIN_WEIGHT_BYTES)
        updated = base[:4096] + b"\x80\x3f" * 2048 + base[8192:]
        initial, payload, _ = sender.prepare("0", base, [first.offer(), second.offer()], True)
        self.assertEqual(initial["mode"], "raw")
        sender.commit(initial, base)
        for receiver in (first, second):
            self.assertEqual(receiver.receive("0", initial, payload, len(base)), base)
            receiver.observed_download(len(base), len(base) / 75_000_000, "0")
            receiver.commit(initial, base)

        missing_mode = second.offer()
        missing_mode.pop("sparse_weight")
        with patch.object(wire._sparse_weight_codec, "encode", side_effect=AssertionError):
            old_frame, old_payload, _ = sender.prepare("1", updated, [first.offer(), missing_mode], True)
        self.assertEqual((old_frame["mode"], old_payload), ("raw", updated))

        with patch.object(wire.time, "perf_counter", side_effect=(1., 1.001)):
            frame, payload, _ = sender.prepare("1", updated, [first.offer(), second.offer()], True)
        self.assertEqual(frame["mode"], wire._SPARSE)
        self.assertEqual(frame["base_phase"], "0")
        self.assertLess(len(payload), 4096)
        for receiver in (first, second):
            self.assertEqual(receiver.receive("1", frame, payload, len(updated)), updated)
            for bad_frame, bad_payload in ((dict(frame, base="incorrect"), payload),
                                           (frame, payload + b"unexpected")):
                with self.assertRaises(ValueError):
                    receiver.receive("1", bad_frame, bad_payload, len(updated))
            self.assertEqual(receiver.offer()["predecessor"], "0")
            receiver.commit(frame, updated)
            self.assertEqual(receiver.offer()["predecessor"], "1")
            self.assertEqual(receiver.offer()["sparse_weight"]["raw"]["sample_phase"], 0)

    def test_shared_delta_uses_the_last_finishing_recipient(self):
        sender, slow, fast = (wire.WeightLink() for _ in range(3))
        if not sender.offer()["available"]:
            self.skipTest("optional NumPy codec unavailable")
        raw = bytes(2048)
        updated = bytes.fromhex("00000080") * (len(raw) // 4)
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32):
            frame, _, _ = sender.prepare("0", raw, [slow.offer(), fast.offer()], True)
            for link in (sender, slow, fast):
                link.commit(frame, raw)
            slow.observed_download(len(raw), 60., "0")
            fast.observed_download(len(raw), .000001, "0")
            frame, payload, info = sender.prepare("1", updated, [slow.offer(), fast.offer()], True)
            self.assertEqual(info["reason"], "saved_time")
            self.assertEqual(sender._critical_prediction["current"]["raw_host"], 0)
            for link in (slow, fast):
                self.assertEqual(link.receive("1", frame, payload, len(updated)), updated)

            costly = dict(fast.offer(), decode_s=60.)
            frame, payload, info = sender.prepare("1", updated, [slow.offer(), costly], True)
            self.assertEqual((frame["mode"], info["reason"], payload), ("raw", "previous_cost", updated))
            self.assertEqual(sender._critical_prediction["previous"]["guarded_delta_host"], 1)


class RicePublicationTests(unittest.TestCase):
    data = bytes(4096)
    phase = 12

    def setUp(self):
        if wire._optional_numpy() is None:
            self.skipTest("optional NumPy codec unavailable")
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(rice, "MIN_WEIGHT_BYTES", 32))
        patches.enter_context(patch.object(wire, "MIN_WEIGHT_BYTES", 32))

    def _link(self):
        link = rice.RiceWeightLink()
        link.commit(dict(phase=str(self.phase - 1), mode="raw", keep=True, sha256=sha256(self.data).hexdigest()),
                    self.data)
        return link

    def _offer(self, rate=64_000_000, latest=50_000_000):
        return dict(available=True, predecessor=str(self.phase - 1), rate=rate, latest_rate=latest,
                    sample_phase=self.phase - 1, sample_bytes=len(self.data),
                    sample_s=len(self.data) / latest, decode_s=0.0)

    def _observe_writer(self, link, phases=(9, 10), rate=2_800_000):
        control = .015
        confirmed = len(self.data) / rate + wire._PUBLICATION_RTT_MARGIN * control + wire._PUBLICATION_RTT_SLACK
        for phase in phases:
            link.observed_publication(str(phase), len(self.data), confirmed, control)

    def _prepare_rate(self, link, offer):
        # Observe the rate passed to the codec policy without depending on either codec's output.
        def prepare_baseline(prepared_link, phase, data, offers, has_samples):
            return {"mode": "raw"}, data, {"rate": prepared_link._rice_rate}

        with patch.object(rice.StartupWeightLink, "prepare", autospec=True, side_effect=prepare_baseline):
            _, _, info = link.prepare(str(self.phase), self.data, [offer], True)
        return info["rate"]

    def test_slow_publication_enables_rice_for_a_fast_reader(self):
        sender, recipient = self._link(), self._link()
        self._observe_writer(sender)
        self.assertAlmostEqual(sender._publication_rate(self.phase, len(self.data)), 2_800_000)
        sender._rice_baseline = self.phase - 1, len(self.data), 2048, bytes(256)
        updated = b"\x80\x3f" * 2048
        native = SimpleNamespace(encode=Mock(return_value=bytes(512)), decode=Mock(return_value=updated))

        with patch.object(rice, "_native", native), patch.object(wire.time, "perf_counter", return_value=1.0):
            frame, payload, info = sender.prepare(str(self.phase), updated, [self._offer()], True)
            self.assertEqual((frame["mode"], frame["base_phase"]), (rice.MODE, str(self.phase - 1)))
            self.assertEqual(recipient.receive(str(self.phase), frame, payload, len(updated)), updated)
        native.encode.assert_called_once_with(self.data, updated, bytes(256))
        native.decode.assert_called_once_with(self.data, payload)
        self.assertAlmostEqual(info["rice"]["rate_Bps"], 1 / (1 / 2_800_000 + 1 / 64_000_000))

    def test_rice_applies_crossover_to_the_two_legs_in_series(self):
        sender = self._link()
        self._observe_writer(sender, rate=6_000_000)
        # Both legs exceed the ceiling individually, but their effective rate does not.
        rate = self._prepare_rate(sender, self._offer(8_000_000, 7_000_000))
        self.assertIsNotNone(rate)
        self.assertAlmostEqual(rate, 1 / (1 / 6_000_000 + 1 / 8_000_000))
        self.assertIsNone(self._prepare_rate(sender, self._offer(10_000_000, 9_000_000)))

    def test_absent_unconfirmed_failed_or_expired_writer_preserves_reader_gate(self):
        for scenario in ("absent", "unconfirmed", "failed", "expired"):
            with self.subTest(scenario=scenario):
                sender = self._link()
                if scenario == "unconfirmed":
                    self._observe_writer(sender, (10,))
                elif scenario == "failed":
                    sender.observed_publication("10", len(self.data), .015, .015)
                elif scenario == "expired":
                    self._observe_writer(sender, (1, 2))
                self.assertIsNone(sender._publication_rate(self.phase, len(self.data)))
                self.assertIsNone(self._prepare_rate(sender, self._offer()))
                self.assertEqual(self._prepare_rate(sender, self._offer(3_000_000, 2_000_000)), 3_000_000)

    def test_confirmed_writer_does_not_rescue_invalid_reader_evidence(self):
        sender = self._link()
        self._observe_writer(sender)
        self.assertIsNotNone(sender._publication_rate(self.phase, len(self.data)))
        invalid = dict(available=False, predecessor="10", sample_phase=3, sample_bytes=len(self.data) + 1,
                       sample_s=0.0, rate=10**1000, latest_rate=float("inf"))
        for field, value in invalid.items():
            with self.subTest(field=field):
                self.assertIsNone(self._prepare_rate(sender, dict(self._offer(), **{field: value})))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class WeightAcknowledgementTests(unittest.TestCase):
    def run_collective(self, *, fail=False, grouped=True, retirement=False, legacy_controls=False,
                       combine_failure=False):
        store = local_test_store(timeout=4)
        slots = {i: SimpleNamespace(buf=bytearray(4096), size=4096) for i in range(4)}
        failed_deletes = []

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, local, combine):
                if phase != "init" or self.rank != 3 or not legacy_controls:
                    return super()._exchange(phase, local, combine)

                def describe():
                    header, body = local()
                    header.pop("retire_control_v1", None)
                    return header, body

                return super()._exchange(phase, describe, combine)

        class RootCleanupFailure:
            def __getattr__(self, name):
                return getattr(store, name)

            def delete_key(self, key):
                if key == "test/2/host2" and not failed_deletes:
                    failed_deletes.append(key)
                    raise OSError("root could not delete consumed gradient")
                return store.delete_key(key)

        def discover(store, prefix, rank, world, weight_bytes, grad_bytes, *, group_fallback):
            self.assertTrue(group_fallback)
            local = hybrid._HostMemory(rank, store)
            local.slots = dict(slots)
            return [[0, 1], [2, 3]], local

        def worker(rank):
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(.25)
            model.register_buffer("state", torch.arange(256, dtype=torch.float32))
            optimizer = torch.optim.SGD(model.parameters(), lr=.01) if rank == 0 else None
            trainer = Trainer(model, optimizer, store, rank=rank, world_size=4, device="cpu",
                              dynamic=False, prefix="test",
                              _cluster_nodes=(0, 0, 1, 1) if retirement else None,
                              _retire_body_owner=2 if retirement else None)
            if retirement:
                self.assertEqual(trainer._retire_body_owner, 2)
                self.assertEqual(trainer._retire_controls, not legacy_controls)
                if fail and rank == 0:
                    trainer.store = RootCleanupFailure()
            link = trainer._weight_link
            if combine_failure and rank == 0:
                trainer._observe_root_publication = True
                finish_groups = trainer._finish_groups

                def finish_or_reject(reports):
                    if len(trainer._history) == 2:
                        raise ValueError("root rejected grouped gradients")
                    return finish_groups(reports)

                trainer._finish_groups = finish_or_reject
            if rank == 2 and link is not None:
                observe = link.observed_download
                link.observed_download = lambda n, t, phase: observe(n, n / 1000, phase)
            if fail and rank == 3:
                load = trainer._load

                def load_or_reject(data):
                    if len(trainer._history) == 2:
                        raise ValueError("replica rejected weights")
                    return load(data)
                trainer._load = load_or_reject
            states = []
            for step, total in enumerate((5, 1, 0, 7)):
                try:
                    row = trainer.step(total, lambda a, b: model(torch.arange(a, b, dtype=torch.float32)[:, None]).square().mean(),
                                       microbatch_size=2)
                except RuntimeError as e:
                    self.assertTrue((fail or combine_failure) and step == 2 and trainer._failed)
                    self.assertTrue(link is None or link.offer()["predecessor"] is None)
                    return str(e)
                states.append((sha256(trainer._weights()).hexdigest(), row["loss"], row.get("weight_wire", {}).get("mode")))
            trainer.close()
            return states

        with ExitStack() as patches:
            patches.enter_context(patch.object(wire, "MIN_WEIGHT_BYTES", 128))
            patches.enter_context(patch.object(hybrid, "_MIN_WEIGHT_BYTES", 128))
            patches.enter_context(patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 32 if grouped else 4096))
            patches.enter_context(patch.object(hybrid, "_CHUNK", 128))
            patches.enter_context(patch.object(hybrid, "_discover_host_memory", discover))
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(worker, range(4)))
        self.assertEqual(store.num_keys(), 0)
        self.assertTrue(all(r == results[0] for r in results))
        if fail and retirement:
            self.assertEqual(failed_deletes, ["test/2/host2"])
        return results[0]

    def test_empty_step_and_zero_work_rank_preserve_updates(self):
        direct = self.run_collective(grouped=False)
        framed = self.run_collective()
        self.assertEqual([row[:2] for row in direct], [row[:2] for row in framed])
        self.assertEqual(framed[2][2], "raw")

    def test_replica_apply_failure_reaches_all_ranks_and_discards_predecessor(self):
        self.assertIn("replica rejected weights", self.run_collective(fail=True))

    def test_retirement_cleanup_does_not_mask_replica_apply_failure(self):
        self.assertEqual(self.run_collective(fail=True, retirement=True),
                         "rank 3 could not apply weights: replica rejected weights")

    def test_control_retirement_keeps_numeric_results_with_an_older_peer(self):
        delegated = self.run_collective(retirement=True)
        legacy = self.run_collective(retirement=True, legacy_controls=True)
        self.assertEqual(delegated, legacy)

    def test_publication_clock_preserves_original_group_reduction_failure(self):
        self.assertEqual(self.run_collective(retirement=True, combine_failure=True),
                         "ValueError: root rejected grouped gradients")


if __name__ == "__main__":
    unittest.main()
