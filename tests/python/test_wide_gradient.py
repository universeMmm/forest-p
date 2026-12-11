"""Wide gradient wire checks with a Store double and exact payloads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from random import Random
import struct
from threading import Condition, Event
import unittest
from unittest.mock import Mock, call, patch

from forest_p import _exact_portable_codec as portable, _wide_gradient as wide
from forest_p._stream_gradient import Accumulator as StreamAccumulator
from forest_p._striped_few2 import StripedPair


_KEY = "test/3/host2"
_HEADER = {"mask": [True, True]}
_WORD = b"\x00\x00\x80\x3f"
_SIZE = (64 << 20) + len(_WORD)


class WindowsZstdDiscoveryTests(unittest.TestCase):
    def test_loads_a_native_provider_from_the_active_interpreter(self):
        library = Mock()
        with (patch.object(portable.sys, "platform", "win32"),
              patch.object(portable.sys, "prefix", r"C:\env"),
              patch.object(portable.sys, "base_prefix", r"C:\Python"),
              patch.object(portable.ct, "CDLL", side_effect=[OSError(), library]) as load):
            provider = portable._NativeZstd.discover()
        self.assertEqual(provider.name, "libzstd")
        self.assertIs(provider._compress, library.ZSTD_compress)
        self.assertEqual(load.call_args_list, [
            call(r"C:\env\Library\bin\libzstd.dll", winmode=0x0900),
            call(r"C:\env\Library\bin\zstd.dll", winmode=0x0900),
        ])

    def test_falls_back_to_base_interpreter_and_ignores_relative_prefixes(self):
        with (patch.object(portable.sys, "platform", "win32"),
              patch.object(portable.sys, "prefix", r".\untrusted"),
              patch.object(portable.sys, "base_prefix", r"C:\Python"),
              patch.object(portable.ct, "CDLL", side_effect=OSError) as load):
            self.assertIsNone(portable._NativeZstd.discover())
        self.assertEqual(load.call_args_list, [
            call(r"C:\Python\Library\bin\libzstd.dll", winmode=0x0900),
            call(r"C:\Python\Library\bin\zstd.dll", winmode=0x0900),
            call(r"C:\Python\DLLs\libzstd.dll", winmode=0x0900),
            call(r"C:\Python\DLLs\zstd.dll", winmode=0x0900),
        ])


class Store:
    def __init__(self):
        self.values = {}
        self.changed = Condition()

    def clone(self):
        reader = Store()
        reader.values, reader.changed = self.values, self.changed
        return reader

    def set(self, key, value):
        with self.changed:
            self.values[key] = value
            self.changed.notify_all()

    def get(self, key):
        with self.changed:
            if not self.changed.wait_for(lambda: key in self.values, timeout=3):
                raise TimeoutError(key)
            return self.values[key]


class Codec:
    def pack(self, block):
        # Leave the narrow tail RAW.
        return _WORD if len(block) > len(_WORD) else None

    def unpack(self, packet, size):
        return packet * (size // len(_WORD))


class Accumulator:
    words = _SIZE // len(_WORD)
    sizes = (words - 1, 1)

    def __init__(self):
        self.started = Event()
        self.digest = sha256()
        self.received = 0

    def add(self, pieces, mask, words):
        if mask != _HEADER["mask"] or words != self.words:
            raise AssertionError("Unexpected staged layout")
        for piece in pieces:
            self.started.set()
            self.digest.update(piece)
            self.received += len(piece)


class WideGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _WORD * (_SIZE // len(_WORD))
        cls.digest = sha256(cls.raw).hexdigest()

    @classmethod
    def tearDownClass(cls):
        del cls.raw

    def publish(self, store, codec=None, *, chunk=128, header=None):
        return wide.publish(store, _KEY, _HEADER if header is None else header, self.raw,
                            Codec() if codec is None else codec, phase=3, chunk_bytes=chunk)

    def receive(self, store, accumulator=None, *, chunk=128, authorized=True, phase=3,
                forbidden=()):
        cap = (_SIZE + chunk - 1) // chunk + 4
        return wide.receive(store, _KEY, store.get(_KEY), accumulator, Codec(), phase=phase,
                            raw_bytes=_SIZE, chunk_bytes=chunk, max_chunks=cap,
                            authorized=authorized, mask_size=2, forbidden_markers=forbidden)

    def test_materialized_and_streamed_round_trip(self):
        store = Store()
        publication = self.publish(store)
        left = wide.BLOCK_BYTES
        self.assertEqual(publication.seal, self.digest)
        self.assertEqual(publication.wire_bytes, 12 + 17 * (4 + len(_WORD)) + 32)
        self.assertEqual(publication.count, 3)
        self.assertGreaterEqual(publication.publish_s, publication.encode_s)
        accumulator = Accumulator()
        for target in (accumulator, None):
            with self.subTest(streamed=target is not None):
                header, data, count, decoded = self.receive(store, target)
                self.assertEqual(header, {**_HEADER, wide.MARKER: [3, _SIZE, left]})
                self.assertEqual((count, decoded.wire_bytes, decoded.seal),
                                 (publication.count, publication.wire_bytes, self.digest))
                self.assertGreater(decoded.decode_s, 0.)
                self.assertGreater(decoded.first_decoded_s, 0.)
                if target is not None:
                    self.assertEqual((data, target.received, target.digest.hexdigest()), (_SIZE, _SIZE, self.digest))
                else:
                    self.assertIs(type(data), bytearray)
                    self.assertEqual(data, self.raw)

    def test_full_block_reaches_accumulator_before_publication_finishes(self):
        accumulator = Accumulator()

        class GatedCodec(Codec):
            sequence = 0

            def pack(self, block):
                self.sequence += 1
                if self.sequence <= 2:
                    return None
                if not accumulator.started.wait(3):
                    raise AssertionError("First block was not released while publication remained active")
                return super().pack(block)

        store = Store()
        chunk = 1 << 20
        with ThreadPoolExecutor(1) as pool:
            send = pool.submit(self.publish, store, GatedCodec(), chunk=chunk)
            header, data, count, decoded = self.receive(store, accumulator, chunk=chunk)
            published = send.result(5)
        self.assertEqual((header["mask"], data, count, decoded.seal),
                         (_HEADER["mask"], _SIZE, published.count, self.digest))
        self.assertEqual(accumulator.digest.hexdigest(), self.digest)

    def test_native_block_views_preserve_wire_bytes_and_raw_tail(self):
        codec = wide.native_backend()
        if codec is None or codec.provider != "libzstd":
            self.skipTest("Native byte planes and a Zstd provider are required")

        class BytesOnlyCodec:
            pack = staticmethod(codec.pack)

        chunk = 1 << 20
        baseline, candidate = Store(), Store()
        left = self.publish(baseline, BytesOnlyCodec(), chunk=chunk)
        with patch.object(codec, "pack_wide_block", wraps=codec.pack_wide_block) as pack:
            right = self.publish(candidate, codec, chunk=chunk)
        self.assertEqual(pack.call_count, (_SIZE + wide.BLOCK_BYTES - 1) // wide.BLOCK_BYTES)
        self.assertTrue(all(arg.args[0].obj is self.raw for arg in pack.call_args_list))
        self.assertIsNone(right.error)
        self.assertEqual(candidate.values, baseline.values)
        self.assertEqual((right.seal, right.wire_bytes, right.count), (self.digest, left.wire_bytes, left.count))
        accumulator = Accumulator()
        _, body_bytes, parts, proof = wide.receive(candidate, _KEY, candidate.get(_KEY), accumulator, codec,
                                                   phase=3, raw_bytes=_SIZE, chunk_bytes=chunk, max_chunks=80,
                                                   authorized=True, mask_size=2)
        self.assertIsNotNone(proof)
        self.assertEqual((body_bytes, parts, proof.seal, accumulator.digest.hexdigest()),
                         (_SIZE, right.count, self.digest, self.digest))

    def test_uncounted_or_conflicting_frames_do_not_return_a_result(self):
        variants = (
            ("not authorized", False, 3, (), _HEADER),
            ("phase or layout", True, 4, (), _HEADER),
            ("Invalid early wide gradient envelope", True, 3, ("another_codec",), {**_HEADER, "another_codec": True}),
            ("complete FP32 mask", True, 3, (), {"mask": [True, False]}),
        )
        for error, authorized, phase, forbidden, wire_header in variants:
            with self.subTest(error=error):
                store = Store()
                publication = self.publish(store, chunk=256, header=wire_header)
                accumulator = Accumulator()
                header, data, count, decoded = self.receive(
                    store, accumulator, chunk=256, authorized=authorized, phase=phase, forbidden=forbidden)
                self.assertIn(error, header["error"])
                self.assertEqual((data, count, decoded, accumulator.received),
                                 (0, publication.count, None, 0))

    def test_native_receive_writes_into_its_accumulation_buffer(self):
        codec = wide.native_backend()
        if codec is None or codec.provider != "libzstd":
            self.skipTest("Native byte planes and libzstd are required")
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")

        words = wide.BLOCK_BYTES // len(_WORD) + 1
        raw = _WORD * words
        raw_bytes = len(raw)
        chunk = 1 << 20
        store = Store()
        local = torch.full((words,), 2., dtype=torch.float32)
        accumulator = StreamAccumulator(torch, (words - 1, 1), local, chunk)

        def receive(target):
            return wide.receive(store, _KEY, store.get(_KEY), target, codec, phase=3,
                                raw_bytes=raw_bytes, chunk_bytes=chunk, max_chunks=8,
                                authorized=True, mask_size=2)

        with patch.object(wide, "supports", side_effect=lambda size: size == raw_bytes):
            publication = wide.publish(store, _KEY, _HEADER, raw, codec, phase=3, chunk_bytes=chunk)
            self.assertIsNone(publication.error)
            with patch.object(codec, "unpack_wide_into", wraps=codec.unpack_wide_into) as unpack:
                _, body, count, decoded = receive(accumulator)
                self.assertEqual(unpack.call_count, 1)
                self.assertIs(unpack.call_args.args[1].obj, accumulator.wide_block_buffer().obj)
            self.assertEqual((body, count, decoded.seal), (raw_bytes, publication.count, publication.seal))
            self.assertTrue(torch.equal(accumulator.value, torch.full_like(local, 3.)))
            _, materialized, count, decoded = receive(None)
            self.assertEqual((materialized, count, decoded.seal), (raw, publication.count, publication.seal))

            last_body = f"{_KEY}/{publication.count - 2}"
            value = store.get(last_body)
            store.set(last_body, value[:-1] + bytes((value[-1] ^ 1,)))
            header, body, count, decoded = receive(StreamAccumulator(torch, (words - 1, 1), local, chunk))
            self.assertIn("digest mismatch", header["error"])
            self.assertEqual((body, count, decoded), (0, publication.count, None))
            self.assertTrue(torch.equal(local, torch.full_like(local, 2.)))

    def test_late_digest_and_terminal_failures_are_retired_without_a_result(self):
        for digest_failure in (False, True):
            with self.subTest(digest_failure=digest_failure):
                store = Store()
                publication = self.publish(store)
                if digest_failure:
                    part = f"{_KEY}/{publication.count - 2}"
                    previous = store.get(part)
                    store.set(part, previous[:-1] + bytes((previous[-1] ^ 1,)))
                    expected = "digest mismatch"
                else:
                    terminal = f"{_KEY}/{publication.count - 1}"
                    store.set(terminal, b"T" + struct.pack("<QQ", 1, publication.wire_bytes))
                    expected = "terminal counts"
                header, data, count, decoded = self.receive(store, Accumulator())
                self.assertIn(expected, header["error"])
                self.assertEqual((data, count, decoded), (0, publication.count, None))

    def test_ambiguous_body_set_writes_redirect_and_terminal(self):
        class LostReplyStore(Store):
            failed = False

            def set(self, key, value):
                super().set(key, value)
                if key == f"{_KEY}/0" and not self.failed:
                    self.failed = True
                    raise OSError("body stored with no reply")

        store = LostReplyStore()
        publication = self.publish(store)
        self.assertEqual(store.get(f"{_KEY}/0"), b"P")
        self.assertIn("body stored with no reply", publication.error)
        header, data, count, decoded = self.receive(store)
        self.assertIn(publication.error, header["error"])
        self.assertEqual((data, count, decoded), (b"", publication.count, None))

    def test_oversize_metadata_fails_before_the_first_set(self):
        store = Store()
        with self.assertRaisesRegex(wide.SetupError, "metadata exceeds"):
            self.publish(store, header={**_HEADER, "metadata": "x" * 128})
        self.assertEqual(store.values, {})

    def test_few2_requires_its_native_backend_before_first_set(self):
        store = Store()
        with self.assertRaisesRegex(wide.SetupError, "FEW2 requires native libzstd"):
            wide.publish(store, _KEY, _HEADER, self.raw, Codec(), phase=3, chunk_bytes=128, version=2)
        self.assertEqual(store.values, {})


class Few2WideGradientTests(unittest.TestCase):
    block_bytes = 1024
    chunk_bytes = 193

    def setUp(self):
        self.codec = wide.native_backend()
        if self.codec is None or self.codec.provider != "libzstd":
            self.skipTest("Native byte planes and libzstd are required")
        # Preserve sizeable FEZ0 records while using a small body for the error matrix.
        self.literal = Random(71832).randbytes(self.block_bytes)
        self.raw = _WORD * (self.block_bytes // len(_WORD)) + self.literal + _WORD
        self.digest = sha256(self.raw).digest()
        block_size = patch.object(wide, "BLOCK_BYTES", self.block_bytes)
        supported_size = patch.object(wide, "supports", side_effect=lambda size: size == len(self.raw))
        for patcher in (block_size, supported_size):
            patcher.start()
            self.addCleanup(patcher.stop)

    def publish(self, **options):
        store = Store()
        issued = wide.publish(store, _KEY, _HEADER, self.raw, self.codec, phase=3,
                              chunk_bytes=self.chunk_bytes, **options)
        self.assertIsNone(issued.error)
        return store, issued

    def receive(self, store, *, version=2, accumulator=None, descriptor=None, lookahead=None):
        maximum = wide._wire_bound(len(self.raw), self.chunk_bytes)
        max_chunks = (maximum + self.chunk_bytes - 1) // self.chunk_bytes + 1
        return wide.receive(store, _KEY, store.get(_KEY) if descriptor is None else descriptor, accumulator,
                            self.codec, phase=3, raw_bytes=len(self.raw), chunk_bytes=self.chunk_bytes,
                            max_chunks=max_chunks, authorized=True, mask_size=2, version=version, lookahead=lookahead)

    def test_few2_hash_overlap_preserves_fp32_sum_and_drains_a_bad_seal(self):
        import torch

        self.chunk_bytes = self.block_bytes // 4
        store, issued = self.publish(version=2)
        local = torch.ones(len(self.raw) // 4, dtype=torch.float32)
        sizes = (local.numel() - 1, 1)
        reference = StreamAccumulator(torch, sizes, local, self.chunk_bytes)
        candidate = StreamAccumulator(torch, sizes, local, self.chunk_bytes)
        _, _, _, plain = self.receive(store, accumulator=reference)
        with closing(wide.DigestLookahead()) as reader:
            _, size, count, result = self.receive(store, accumulator=candidate, lookahead=reader)
            self.assertEqual((size, count, result.seal), (len(self.raw), issued.count, plain.seal))
            self.assertTrue(torch.equal(reference.value.view(torch.uint8), candidate.value.view(torch.uint8)))

            last = f"{_KEY}/{issued.count - 2}"
            part = store.get(last)
            store.set(last, part[:-1] + bytes((part[-1] ^ 1,)))
            rejected = StreamAccumulator(torch, sizes, local, self.chunk_bytes)
            header, size, count, result = self.receive(store, accumulator=rejected, lookahead=reader)
            self.assertIn("digest mismatch", header["error"])
            self.assertEqual((size, count, result), (0, issued.count, None))

    def test_few2_stripes_preserve_serial_fp32_order_and_terminal_counts(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        store, keys = Store(), (_KEY, "test/3/host4")
        words, chunk_bytes = len(self.raw) // 4, self.block_bytes // 4
        local = torch.full((words,), 1e8, dtype=torch.float32)
        layout = (words - 1, 1)
        publications = [wide.publish(store, key, _HEADER, struct.pack("<f", value) * words, self.codec,
                                     phase=3, chunk_bytes=chunk_bytes, version=2)
                        for key, value in zip(keys, (-1e8, 1.), strict=True)]
        self.assertTrue(all(publication.error is None for publication in publications))
        descriptors = [store.get(key) for key in keys]
        options = dict(phase=3, raw_bytes=words * 4, chunk_bytes=chunk_bytes, max_chunks=32, mask_size=2)
        reference = StreamAccumulator(torch, layout, local, chunk_bytes)
        with closing(wide.DigestLookahead()) as lookahead:
            serial = [wide.receive(store, key, descriptor, reference, self.codec, version=2,
                                   authorized=True, lookahead=lookahead, **options)
                      for key, descriptor in zip(keys, descriptors, strict=True)]

        target = StreamAccumulator(torch, layout, local, chunk_bytes)
        with closing(StripedPair(store)) as reader:
            with patch.object(target, "add_wide_block", wraps=target.add_wide_block) as add:
                striped = reader.receive(keys, descriptors, target, self.codec, **options)
            offsets = [offset // 4 for offset in range(0, options["raw_bytes"], self.block_bytes) for _ in keys]
            self.assertEqual([entry.args[0] for entry in add.call_args_list], offsets)
            # Each word must evaluate (1e8 - 1e8) + 1 as FP32. Reversing the lanes gives zero.
            self.assertTrue(torch.equal(target.value.view(torch.uint8), reference.value.view(torch.uint8)))
            self.assertTrue(torch.equal(target.value, torch.ones_like(local)))
            for actual, expected, sent in zip(striped, serial, publications, strict=True):
                self.assertEqual(actual[:3], expected[:3])
                self.assertEqual((actual[2], actual[3].wire_bytes, actual[3].seal),
                                 (sent.count, sent.wire_bytes, sent.seal))
                self.assertEqual((actual[3].wire_bytes, actual[3].seal), (expected[3].wire_bytes, expected[3].seal))

            terminal_key = f"{keys[1]}/{publications[1].count - 1}"
            terminal = store.get(terminal_key)
            store.set(terminal_key, terminal[:-1] + bytes((terminal[-1] ^ 1,)))
            first, damaged = reader.receive(keys, descriptors, StreamAccumulator(torch, layout, local, chunk_bytes),
                                            self.codec, **options)
            self.assertEqual(first[3].seal, publications[0].seal)
            self.assertIn("terminal counts", damaged[0]["error"])
            self.assertEqual(damaged[1:], (0, publications[1].count, None))

    def inspect_body(self, store, issued):
        parts = [store.get(f"{_KEY}/{index}") for index in range(issued.count)]
        self.assertTrue(all(type(part) is bytes and part.startswith(b"B") for part in parts[:-1]))
        self.assertEqual(parts[-1], b"T" + struct.pack("<QQ", issued.count - 1, issued.wire_bytes))
        body = b"".join(part[1:] for part in parts[:-1])
        self.assertEqual(len(body), issued.wire_bytes)
        offset = wide._FRAME.size
        lengths, records, positions = [], [], []
        for raw_size in (self.block_bytes, self.block_bytes, len(_WORD)):
            encoded_size, = wide._LENGTH.unpack_from(body, offset)
            offset += wide._LENGTH.size
            actual_size = encoded_size or raw_size
            lengths.append(encoded_size)
            records.append(body[offset:offset + actual_size])
            positions.append(offset)
            offset += actual_size
        self.assertEqual(body[offset:], self.digest)
        return body[:wide._FRAME.size], lengths, records, positions, offset

    def replace_body_byte(self, source, offset, replacement=None):
        store = Store()
        store.values.update(source.values)
        index, position = divmod(offset, self.chunk_bytes)
        key = f"{_KEY}/{index}"
        part = bytearray(store.values[key])
        part[position + 1] = part[position + 1] ^ 1 if replacement is None else replacement
        store.values[key] = bytes(part)
        return store

    def assert_rejected(self, store, issued, message, **options):
        header, body, count, decoded = self.receive(store, **options)
        self.assertIn(message, header["error"])
        self.assertEqual((body, count, decoded), (b"", issued.count, None))

    def test_default_few1_and_few2_use_exactly_the_same_block_geometry(self):
        default, v1 = self.publish()
        explicit, explicit_v1 = self.publish(version=1)
        changed, v2 = self.publish(version=2)
        self.assertEqual(default.values, explicit.values)
        self.assertEqual((v1.count, v1.wire_bytes, v1.seal),
                         (explicit_v1.count, explicit_v1.wire_bytes, explicit_v1.seal))
        self.assertEqual((v1.count, v1.wire_bytes, v1.seal), (v2.count, v2.wire_bytes, v2.seal))
        self.assertEqual(v2.seal, self.digest.hex())
        old_head, old_lengths, old, _, _ = self.inspect_body(default, v1)
        new_head, new_lengths, new, _, _ = self.inspect_body(changed, v2)
        self.assertEqual(wide._FRAME.unpack(old_head), (b"FEW1", len(self.raw), self.block_bytes))
        self.assertEqual(wide._FRAME.unpack(new_head), (b"FEW2", len(self.raw), self.block_bytes))
        self.assertEqual(old_lengths, new_lengths)
        self.assertGreater(new_lengths[0], 0)
        self.assertEqual(new_lengths[1:], [0, 0])
        old_fields, new_fields = portable._HEADER.unpack_from(old[0]), portable._HEADER.unpack_from(new[0])
        self.assertEqual(old_fields[2], sha256(self.raw[:self.block_bytes]).digest())
        self.assertEqual(new_fields[2], bytes(32))
        self.assertEqual(old_fields[:2] + old_fields[3:], new_fields[:2] + new_fields[3:])
        self.assertEqual(old[0][portable._HEADER.size:], new[0][portable._HEADER.size:])
        self.assertEqual(old[1:], new[1:])
        self.assertEqual(new[1:], [self.literal, _WORD])
        for version, marker, store, issued in ((1, wide.MARKER, default, v1), (2, wide.MARKER_V2, changed, v2)):
            with self.subTest(version=version):
                header, decoded, count, proof = self.receive(store, version=version)
                self.assertEqual(header, {**_HEADER, marker: [3, len(self.raw), self.block_bytes]})
                self.assertEqual((decoded, count, proof.seal), (self.raw, issued.count, self.digest.hex()))
                self.assertEqual(proof.wire_bytes, issued.wire_bytes)

    def test_few2_rejects_corrupt_packed_literal_tail_and_terminal_bytes(self):
        store, issued = self.publish(version=2)
        _, _, _, positions, seal_offset = self.inspect_body(store, issued)
        for offset in (positions[0] + portable._HEADER.size, positions[1], positions[2], seal_offset):
            with self.subTest(offset=offset):
                self.assert_rejected(self.replace_body_byte(store, offset), issued, "Wide gradient digest mismatch")
        reserved_offset = positions[0] + struct.calcsize("<4sI")
        self.assert_rejected(self.replace_body_byte(store, reserved_offset), issued, "Invalid FEW2 reserved block digest")

    def test_cross_version_markers_or_frame_magic_are_rejected_and_drained(self):
        old, v1 = self.publish()
        new, v2 = self.publish(version=2)
        self.assert_rejected(old, v1, "phase or layout", version=2)
        self.assert_rejected(new, v2, "phase or layout", version=1)
        self.assert_rejected(self.replace_body_byte(new, 3, ord("1")), v2, "frame header disagrees")
        self.assert_rejected(self.replace_body_byte(old, 3, ord("2")), v1, "frame header disagrees", version=1)
        conflicting = {**_HEADER, wide.MARKER: [3, len(self.raw), self.block_bytes],
                       wide.MARKER_V2: [3, len(self.raw), self.block_bytes]}
        metadata = json.dumps(conflicting, separators=(",", ":")).encode()
        descriptor = wide.DESCRIPTOR_MARKER + wide._LENGTH.pack(len(metadata)) + metadata
        self.assert_rejected(new, v2, "phase or layout", descriptor=descriptor)

    def test_few2_streaming_corruption_does_not_return_staged_gradients(self):
        class Sink:
            def __init__(self, size):
                self.words = size // 4
                self.sizes = (self.words - 1, 1)
                self.digest = sha256()

            def add(self, pieces, mask, words):
                assert mask == _HEADER["mask"] and words == self.words
                for piece in pieces:
                    self.digest.update(piece)

        store, issued = self.publish(version=2)
        sink = Sink(len(self.raw))
        _, body, count, proof = self.receive(store, accumulator=sink)
        self.assertEqual((body, count, proof.seal, sink.digest.digest()),
                         (len(self.raw), issued.count, self.digest.hex(), self.digest))
        _, _, _, _, seal_offset = self.inspect_body(store, issued)
        damaged = self.replace_body_byte(store, seal_offset)
        header, body, count, proof = self.receive(damaged, accumulator=Sink(len(self.raw)))
        self.assertIn("Wide gradient digest mismatch", header["error"])
        self.assertEqual((body, count, proof), (0, issued.count, None))

    def test_few2_native_streaming_uses_direct_or_bounded_scratch_storage(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        gradient = torch.frombuffer(bytearray(self.raw), dtype=torch.float32)
        local = torch.full_like(gradient, 2.)
        expected = local + gradient
        for chunk_bytes in (self.chunk_bytes, self.block_bytes // 4):
            with self.subTest(chunk_bytes=chunk_bytes), patch.object(self, "chunk_bytes", chunk_bytes):
                store, issued = self.publish(version=2)
                target = StreamAccumulator(torch, (gradient.numel() - 1, 1), local, chunk_bytes)
                with patch.object(self.codec, "unpack_wide_v2_into", wraps=self.codec.unpack_wide_v2_into) as unpack:
                    _, body, count, proof = self.receive(store, accumulator=target)
                unpack.assert_called_once()
                self.assertEqual((body, count, proof.seal), (len(self.raw), issued.count, self.digest.hex()))
                output = unpack.call_args.args[1]
                self.assertEqual(len(output), self.block_bytes)
                self.assertEqual(output.obj is target.wide_block_buffer().obj, chunk_bytes * 4 >= self.block_bytes)
                torch.testing.assert_close(target.value, expected, rtol=0, atol=0, equal_nan=True)
