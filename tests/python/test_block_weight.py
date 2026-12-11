"""Exact blockwise weight transport and malformed-frame checks."""

from hashlib import sha256
from random import Random
import struct
from threading import get_ident
import unittest
from unittest.mock import patch

from forest_p import _block_weight, _block_weight_link, _block_weight_policy
from forest_p._exact_portable_codec import _NativeZstd


class BlockWeightTests(unittest.TestCase):
    def setUp(self):
        self.codec = _block_weight.discover()
        if self.codec is None:
            self.skipTest("optional native word-delta transform and Zstd are unavailable")

    def test_mixed_and_fragmented_blocks(self):
        block = _block_weight.BLOCK_BYTES
        random = Random(40300)
        before = struct.pack("<4I", 0, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF) * (block // 16) + random.randbytes(1372)
        current = struct.pack("<4I", 0xFFFFFFFF, 0, 0x7FFFFFFF, 0x80000000) * (block // 16) + random.randbytes(1372)
        encoder = self.codec.encoder(before, current)
        compressed, raw = encoder.encode_block(0), encoder.encode_block(block)
        self.assertLess(len(compressed), block)
        self.assertEqual(raw, struct.pack("<I", len(current) - block) + current[block:])
        payload = compressed + raw
        decoder = self.codec.decoder(before, len(payload), sha256(current).hexdigest())
        # Split a length header, the low plane, the compressed body and the next block.
        points = (0, 1, 4, 65538, len(compressed) - 1, len(payload) - 1, len(payload))
        for start, end in zip(points, points[1:]):
            decoder.feed(memoryview(payload)[start:end])
        self.assertEqual(decoder.finish(), current)
        self.assertEqual(self.codec.encode_block(before, current, block), raw)

    def test_native_wraparound_and_buffer_alias(self):
        before = struct.pack("<4I", 0, 0xFFFFFFFF, 0xFFFFFFFF, 0)
        current = struct.pack("<4I", 0xFFFFFFFF, 0, 0x7FFFFFFF, 0x7FFFFFFF)
        planes = bytearray(16)
        self.codec._planes.word_delta_split_into(before, current, planes)
        self.assertEqual(planes, bytes([1, 2, 255, 254, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255]))
        restored = bytearray(16)
        self.codec._planes.word_delta_merge_into(before, planes, restored)
        self.assertEqual(restored, current)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.codec._planes.word_delta_merge_into(before, restored, restored)

    def test_native_sender_digest_overlap_and_thread_start_fallback(self):
        if not isinstance(self.codec._zstd, _NativeZstd):
            self.skipTest("libzstd is unavailable")
        block = _block_weight.BLOCK_BYTES
        size = block + 1372
        before = bytes(size)
        current = b"\x01\x00\x00\x00" * (size // 4)
        previous = ("0", before, sha256(before).hexdigest())
        decision = _block_weight_policy.Decision("reuse", "confirmed_cost", size, 100_000., .01)
        encoder = self.codec.encoder(before, current)
        expected = b"".join(encoder.encode_block(offset) for offset in (0, block))
        current_thread = get_ident()
        hash_threads = []

        def hash_data(data):
            hash_threads.append(get_ident())
            return sha256(data).hexdigest()

        with (patch.object(_block_weight_policy, "supported_size", return_value=True),
              patch.object(_block_weight_link, "_hash", side_effect=hash_data)):
            endpoint = _block_weight_link.Endpoint(self.codec, size, sender=True)
            threaded, _ = endpoint._encode(current, previous, decision)
            with patch.object(_block_weight_link.ThreadPoolExecutor, "submit",
                              side_effect=RuntimeError("thread start denied")):
                fallback, _ = endpoint._encode(current, previous, decision)

        self.assertEqual(len(hash_threads), 2)
        self.assertNotEqual(hash_threads[0], current_thread)
        self.assertEqual(hash_threads[1], current_thread)
        for payload, target, base in (threaded, fallback):
            self.assertEqual(b"".join(payload.chunks(b"", block)), expected)
            self.assertEqual((target, base), (sha256(current).hexdigest(), previous[2]))

    def test_native_merge_unaligned_words_and_tail(self):
        random = Random(42501)
        size = 37 * 4
        before = memoryview(random.randbytes(size + 1))[1:]
        current = memoryview(random.randbytes(size + 3))[3:]
        planes = memoryview(bytearray(size + 5))[5:]
        restored = memoryview(bytearray(size + 7))[7:]

        self.codec._planes.word_delta_split_into(before, current, planes)
        self.codec._planes.word_delta_merge_into(before, planes, restored)
        self.assertEqual(restored, current)

    def test_rejects_malformed_frames(self):
        before = bytes(8192)
        current = b"\x01\x00\x00\x00" * (len(before) // 4)
        digest = sha256(current).hexdigest()
        payload = self.codec.encode_block(before, current, 0)
        start = 4 + len(before) // 4

        with self.assertRaisesRegex(ValueError, "encoded weight length"):
            self.codec.decoder(before, _block_weight.max_wire_bytes(len(before)) + 1, digest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.codec.decoder(before, len(payload), "ab" * 31)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            self.codec.encode_block(before, current, 4)
        decoder = self.codec.decoder(before, len(payload), digest)
        decoder.feed(payload[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            decoder.finish()
        with self.assertRaisesRegex(ValueError, "declared encoded length"):
            decoder.feed(payload)

        decoder = self.codec.decoder(before, len(payload) + 1, digest)
        with self.assertRaisesRegex(ValueError, "trailing"):
            decoder.feed(payload + b"\x00")
        decoder = self.codec.decoder(before, len(payload), "0" * 64)
        decoder.feed(payload)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            decoder.finish()

        bad_dictionary = bytearray(payload)
        bad_dictionary[start + 4] |= 1
        decoder = self.codec.decoder(before, len(payload), digest)
        with self.assertRaisesRegex(ValueError, "dictionary"):
            decoder.feed(bad_dictionary)
        bad_window = bytearray(payload)
        bad_window[start + 4] &= ~0x20
        bad_window[start + 5] = 0xFF
        decoder = self.codec.decoder(before, len(payload), digest)
        with self.assertRaisesRegex(ValueError, "window"):
            decoder.feed(bad_window)
