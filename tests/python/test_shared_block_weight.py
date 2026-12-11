"""Receipt and exact continuation checks for two block weight readers."""

from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from forest_p import _block_weight, _block_weight_link, _block_weight_policy, _weight_link


SIZE = 32 * 1024
STRIDE = SIZE // 4


def _encoder(before, target):
    return SimpleNamespace(encode_block=lambda offset: zlib.compress(target[offset:offset + STRIDE]).ljust(STRIDE // 2, b"\0"))


def _decoder(before, encoded_bytes, expected, *, owned):
    encoded = bytearray()

    def finish():
        data = b"".join(zlib.decompress(encoded[start:start + STRIDE // 2])
                        for start in range(0, len(encoded), STRIDE // 2))
        if len(encoded) != encoded_bytes or sha256(data).hexdigest() != expected:
            raise ValueError("Invalid exact test frame")
        return _block_weight._OwnedWeights(data)

    return SimpleNamespace(feed=encoded.extend, finish=finish)


class SharedBlockWeightTests(unittest.TestCase):
    def setUp(self):
        backend = SimpleNamespace(encoder=_encoder, decoder=_decoder)
        for patcher in (
            patch.object(_block_weight, "discover", return_value=backend),
            patch.object(_block_weight, "BLOCK_BYTES", STRIDE),
            patch.object(_block_weight_policy, "supported_size", lambda size: size == SIZE),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sender = self.link(sender=True)
        self.readers = (self.link(sender=False), self.link(sender=False))

    @staticmethod
    def link(*, sender):
        return _weight_link.WeightLink(block_weight_bytes=SIZE, block_weight_sender=sender, block_weight_readers=2)

    def update(self, phase, elapsed=(1.5, 2.0), decode=None):
        data = bytes([int(phase) + 5]) * SIZE
        offers = [reader.offer() for reader in self.readers]
        frame, payload, info = self.sender.prepare(phase, data, offers, True)
        blob = payload if type(payload) is bytes else b"".join(payload.chunks(b"", STRIDE))
        for index, (reader, previous, duration) in enumerate(zip(self.readers, offers, elapsed, strict=True)):
            restored = reader.receive(phase, frame, blob, SIZE)
            self.assertEqual(restored, data)
            reader.observed_weight_read(phase, len(blob) + 90, duration)
            if decode is not None:
                reader.observed_stream_decode(phase, frame, decode[index])
            self.assertEqual(reader.offer()[_block_weight_link.OFFER], previous[_block_weight_link.OFFER])
            reader.commit(frame, restored)
        self.sender.commit(frame, data)
        return frame, info

    def test_complete_pair_and_worst_tail_are_committed(self):
        self.assertFalse(any(link.arm_initial(b"x" * SIZE, rate_Bps=20_000)
                             for link in (self.sender, *self.readers)))
        first, _ = self.update("0", (3., 4.))
        self.assertEqual((first["mode"], first["keep"]), ("raw", True))
        for link in self.readers:
            self.assertEqual(link.offer()[_block_weight_link.OFFER]["predecessor_sha256"], first["sha256"])
        next_frame, _ = self.update("1", (1.8, 1.3), decode=(.05, .75))
        self.assertEqual(next_frame["mode"], _block_weight.MODE)
        self.assertEqual(self.sender._block.policy._raw.download_s, 4.)
        self.assertIsNone(self.sender._block.policy._delta)
        self.update("2")
        delta = self.sender._block.policy._delta
        self.assertEqual((delta.download_s, delta.decode_s), (1.3, .75))

    def test_missing_or_wrong_peer_observation_never_authors_native_block(self):
        self.update("0")
        for change, want in (({"read_bytes": SIZE - 1}, "await_reader_pair"),
                             ({"phase": 99}, "await_reader_pair"),
                             ({"mode": _weight_link._DELTA}, "await_reader_pair")):
            with self.subTest(change=change):
                offers = [link.offer() for link in self.readers]
                offer = offers[1][_block_weight_link.OFFER]
                offer["receipt"] = dict(offer["receipt"], **change)
                frame, _, info = self.sender.prepare("1", b"x" * SIZE, offers, True)
                self.assertEqual(frame["mode"], "raw")
                self.assertEqual(info[_block_weight_link.OFFER]["reason"], want)
                self.assertIsNone(self.sender._block.policy._raw)
        offers = [link.offer() for link in self.readers]
        offers[1].pop(_block_weight_link.OFFER)
        frame, _, info = self.sender.prepare("1", b"x" * SIZE, offers, True)
        self.assertEqual(frame["mode"], "raw")
        self.assertNotIn(_block_weight_link.OFFER, info)

    def test_both_digests_required_before_using_delta(self):
        self.update("0")
        for change in ({"predecessor_sha256": "e" * 64}, {"predecessor_sha256": None}):
            offers = [reader.offer() for reader in self.readers]
            offers[1][_block_weight_link.OFFER].update(change)
            data = b"x" * SIZE
            frame, _, info = self.sender.prepare("1", data, offers, True)
            self.assertEqual(frame["mode"], "raw")
            self.assertEqual(info["reason"], "block_full_reference")
            self.assertEqual(frame["sha256"], sha256(data).hexdigest())

    def test_shared_mode_has_regular_raw_refresh(self):
        self.assertTrue(not self.sender._block_only and not self.sender._block._defer_periodic_raw)
        for step in range(_block_weight_policy.RAW_REFRESH_STEPS + 1):
            frame, _ = self.update(str(step))
            expected = "raw" if step in (0, _block_weight_policy.RAW_REFRESH_STEPS) else _block_weight.MODE
            self.assertEqual(frame["mode"], expected)


if __name__ == "__main__":
    unittest.main()
