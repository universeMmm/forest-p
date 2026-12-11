"""Check the constructor predecessor at the exact block-weight link boundary."""

from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from forest_p import _block_weight, _block_weight_link, _block_weight_policy, _weight_link


_SIZE = 32 * 1024
_BLOCK = _SIZE // 4
_RATE = 20_000.


def _encoder(before, target):
    def encode_block(offset):
        return zlib.compress(target[offset:offset + _BLOCK]).ljust(_BLOCK // 2, b"\0")

    return SimpleNamespace(encode_block=encode_block)


def _decoder(before, encoded_bytes, expected, *, owned):
    encoded = bytearray()

    def finish():
        data = b"".join(zlib.decompress(encoded[start:start + _BLOCK // 2])
                        for start in range(0, len(encoded), _BLOCK // 2))
        if len(encoded) != encoded_bytes or sha256(data).hexdigest() != expected:
            raise ValueError("Invalid exact test frame")
        return _block_weight._OwnedWeights(data)

    return SimpleNamespace(feed=encoded.extend, finish=finish)


class InitialBlockWeightTests(unittest.TestCase):
    def setUp(self):
        codec = SimpleNamespace(encoder=_encoder, decoder=_decoder)
        for patcher in (patch.object(_block_weight, "discover", return_value=codec),
                        patch.object(_block_weight, "BLOCK_BYTES", _BLOCK),
                        patch.object(_block_weight_policy, "supported_size", lambda size: size == _SIZE)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.init = b"\x01" * _SIZE

    def links(self, *, rate=_RATE, receiver_base=None):
        sender = _weight_link.WeightLink(block_weight_bytes=_SIZE, block_weight_sender=True)
        receiver = _weight_link.WeightLink(block_weight_bytes=_SIZE, block_weight_sender=False)
        self.assertTrue(sender.arm_initial(self.init))
        self.assertTrue(receiver.arm_initial(self.init if receiver_base is None else receiver_base, rate_Bps=rate))
        return sender, receiver

    def update(self, sender, receiver, phase, data, *, rate=_RATE):
        frame, payload, _ = sender.prepare(phase, data, [receiver.offer()], True)
        body = payload if type(payload) is bytes else b"".join(payload.chunks(b"", 4096))
        actual = receiver.receive(phase, frame, body, _SIZE)
        self.assertEqual(actual, data)
        receiver.observed_weight_read(phase, len(body) + 90, (len(body) + 90) / rate)
        return frame, actual

    def test_exact_phase_zero_and_provisional_expiry(self):
        sender, receiver = self.links()
        before_offer = receiver.offer()
        self.assertEqual(before_offer["predecessor"], "-1")
        self.assertEqual(before_offer["block_weight"]["initial"],
                         dict(phase=-1, base=sha256(self.init).hexdigest(), size=_SIZE, rate_Bps=_RATE))
        for step in range(8):
            with self.subTest(step=step):
                current = bytes([step + 2]) * _SIZE
                frame, actual = self.update(sender, receiver, str(step), current)
                self.assertEqual(frame["mode"], _block_weight.MODE if step < 7 else "raw")
                self.assertTrue(frame["keep"])
                self.assertEqual(frame["sha256"], sha256(current).hexdigest())
                if step < 7:
                    self.assertEqual(frame["base_phase"], str(step - 1))
                # Neither the epoch nor the current receipt can advance before ACK.
                self.assertEqual(receiver.offer()["predecessor"], str(step - 1))
                if step == 0:
                    self.assertEqual(receiver.offer(), before_offer)
                    self.assertIsNone(sender._block.policy._constructor_rate)
                sender.commit(frame, current)
                receiver.commit(frame, actual)
                after_offer = receiver.offer()
                self.assertNotIn("initial", after_offer["block_weight"])
                self.assertEqual(after_offer["block_weight"]["receipt"]["phase"], step)
                self.assertEqual(sender._block.policy._constructor_rate, _RATE if step < 7 else None)

    def test_mismatch_unsupported_rate_and_empty_step_keep_full_raw(self):
        current = b"\x02" * _SIZE
        for options, samples in (({"receiver_base": b"\x03" * _SIZE}, True),
                                  ({"rate": 1_000_000_000.}, True), ({}, False)):
            with self.subTest(options=bool(options), samples=samples):
                sender, receiver = self.links(**options)
                frame, payload, _ = sender.prepare("0", current, [receiver.offer()], samples)
                self.assertEqual(frame, dict(mode="raw", phase="0", size=_SIZE, keep=True,
                                             sha256=sha256(current).hexdigest()))
                self.assertTrue(payload is current)
                sender.commit(frame, current)
                self.assertIsNone(sender._block.policy._constructor_rate)

        sender, receiver = self.links()
        legacy = receiver.offer()
        legacy["predecessor"] = None
        legacy["block_weight"].pop("initial")
        with patch.object(_block_weight_link, "_hash", wraps=_block_weight_link._hash) as digest:
            frame, _, _ = sender.prepare("0", current, [legacy], True)
        self.assertEqual((frame["mode"], frame["keep"]), ("raw", True))
        self.assertEqual(digest.call_count, 1)
        self.assertIs(digest.call_args.args[0], current)

    def test_phase_zero_raw_requires_checksum_with_initialized_basis(self):
        _, receiver = self.links()
        current = b"\x02" * _SIZE
        frame = dict(mode="raw", phase="0", size=_SIZE, keep=True)
        with self.assertRaisesRegex(ValueError, "Missing initial weight checksum"):
            receiver.receive("0", frame, current, _SIZE)
        receiver.close()
        self.assertIsNone(receiver.offer()["predecessor"])
        self.assertNotIn("initial", receiver.offer()["block_weight"])

    def periodic_links(self, *, enabled):
        sender = _weight_link.WeightLink(block_weight_bytes=_SIZE, _defer_block_raw_refresh=enabled)
        receiver = _weight_link.WeightLink(stdlib_weight_bytes=_SIZE, block_weight_bytes=_SIZE)
        prior = _block_weight_policy.DeltaReceipt(6, _SIZE, _SIZE // 2, .8, .01, .01)
        raw = _block_weight_policy.RawReceipt(0, _SIZE, _SIZE, _SIZE / _RATE)
        sender._block.policy = sender._block.policy.observe(1, raw=raw).observe(7, delta=prior)
        sender._block.sent = (7, _block_weight.MODE, _SIZE // 2, .01)
        previous = "7", self.init, sha256(self.init).hexdigest()
        sender._previous = receiver._previous = previous
        receiver._block.receipt = dict(phase=7, mode=_block_weight.MODE, read_bytes=_SIZE // 2 + 90,
                                       download_s=.8, decode_s=.01)
        return sender, receiver

    def test_negotiated_periodic_deferral_keeps_the_acknowledged_reference(self):
        sender, receiver = self.periodic_links(enabled=True)
        current = b"\x02" * _SIZE
        frame, actual = self.update(sender, receiver, "8", current)
        self.assertEqual((frame["mode"], frame["base_phase"], frame["sha256"]),
                         (_block_weight.MODE, "7", sha256(current).hexdigest()))
        self.assertEqual(sender._block.policy._delta.phase, 6)
        self.assertEqual(receiver.offer()["predecessor"], "7")
        sender.commit(frame, current)
        receiver.commit(frame, actual)
        self.assertEqual(sender._block.policy._raw.phase, 0)
        self.assertEqual(sender._block.policy._delta.phase, 7)
        self.assertEqual(receiver.offer()["predecessor"], "8")

    def test_periodic_frame_retained_when_deferral_is_not_realized(self):
        current = b"\x02" * _SIZE
        for enabled, blocker in ((False, None), (True, "predecessor"), (True, "receipt"),
                                 (True, "empty"), (True, "encoder"), (True, "cost")):
            with self.subTest(enabled=enabled, blocker=blocker):
                sender, receiver = self.periodic_links(enabled=enabled)
                offer = receiver.offer()
                if blocker == "predecessor":
                    offer["predecessor"] = "6"
                if blocker == "receipt":
                    offer["block_weight"]["receipt"]["phase"] = 6
                backend = sender._block.backend
                encoder_failure = ValueError("test encoder failure") if blocker == "encoder" else None
                with (patch.object(_block_weight_policy, "accept_actual", return_value=False) as actual,
                      patch.object(backend, "encoder", wraps=backend.encoder, side_effect=encoder_failure) as encoder):
                    frame, body, info = sender.prepare("8", current, [offer], blocker != "empty")
                self.assertEqual(encoder.call_count, int(blocker in ("encoder", "cost")))
                self.assertEqual(actual.call_count, int(blocker == "cost"))
                self.assertEqual(info["reason"], "block_periodic_raw")
                self.assertIs(body, current)
                self.assertEqual(frame, dict(mode="raw", phase="8", size=_SIZE, keep=True,
                                             sha256=sha256(current).hexdigest()))
                decoded = receiver.receive("8", frame, body, _SIZE)
                self.assertEqual(decoded, current)
                self.assertEqual(receiver.offer()["predecessor"], "7")
                self.assertEqual(sender._block.policy._rejected_phase, -1)
                sender.commit(frame, current)
                receiver.commit(frame, decoded)
                self.assertEqual(sender._block.policy._rejected_phase, 8 if blocker in ("encoder", "cost") else -1)
                self.assertEqual(receiver.offer()["predecessor"], "8")

    def test_missing_adjacent_receipt_ends_provisional_rate(self):
        sender, receiver = self.links()
        current = b"\x02" * _SIZE
        frame, actual = self.update(sender, receiver, "0", current)
        sender.commit(frame, current)
        receiver.commit(frame, actual)
        offer = receiver.offer()
        offer["block_weight"]["receipt"] = None
        frame, _, _ = sender.prepare("1", current, [offer], True)
        self.assertEqual((frame["mode"], frame["keep"]), ("raw", True))
        self.assertEqual(sender._block.policy._constructor_rate, _RATE)
        sender.commit(frame, current)
        self.assertIsNone(sender._block.policy._constructor_rate)
