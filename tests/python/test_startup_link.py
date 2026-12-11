"""Constructor weight negotiation, exact frames, and the first raw deadline."""

from hashlib import sha256
import struct
import unittest
from unittest.mock import patch
import zlib

from forest_p import _startup_link as startup, _weight_link as wire


class StartupWeightLinkTests(unittest.TestCase):
    def _codec(self):
        try:
            from forest_p import _cold_constructor_codec
        except ImportError:
            self.skipTest("optional NumPy codec unavailable")
        return _cold_constructor_codec

    def _link(self, data, rate=None):
        sample = startup.ConstructorSample()
        if rate is not None:
            sample.observed_download(len(data) + 80, (len(data) + 80) / rate, "init")
        link = startup.StartupWeightLink()
        with patch.object(startup, "MIN_WEIGHT_BYTES", 32):
            link.arm(data, sample)
        return link

    def test_constructor_sample_is_bounded_and_separate_from_warm_rates(self):
        sample = startup.ConstructorSample()
        for count, seconds, phase in ((1, 0.25, "0"), (True, 0.25, "init"),
                                      (startup.LIMIT + 65_537, 0.25, "init"), (32, float("nan"), "init"),
                                      (32, float("inf"), "init"), (32, "0.25", "init"), (32, True, "init")):
            sample.observed_download(count, seconds, phase)
        self.assertEqual((sample.bytes, sample.seconds), (0, 0.0))
        sample.observed_download(1024, 0.25, "init")
        self.assertEqual((sample.bytes, sample.seconds), (1024, 0.25))

        with patch.object(wire, "_optional_numpy", return_value=None):
            link = startup.StartupWeightLink()
        link.arm(bytes(wire.MIN_WEIGHT_BYTES), sample)
        self.assertNotIn("cold_constructor", link.offer())
        self.assertIsNone(link.offer()["rate"])
        self.assertIsNone(link.offer()["predecessor"])

    def test_fast_or_unconfirmed_receiver_bypasses_encoding(self):
        codec = self._codec()
        initial, update = bytes(4096), b"\x01" * 4096
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32):
            for case in ("fast", "legacy", "missing_rate", "wrong_base", "wrong_version", "wrong_size", "malformed"):
                with self.subTest(case=case):
                    sender = self._link(initial)
                    slow = self._link(initial, 1_000_000).offer()
                    offer = self._link(initial, 100_000_000 if case == "fast" else 1_000_000).offer()
                    witness = offer["cold_constructor"]
                    if case == "legacy":
                        del offer["cold_constructor"]
                    elif case == "missing_rate":
                        witness["seconds"] = 0.0
                    elif case == "wrong_base":
                        witness["base"] = "0" * 64
                    elif case == "wrong_version":
                        witness["protocol"] = True
                    elif case == "wrong_size":
                        witness["size"] += 4
                    elif case == "malformed":
                        offer = None
                    with patch.object(codec, "encode", side_effect=AssertionError("unexpected encode")):
                        frame, body, info = sender.prepare("0", update, [slow, offer], True)
                    self.assertEqual((frame["mode"], body, info["cold_constructor"]["reason"]),
                                     ("raw", update, "fast_or_unknown"))
                    self.assertIsNone(sender._first_raw_deadline)
                    sender.commit(frame, update)
                    self.assertNotIn("cold_constructor", sender.offer())

    def test_encoder_failure_and_empty_p0_keep_the_raw_path(self):
        codec = self._codec()
        data = bytes(4096)
        with patch.object(wire, "MIN_WEIGHT_BYTES", 32):
            recipient = self._link(data, 1_000_000)
            for has_samples, expected in ((True, "encoder_fallback"), (False, "empty_update")):
                with self.subTest(has_samples=has_samples):
                    sender = self._link(data)
                    with patch.object(codec, "encode", side_effect=ValueError) as encode:
                        frame, payload, info = sender.prepare("0", data, [recipient.offer()], has_samples)
                    self.assertEqual(encode.call_count, int(has_samples))
                    self.assertEqual((frame["mode"], payload, info["cold_constructor"]["reason"]),
                                     ("raw", data, expected))
                    sender.commit(frame, data)
                    self.assertNotIn("cold_constructor", sender.offer())

    def test_small_savings_do_not_justify_the_cold_frame(self):
        codec = self._codec()
        data = bytes(4096)
        sender, recipient = self._link(data), self._link(data, 1_000_000)
        with (patch.object(wire, "MIN_WEIGHT_BYTES", 32),
              patch.object(codec, "encode", return_value=({}, data[:-513])),
              patch.object(startup.time, "perf_counter", side_effect=(1.0, 1.001, 1.001))):
            frame, payload, info = sender.prepare("0", data, [recipient.offer()], True)
        self.assertEqual((frame["mode"], payload, info["cold_constructor"]["reason"]),
                         ("raw", data, "insufficient_saving"))

    def test_acknowledged_p0_target_replaces_the_constructor_without_synthetic_raw(self):
        self._codec()
        initial = bytes(4096)
        update = struct.pack("<I", 0x399D4952) * (len(initial) // 4)
        sender, recipient = self._link(initial), self._link(initial, 100_000)
        another = self._link(initial, 200_000)
        with patch.object(startup.time, "perf_counter", side_effect=(1.0, 1.0001)):
            frame, payload, info = sender.prepare("0", update, [recipient.offer(), another.offer()], True)
        self.assertEqual((frame["mode"], frame["base_phase"], info["reason"]),
                         (startup.MODE, "-1", "constructor_predicted"))
        self.assertEqual((frame["base"], frame["sha256"]),
                         (sha256(initial).hexdigest(), sha256(update).hexdigest()))
        for link in (sender, recipient, another):
            self.assertIsNone(link.offer()["predecessor"])
            self.assertIsNone(link._first_raw_deadline)
            self.assertEqual(link.receive("0", frame, payload, len(update)), update)
            link.commit(frame, update)
            self.assertEqual(link.offer()["predecessor"], "0")
            self.assertEqual(link._first_raw_deadline, wire._REPROBE_STEPS)
            self.assertIsNone(link._last_raw)
            self.assertIsNone(link.offer()["sparse_weight"]["raw"])
            self.assertEqual(link.offer()["decode_s"], 0.0)
            self.assertNotIn("cold_constructor", link.offer())

    def test_raw_deadline_uses_the_native_path_and_clears_on_raw_commit(self):
        data = bytes(2048)
        digest = sha256(data).hexdigest()
        for early_raw, phases in ((None, [8, 16]), (3, [3, 11])):
            with self.subTest(early_raw=early_raw), patch.object(wire, "MIN_WEIGHT_BYTES", 32):
                with patch.object(wire, "_optional_numpy", return_value=object()):
                    link = startup.StartupWeightLink()
                p0 = dict(phase="0", size=len(data), mode=startup.MODE, keep=True, sha256=digest)
                link.commit(p0, data)
                raw_phases = []
                for phase in range(1, 18):
                    prior = dict(available=True, predecessor=str(phase - 1), rate=10000.0, latest_rate=10000.0,
                                 sample_bytes=1000, sample_phase=phase - 1, sample_s=0.1, decode_s=0.0001)
                    delta = dict(mode=wire._DELTA, base_phase=str(phase - 1), base=digest, sha256=digest)
                    with (patch.object(link, "_compress", return_value=(delta, bytes(400))),
                          patch.object(wire.time, "perf_counter", side_effect=(1.0, 1.001))):
                        frame, payload, info = link.prepare(str(phase), data, [prior, prior], phase != early_raw)
                    if frame["mode"] == "raw":
                        raw_phases.append(phase)
                        self.assertEqual(info["reason"], "empty_update" if phase == early_raw else "periodic_full")
                        self.assertEqual(payload, data)
                    link.observed_download(len(payload) + 150, 0.1, str(phase))
                    link.commit(frame, data)
                    if frame["mode"] == "raw":
                        self.assertIsNone(link._first_raw_deadline)
                        self.assertEqual(link.offer()["sparse_weight"]["raw"]["sample_phase"], phase)
                self.assertEqual(raw_phases, phases)

    def test_prediction_rounds_both_signs_and_carry_to_nearest_even(self):
        codec = self._codec()
        np = codec.np
        candidates = [0, 1, -1]
        for bit in (24, 32, 50):
            spacing = 1 << (bit - 23)
            halfway = spacing // 2
            for offset in (halfway - 1, halfway, halfway + 1, spacing + halfway):
                value = (1 << bit) + offset
                candidates.extend((value, -value))
            value = (1 << (bit + 1)) - halfway
            candidates.extend((value, -value))
        integers = np.array(candidates, dtype=np.int64)
        units = np.resize(np.array([99, 115], dtype=np.int64), integers.shape)
        expected = np.ldexp(integers.astype(np.float64), units - 150).astype("<f4").view(codec.WORD)
        np.testing.assert_array_equal(codec._float_word(integers, units), expected)

    def test_exact_codec_rejects_bad_digests_and_corrupted_frames(self):
        codec = self._codec()
        source_pattern = struct.pack("<IIII", 0x3F800000, 0x80000000, 0x7FC00001, 0xC0800000)
        target_pattern = struct.pack("<IIII", 0x3F7FFFCE, 0, 0x7FC00012, 0xC0800002)
        initial = source_pattern * 16_385 + source_pattern[:12]
        target = target_pattern * 16_385 + target_pattern[:12]
        digest = sha256(initial).hexdigest()
        frame, payload = codec.encode(initial, target, digest)
        restored = codec.decode(initial, frame, payload, expected_size=len(target), base_sha256=digest)
        self.assertEqual(restored, target)
        flags = bytearray(zlib.decompress(payload))
        flags[0] |= 3
        for wrong, content in ((dict(frame, base="0" * 64), payload),
                               (dict(frame, sha256="0" * 64), payload),
                               (dict(frame, phase="1"), payload), (dict(frame, size=len(target) - 4), payload),
                               (frame, payload[:-1]), (frame, payload + b"trailing"), (frame, zlib.compress(flags))):
            with self.subTest(frame=wrong), self.assertRaises(ValueError):
                codec.decode(initial, wrong, content, expected_size=len(target), base_sha256=digest)
        with self.assertRaises(ValueError):
            codec.decode(bytes(len(initial)), frame, payload, expected_size=len(target), base_sha256=digest)
        with self.assertRaisesRegex(ValueError, "confirmed constructor"):
            startup.StartupWeightLink().receive("0", frame, payload, len(target))


if __name__ == "__main__":
    unittest.main()
