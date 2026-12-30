"""Offline adapter payload checks using the production weight policy."""
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _weight_link as wire


class AdapterEncodingTests(unittest.TestCase):
    def test_adjacent_updates_and_compact_replay(self):
        from benchmarks.compare_adapter_encodings import compare

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        # Only bound policy cost in this unit test so slow CI can exercise
        # both codecs. The standalone benchmark uses the real clock.
        with patch.object(wire, "time") as clock:
            clock.perf_counter.return_value = 1.
            report = compare(repeats=1)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(report["compact_replay_exact"])
        full, compact = (report["states"][name] for name in ("full", "compact"))
        self.assertGreaterEqual(full["raw_bytes"], wire.MIN_WEIGHT_BYTES)
        self.assertEqual(compact["raw_bytes"], (512 * 8 * 2 + 1) * 4)
        self.assertFalse(compact["numpy_delta_size_ok"])
        for state in (full, compact):
            self.assertFalse(state["native_block_size_ok"])
            self.assertNotEqual(state["before_sha256"], state["after_sha256"])
            for row in state["runs"]:
                self.assertTrue(row["exact"])
                if row["mode"] == "raw":
                    self.assertEqual(row["payload_bytes"], state["raw_bytes"])
                else:
                    self.assertLess(row["payload_bytes"], state["raw_bytes"])
        self.assertEqual([r["mode"] for r in compact["runs"]], ["raw"] * 3)
        expected = ["raw", wire._DELTA, wire._SPARSE] if report["numpy_available"] else ["raw"] * 3
        self.assertEqual([r["mode"] for r in full["runs"]], expected)

    def test_unavailable_codec_reports_raw(self):
        from benchmarks.compare_adapter_encodings import _roundtrip

        before = bytes(wire.MIN_WEIGHT_BYTES)
        after = b"\x01" + before[1:]
        with patch.object(wire, "_optional_numpy", return_value=None):
            result = _roundtrip(before, after, 1_000_000)
        self.assertEqual(result["mode"], "raw")
        self.assertEqual(result["reason"], "capability_or_size")
        self.assertEqual(result["payload_bytes"], len(after))

    def test_corrupt_decoded_update_is_rejected(self):
        from benchmarks.compare_adapter_encodings import _roundtrip

        with patch.object(wire.WeightLink, "receive", side_effect=[b"base", b"bad!"]):
            with self.assertRaisesRegex(ValueError, "round-trip mismatch"):
                _roundtrip(b"base", b"next", None)
