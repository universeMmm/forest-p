"""Exercise the bounded block-weight lookahead through the existing Store reader."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import struct
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from forest_p import _block_weight, _block_weight_link, _block_weight_policy, _group_weight_prefetch
from forest_p import _weight_link, hybrid
from forest_p._group_weight_prefetch import GroupWeightPrefetch


_CHUNK = 512
_BLOCK = 1024
_WINDOW = 8
_SIZE = 25 * _BLOCK


class FixturePlanes:
    @staticmethod
    def word_delta_merge_into(before, planes, out):
        # The fixture encodes small positive word deltas, so its high planes are all zero.
        for index, low in enumerate(planes[:len(before) // 4]):
            offset = index * 4
            word, = struct.unpack_from("<I", before, offset)
            struct.pack_into("<I", out, offset, word + low // 2)


class FixtureZstd:
    @staticmethod
    def decompress_into(packet, offset, output):
        if packet[offset:] != _block_weight._ZSTD_MAGIC + b"\x20\x00":
            raise ValueError("Corrupt fixture block")
        output[:] = bytes(len(output))


class Store:
    def __init__(self):
        self.values = {}
        self.primary = []
        self.ahead = []
        self.primary_thread = None
        self.read_ahead = self._read_ahead
        self.read_primary_batch = self._read_primary_batch

    def set(self, key, data):
        self.values[key] = data

    def get(self, key):
        if get_ident() != self.primary_thread:
            return self.read_ahead([key])[0]
        self.primary.append((key,))
        return self.values[key]

    def multi_get(self, keys):
        if get_ident() != self.primary_thread:
            return self.read_ahead(keys)
        return self.read_primary_batch(keys)

    def _read_primary_batch(self, keys):
        self.primary.append(tuple(keys))
        return [self.values[key] for key in keys]

    def _read_ahead(self, keys):
        self.ahead.append(tuple(keys))
        return [self.values[key] for key in keys]

    def clone(self):
        raise AssertionError("The asynchronous reader should reuse this Store connection")


class BlockWeightPrefetchTests(unittest.TestCase):
    def setUp(self):
        patch_chunk = patch.object(hybrid, "_CHUNK", _CHUNK)
        patch_block = patch.object(_block_weight, "BLOCK_BYTES", _BLOCK)
        patch_size = patch.object(_block_weight_policy, "supported_size", return_value=True)
        codec = _block_weight._Codec(FixturePlanes(), FixtureZstd())
        patch_codec = patch.object(_block_weight, "discover", return_value=codec)
        for setting in (patch_chunk, patch_block, patch_size, patch_codec):
            setting.start()
            self.addCleanup(setting.stop)
        self.store = Store()
        self.prefetch = GroupWeightPrefetch(self.store)
        self.addCleanup(self.prefetch.close)
        self.before = struct.pack("<I", 0x3F800000) * (_SIZE // 4)

    def new_receiver(self):
        link = _weight_link.WeightLink(block_weight_bytes=_SIZE, block_weight_sender=False)
        link.commit(dict(phase="0", mode="raw", keep=True, sha256=sha256(self.before).hexdigest()), self.before)
        return link

    def publish(self, phase, before):
        current, pieces = bytearray(_SIZE), []
        for offset in range(0, _SIZE, _BLOCK):
            deltas = bytes(((index + offset // _BLOCK + phase) % 19) * 2 for index in range(_BLOCK // 4))
            for index, low in enumerate(deltas):
                word_offset = offset + index * 4
                word, = struct.unpack_from("<I", before, word_offset)
                struct.pack_into("<I", current, word_offset, word + low // 2)
            compressed = deltas + _block_weight._ZSTD_MAGIC + b"\x20\x00"
            pieces.append(struct.pack("<I", len(compressed)) + compressed)
        payload = _block_weight_link.BlockPayload(pieces)
        phase = str(phase)
        frame = dict(mode=_block_weight.MODE, phase=phase, size=_SIZE, keep=True, base_phase=str(int(phase) - 1),
                     base=sha256(before).hexdigest(), sha256=sha256(current).hexdigest(), encoded_bytes=len(payload))
        key = f"train/{phase}/result"
        count = hybrid._put(self.store, key, {"weight_frame": frame}, payload)
        self.assertGreater(count, 9)
        return key, frame, bytes(current), count

    def receive(self, key, link, phase, *, prefetch=True):
        self.store.primary_thread = get_ident()
        lookahead = dict(weight_window_chunks=_WINDOW, weight_prefetch=self.prefetch) if prefetch else {}
        return hybrid._get(self.store, key, link, str(phase), weight_size=_SIZE, batch_weight_chunks=True,
                           **lookahead)

    def verify_receipt(self, link, phase, key, count):
        receipt = link.offer()[_block_weight_link.OFFER]["receipt"]
        self.assertEqual((receipt["mode"], receipt["phase"]), (_block_weight.MODE, phase))
        self.assertEqual(receipt["read_bytes"], sum(len(self.store.values[f"{key}/{i}"]) for i in range(count)))
        self.assertGreater(receipt["download_s"], 0)
        self.assertGreater(receipt["decode_s"], 0)

    def test_exact_frames_and_observations_survive_reusing_one_reader(self):
        sync, ahead = self.new_receiver(), self.new_receiver()
        before, prefetched = self.before, Event()
        original_stream = ahead.stream

        def watch_get(keys):
            values = self.store._read_ahead(keys)
            prefetched.set()
            return values

        def watch_stream(*args):
            decoder = original_stream(*args)

            def feed(piece):
                self.assertTrue(prefetched.wait(2), "No body read began while the decoder could consume the first chunk")
                decoder.feed(piece)

            return SimpleNamespace(feed=feed, finish=decoder.finish)

        self.store.read_ahead = watch_get
        executor = None
        for phase in (1, 2):
            key, frame, current, count = self.publish(phase, before)
            expected = self.receive(key, sync, phase, prefetch=False)
            self.assertEqual((expected[0]["weight_frame"], expected[1], expected[2]), (frame, current, count))
            self.store.primary.clear()
            self.store.ahead.clear()
            prefetched.clear()
            with patch.object(ahead, "stream", side_effect=watch_stream):
                actual = self.receive(key, ahead, phase)
            self.assertEqual(actual, expected)
            self.assertIs(type(actual[1]), _block_weight._OwnedWeights)
            self.assertEqual(ahead.offer()["predecessor"], str(phase - 1))
            self.assertIsNotNone(self.prefetch.executor)
            if executor is None:
                executor = self.prefetch.executor
            self.assertIs(self.prefetch.executor, executor)
            self.assertIs(self.prefetch.store, self.store)
            self.assertIsNone(self.prefetch.pending)
            self.assertEqual(self.store.primary, [(key,), (f"{key}/0",)])
            self.assertEqual(self.store.ahead, [
                tuple(f"{key}/{i}" for i in range(start, min(start + _WINDOW, count)))
                for start in range(1, count, _WINDOW)
            ])
            fetched = [k for group in (*self.store.primary, *self.store.ahead) for k in group]
            self.assertCountEqual(fetched, [key, *(f"{key}/{i}" for i in range(count))])
            ahead.commit(frame, actual[1])
            sync.commit(frame, expected[1])
            self.verify_receipt(ahead, phase, key, count)
            self.verify_receipt(sync, phase, key, count)
            before = current
        self.prefetch.close()
        self.assertIsNone(self.prefetch.executor)

    def test_malformed_header_does_not_start_the_optional_reader(self):
        key, frame, _, count = self.publish(1, self.before)
        link = self.new_receiver()
        self.store.values[key] = b"C" + struct.pack("<Q", count + 1)
        with self.assertRaisesRegex(ValueError, "Invalid multipart block weight chunk count"):
            self.receive(key, link, 1)
        self.assertEqual(self.store.primary, [(key,), (f"{key}/0",)])
        self.store.values[key] = b"C" + struct.pack("<Q", count)
        chunk_key = f"{key}/0"
        body = self.store.values[chunk_key]
        self.store.values[chunk_key] = body.replace(frame["base"].encode(), b"0" * 64)
        with self.assertRaisesRegex(ValueError, "acknowledged predecessor mismatch"):
            self.receive(key, link, 1)
        self.assertIsNone(self.prefetch.executor)
        self.assertEqual(self.store.ahead, [])
        self.assertIsNone(self.prefetch.pending)
        self.assertEqual(link.offer()["predecessor"], "0")

    def test_bad_checksum_preserves_prefetched_weight_predecessor(self):
        link = self.new_receiver()
        key, frame, current, _ = self.publish(1, self.before)
        _, owned, _ = self.receive(key, link, 1)
        self.assertEqual(owned, current)
        link.commit(frame, owned)
        previous = link._previous
        receipt = link.offer()[_block_weight_link.OFFER]["receipt"]

        key, frame, _, count = self.publish(2, current)
        first_key = f"{key}/0"
        original = self.store.values[first_key]
        self.store.values[first_key] = original.replace(frame["sha256"].encode(), b"0" * 64, 1)
        self.assertNotEqual(self.store.values[first_key], original)
        self.store.ahead.clear()
        with self.assertRaisesRegex(ValueError, "Reconstructed weight digest mismatch"):
            self.receive(key, link, 2)
        self.assertEqual([part for window in self.store.ahead for part in window],
                         [f"{key}/{index}" for index in range(1, count)])
        self.assertIsNone(self.prefetch.pending)
        self.assertIs(link._previous, previous)
        self.assertIs(link._previous[1], owned)
        self.assertEqual(link.offer()[_block_weight_link.OFFER]["receipt"], receipt)

    def test_raw_frame_uses_configured_synchronous_chunk_windows(self):
        key, link = "train/1/result", self.new_receiver()
        frame = dict(mode="raw", phase="1", size=_SIZE, keep=True, sha256=sha256(self.before).hexdigest())
        count = hybrid._put(self.store, key, {"weight_frame": frame}, self.before)
        self.assertGreater(count, 1)
        self.assertEqual(self.receive(key, self.new_receiver(), 1, prefetch=False),
                         ({"weight_frame": frame}, self.before, count))
        self.assertEqual(max(map(len, self.store.primary)), 4)
        self.store.primary.clear()
        header, weights, chunks = self.receive(key, link, 1)
        self.assertEqual((header, weights, chunks), ({"weight_frame": frame}, self.before, count))
        self.assertIs(type(weights), _block_weight._OwnedWeights)
        self.assertEqual(max(map(len, self.store.primary)), _WINDOW)
        self.assertEqual([part for window in self.store.primary for part in window],
                         [key, *(f"{key}/{index}" for index in range(count))])
        self.assertEqual(self.store.ahead, [])
        self.assertIsNone(self.prefetch.executor)
        self.assertIsNone(self.prefetch.pending)
        self.assertEqual(link.offer()["predecessor"], "0")
        link.commit(frame, weights)
        self.assertIs(link._previous[1], weights)
        self.assertEqual(link.offer()[_block_weight_link.OFFER]["receipt"]["mode"], "raw")
        next_key, next_frame, current, next_count = self.publish(2, self.before)
        self.assertEqual(self.receive(next_key, link, 2), ({"weight_frame": next_frame}, current, next_count))

    def test_raw_window_falls_back_when_batch_reads_are_unavailable(self):
        key = "train/1/result"
        frame = dict(mode="raw", phase="1", size=_SIZE, keep=True, sha256=sha256(self.before).hexdigest())
        count = hybrid._put(self.store, key, {"weight_frame": frame}, self.before)
        self.store.primary_thread = get_ident()
        self.store.read_primary_batch = Mock(side_effect=NotImplementedError)
        for batch_enabled in (False, True):
            with self.subTest(batch_enabled=batch_enabled):
                self.store.primary.clear()
                self.store.read_primary_batch.reset_mock()
                result = hybrid._get(self.store, key, self.new_receiver(), "1", weight_size=_SIZE,
                                     batch_weight_chunks=batch_enabled, weight_window_chunks=_WINDOW,
                                     weight_prefetch=self.prefetch)
                self.assertEqual(result, ({"weight_frame": frame}, self.before, count))
                self.assertEqual(self.store.read_primary_batch.call_count, int(batch_enabled))
                self.assertEqual(self.store.primary, [(key,), *((f"{key}/{index}",) for index in range(count))])
                self.assertIsNone(self.prefetch.executor)

    def test_raw_stream_rejects_incomplete_and_oversized_frames(self):
        key = "train/1/result"
        frame = dict(mode="raw", phase="1", size=_SIZE, keep=True, sha256=sha256(self.before).hexdigest())
        for corruption in ("short", "oversized", "wrong_count"):
            with self.subTest(corruption=corruption):
                count = hybrid._put(self.store, key, {"weight_frame": frame}, self.before)
                last_key = f"{key}/{count - 1}"
                if corruption == "wrong_count":
                    self.store.values[key] = b"C" + struct.pack("<Q", count - 1)
                elif corruption == "short":
                    self.store.values[last_key] = self.store.values[last_key][:-1]
                else:
                    self.store.values[last_key] += b"\x00"
                link = self.new_receiver()
                with self.assertRaisesRegex(ValueError, "Invalid .*weight"):
                    self.receive(key, link, 1)
                self.assertEqual(link.offer()["predecessor"], "0")

    def test_first_owned_raw_frame_requires_valid_digest(self):
        key = "train/0/result"
        frame = dict(mode="raw", phase="0", size=_SIZE, keep=True)
        for checksum in ({}, {"sha256": None}, {"sha256": "0" * 64}):
            with self.subTest(checksum=checksum):
                hybrid._put(self.store, key, {"weight_frame": {**frame, **checksum}}, self.before)
                link = _weight_link.WeightLink(block_weight_bytes=_SIZE, block_weight_sender=False)
                with self.assertRaisesRegex(ValueError, "Missing initial weight checksum|Invalid full weight frame"):
                    self.receive(key, link, 0)
                self.assertIsNone(link.offer()["predecessor"])

    def test_executor_setup_or_submission_failure_disables_optional_reads(self):
        for at_setup in (True, False):
            with self.subTest(at_setup=at_setup):
                self.store = Store()
                self.prefetch = GroupWeightPrefetch(self.store)
                self.addCleanup(self.prefetch.close)
                before, link = self.before, self.new_receiver()
                executor = Mock()
                executor.submit.side_effect = RuntimeError("executor refused a read")
                if at_setup:
                    factory = Mock(side_effect=RuntimeError("executor unavailable"))
                else:
                    factory = Mock(return_value=executor)
                with patch.object(_group_weight_prefetch, "ThreadPoolExecutor", factory):
                    for phase in (1, 2):
                        key, frame, current, count = self.publish(phase, before)
                        decoded = self.receive(key, link, phase)
                        self.assertEqual(decoded, ({"weight_frame": frame}, current, count))
                        self.assertTrue(self.prefetch.failed)
                        self.assertEqual(self.store.ahead, [])
                        self.assertIsNone(self.prefetch.pending)
                        self.assertIsNone(self.prefetch.executor)
                        link.commit(frame, decoded[1])
                        self.verify_receipt(link, phase, key, count)
                        before = current
                factory.assert_called_once()
                if not at_setup:
                    executor.shutdown.assert_called_once()

    def test_unsupported_multi_get_reverts_to_single_reads(self):
        link, before = self.new_receiver(), self.before

        def unsupported(keys):
            raise NotImplementedError("Store does not implement multi_get")

        self.store.read_ahead = Mock(side_effect=unsupported)
        self.store.read_primary_batch = unsupported
        for phase in (1, 2):
            key, frame, current, count = self.publish(phase, before)
            decoded = self.receive(key, link, phase)
            self.assertEqual(decoded, ({"weight_frame": frame}, current, count))
            self.assertEqual(self.store.primary, [(key,), *((f"{key}/{i}",) for i in range(count))])
            self.store.primary.clear()
            link.commit(frame, decoded[1])
            self.verify_receipt(link, phase, key, count)
            before = current
        self.store.read_ahead.assert_called_once()
        self.assertTrue(self.prefetch.failed)
        self.assertIsNone(self.prefetch.pending)
        self.assertIsNone(self.prefetch.executor)

    def test_native_read_error_propagates_without_retrying_the_connection(self):
        key, _, _, _ = self.publish(1, self.before)
        link = self.new_receiver()
        self.store.read_ahead = Mock(side_effect=RuntimeError("Store connection failed mid-read"))
        with self.assertRaisesRegex(RuntimeError, "failed mid-read"):
            self.receive(key, link, 1)
        self.assertEqual(self.store.primary, [(key,), (f"{key}/0",)])
        self.store.read_ahead.assert_called_once()
        self.assertIsNone(self.prefetch.pending)
        self.assertEqual(link.offer()["predecessor"], "0")
        self.assertIsNone(link.offer()[_block_weight_link.OFFER]["receipt"])

    def test_decoder_failure_propagates_only_after_joining_the_inflight_window(self):
        key, _, _, _ = self.publish(1, self.before)
        link = self.new_receiver()
        reading, release, draining = Event(), Event(), Event()
        original_drain = self.prefetch.drain

        def blocked_read(keys):
            reading.set()
            if not release.wait(3):
                raise RuntimeError("Fixture failed to release the auxiliary read")
            return self.store._read_ahead(keys)

        def reject(piece):
            self.assertTrue(reading.wait(2))
            raise ValueError("decoder rejected the current block")

        def monitor_drain(*args, **kwargs):
            draining.set()
            return original_drain(*args, **kwargs)

        self.store.read_ahead = blocked_read
        decoder = SimpleNamespace(feed=reject)
        with (patch.object(link, "stream", return_value=decoder),
              patch.object(self.prefetch, "drain", side_effect=monitor_drain),
              ThreadPoolExecutor(max_workers=1) as worker):
            task = worker.submit(self.receive, key, link, 1)
            try:
                self.assertTrue(draining.wait(2), "Decoder error did not enter auxiliary reader cleanup")
                self.assertFalse(task.done())
            finally:
                release.set()
            with self.assertRaisesRegex(ValueError, "decoder rejected"):
                task.result(timeout=3)
        self.assertIsNone(self.prefetch.pending)
        self.assertEqual(link.offer()["predecessor"], "0")
        self.assertIsNone(link.offer()[_block_weight_link.OFFER]["receipt"])

    def test_malformed_batch_is_rejected_instead_of_retried(self):
        key, _, _, _ = self.publish(1, self.before)
        link = self.new_receiver()
        self.store.read_ahead = lambda keys: self.store._read_ahead(keys)[:-1]
        with self.assertRaisesRegex(ValueError, "Incomplete hybrid Store chunk window"):
            self.receive(key, link, 1)
        self.assertEqual(self.store.primary, [(key,), (f"{key}/0",)])
        self.assertIsNone(self.prefetch.pending)
        self.assertEqual(link.offer()["predecessor"], "0")
