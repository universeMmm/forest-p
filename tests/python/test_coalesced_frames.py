"""Regression tests for numeric frames on a Store with a verified value limit."""
from types import SimpleNamespace
import struct
from unittest import TestCase
from unittest.mock import patch

from forest_p import hybrid


class MemoryStore(dict):
    def set(self, key, data):
        self[key] = data

    def delete_key(self, key):
        return self.pop(key, None) is not None


class FrameTests(TestCase):
    def test_multipart_publication_reclaims_unpublished_chunks_after_failure(self):
        class FailingStore(MemoryStore):
            def set(self, key, data):
                super().set(key, data)
                if key == self.fail_on:
                    raise OSError("write failed after the value reached the Store")

        header, payload = {"step": 1}, bytes(range(136))
        with patch.object(hybrid, "_CHUNK", 32):
            for failure in ("frame/1", "frame"):
                with self.subTest(failure=failure):
                    store = FailingStore()
                    store.fail_on = failure
                    with self.assertRaisesRegex(OSError, "write failed"):
                        hybrid._put(store, "frame", header, payload)
                    if failure == "frame":
                        received, body, count = hybrid._get(store, "frame")
                        self.assertEqual((received, body), (header, payload))
                        hybrid._delete(store, "frame", count)
                    self.assertFalse(store)

    def test_recovery_is_not_attempted_after_a_manifest_write(self):
        class FailingStore(MemoryStore):
            def set(self, key, data):
                super().set(key, data)
                if key == "frame":
                    raise OSError("manifest write could already be visible")

        for payload in (b"", bytes(136)):
            with self.subTest(size=len(payload)), patch.object(hybrid, "_CHUNK", 32):
                store = FailingStore()

                def recover(exc):
                    self.fail(f"unexpected recovery after ambiguous publication: {exc}")

                header = {"step": 1}
                with self.assertRaisesRegex(OSError, "manifest write could already be visible"):
                    hybrid._put(store, "frame", header, payload, on_unpublished=recover)
                received, body, count = hybrid._get(store, "frame")
                self.assertEqual((received, body), (header, payload))
                hybrid._delete(store, "frame", count)
                self.assertFalse(store)

    def test_speculative_gradient_rejects_unexpected_manifest_before_body_reads(self):
        store = MemoryStore()
        for count in (0, 5):
            with self.subTest(count=count):
                store.set("frame", b"C" + struct.pack("<Q", count))
                with patch.object(store, "get", wraps=store.get) as get:
                    with self.assertRaisesRegex(ValueError, "speculative gradient chunk count"):
                        hybrid._get(store, "frame", batch_gradient_chunks=4, strict_gradient_bound=True)
                    get.assert_called_once_with("frame")

    def test_multipart_gradient_preserves_frame_and_cleanup_with_bounded_reads(self):
        class TracingStore(MemoryStore):
            def get(self, key):
                self.calls.append((key,))
                return self[key]

            def multi_get(self, keys):
                self.calls.append(tuple(keys))
                if not self.supported:
                    raise NotImplementedError
                return [self[key] for key in keys]

        header = {"step": 3}
        for count, limit, supported, widths in (
                (5, 5, True, [5]),
                (8, 8, True, [4, 4]),
                (9, 9, True, [4, 5]),
                (5, 4, True, [1] * 5),
                (5, 5, False, [5, 1, 1, 1, 1, 1])):
            payload = bytes(index % 251 for index in range((count - 1) * 32 + 8))
            with self.subTest(count=count, limit=limit, supported=supported), patch.object(hybrid, "_CHUNK", 32):
                store = TracingStore()
                store.calls, store.supported = [], supported
                self.assertEqual(hybrid._put(store, "frame", header, payload), count)
                frame = hybrid._get(store, "frame", batch_gradient_chunks=limit)
                self.assertEqual(frame, (header, payload, count))
                self.assertEqual(store.calls[0], ("frame",))
                self.assertEqual([len(keys) for keys in store.calls[1:]], widths)
                hybrid._delete(store, "frame", frame[2])
                self.assertFalse(store)

    def test_new_sender_uses_old_format_and_never_exceeds_value_limit(self):
        header = {"step": 3}
        with patch.object(hybrid, "_CHUNK", 32), patch.object(hybrid, "_MAX_INLINE_VALUE", 128):
            cases = [(header, bytes(32), b"I"), (header, bytes(113), b"I"),
                     (header, bytes(114), b"C"), ({"error": "x" * 80}, b"", b"C")]
            for meta, payload, tag in cases:
                with self.subTest(header=meta, size=len(payload)):
                    store = MemoryStore()
                    written = hybrid._put_coalesced(store, "frame", meta, payload)
                    self.assertEqual(store["frame"][:1], tag)
                    decoded, restored, count = hybrid._get(store, "frame")
                    self.assertEqual((decoded, restored, count), (meta, payload, written))
                    self.assertLessEqual(max(map(len, store.values())), 128)
                    hybrid._delete(store, "frame", count)
                    self.assertFalse(store)

    def test_store_wrapper_does_not_inherit_unverified_capacity(self):
        class Prefix:
            def __init__(self, inner):
                self.underlying_store = inner

        class Proxy:
            def __init__(self, inner):
                self.inner = inner

            def __getattr__(self, name):
                return getattr(self.inner, name)

        class CappedStore(MemoryStore):
            _forest_p_max_value_bytes = 1 << 20

        dist = SimpleNamespace(PrefixStore=Prefix, TCPStore=MemoryStore)
        raw = MemoryStore()
        self.assertTrue(hybrid._supports_large_inline(Prefix(Prefix(raw)), dist))
        self.assertFalse(hybrid._supports_large_inline(Prefix(CappedStore()), dist))
        self.assertFalse(hybrid._supports_large_inline(Proxy(raw), dist))
        self.assertFalse(hybrid._supports_large_inline(Prefix.__new__(Prefix), dist))
