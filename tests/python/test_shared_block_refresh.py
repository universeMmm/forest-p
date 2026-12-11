"""Exercise bounded periodic RAW refresh with two acknowledged block readers."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _block_weight, _block_weight_link, _block_weight_policy, _weight_link


from test_shared_block_weight import SIZE, STRIDE, _decoder, _encoder


OFFER = _block_weight_link.OFFER
MODE = _block_weight.MODE
REFRESH = _block_weight_policy.RAW_REFRESH_STEPS


class SharedBlockRefreshTests(unittest.TestCase):
    def setUp(self):
        backend = SimpleNamespace(encoder=_encoder, decoder=_decoder)
        for patcher in (
            patch.object(_block_weight, "discover", return_value=backend),
            patch.object(_block_weight, "BLOCK_BYTES", STRIDE),
            patch.object(_block_weight_policy, "supported_size", lambda size: size == SIZE),
            patch.object(_weight_link, "_optional_numpy", return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _link(*, sender, defer):
        return _weight_link.WeightLink(block_weight_bytes=SIZE, block_weight_sender=sender, block_weight_readers=2,
                                       _defer_block_raw_refresh=defer)

    def _links(self, *, defer=True):
        self.sender = self._link(sender=True, defer=defer)
        self.readers = tuple(self._link(sender=False, defer=defer) for _ in range(2))

    @staticmethod
    def _weights(step):
        return bytes([step + 5]) * SIZE

    def _offers(self):
        return [reader.offer() for reader in self.readers]

    def _prepare(self, step, offers=None):
        return self.sender.prepare(str(step), self._weights(step), self._offers() if offers is None else offers, True)

    def _commit(self, step, *, elapsed=(1.8, 2.1), decode=(.05, .07)):
        frame, payload, info = self._prepare(step)
        data = self._weights(step)
        blob = payload if type(payload) is bytes else b"".join(payload.chunks(b"", STRIDE))
        for reader, download_s, decode_s in zip(self.readers, elapsed, decode, strict=True):
            before = reader.offer()
            restored = reader.receive(str(step), frame, blob, SIZE)
            self.assertEqual(restored, data)
            reader.observed_weight_read(str(step), len(blob) + 90, download_s)
            if frame["mode"] == MODE:
                reader.observed_stream_decode(str(step), frame, decode_s)
            self.assertEqual(reader.offer(), before)
            reader.commit(frame, restored)
        self.sender.commit(frame, data)
        return frame, info

    def _approach_refresh(self, *, latest_elapsed=(1.8, 2.1)):
        self._links()
        frame, _ = self._commit(0, elapsed=(3., 4.))
        self.assertEqual(frame["mode"], "raw")
        for step in range(1, REFRESH - 1):
            frame, _ = self._commit(step)
            self.assertEqual(frame["mode"], MODE)
        frame, _ = self._commit(REFRESH - 1, elapsed=latest_elapsed)
        self.assertEqual(frame["mode"], MODE)

    def test_acknowledged_pair_defers_each_periodic_refresh_only_to_hard_bound(self):
        self._links()
        hard_bound = 16
        for step in range(hard_bound * 2 + 1):
            with self.subTest(step=step):
                frame, info = self._commit(step, elapsed=(3., 4.) if step % hard_bound == 0 else (1.8, 2.1))
                if step % hard_bound == 0:
                    self.assertEqual(frame["mode"], "raw")
                    self.assertIn("sha256", frame)
                else:
                    self.assertEqual(frame["mode"], MODE)
                    if step % hard_bound >= REFRESH:
                        self.assertEqual(info[OFFER]["reason"], "defer_periodic_raw")

    def test_disabled_keeps_ordinary_raw_refresh_interval(self):
        self._links(defer=False)
        for step in range(REFRESH * 2 + 1):
            with self.subTest(step=step):
                frame, _ = self._commit(step, elapsed=(3., 4.) if step % REFRESH == 0 else (1.8, 2.1))
                self.assertEqual(frame["mode"], MODE if step % REFRESH else "raw")

    def test_cannot_defer_with_unacknowledged_or_invalid_reader_receipt(self):
        for changed in (None, {"phase": REFRESH - 2}, {"decode_s": float("nan")}):
            with self.subTest(changed=changed):
                self._approach_refresh()
                offers = self._offers()
                block = offers[1][OFFER]
                block["receipt"] = dict(block["receipt"], **changed) if changed is not None else None
                frame, _, _ = self._prepare(REFRESH, offers)
                self.assertEqual(frame["mode"], "raw")

    def test_cannot_defer_with_missing_or_nonconsecutive_prior_pair(self):
        for stale_phase in (None, REFRESH - 3):
            with self.subTest(stale_phase=stale_phase):
                self._approach_refresh()
                policy = self.sender._block.policy
                prior = replace(policy._delta, phase=stale_phase) if stale_phase is not None else None
                self.sender._block.policy = replace(policy, _delta=prior)
                frame, _, _ = self._prepare(REFRESH)
                self.assertEqual(frame["mode"], "raw")

    def test_both_predecessors_need_confirmed_frame_and_digest(self):
        for field, value in (("predecessor", str(REFRESH - 2)), ("predecessor_sha256", "0" * 64)):
            with self.subTest(field=field):
                self._approach_refresh()
                offers = self._offers()
                target = offers[1][OFFER] if field == "predecessor_sha256" else offers[1]
                target[field] = value
                frame, _, _ = self._prepare(REFRESH, offers)
                self.assertEqual(frame["mode"], "raw")

    def test_substantially_faster_pair_vetoes_deferral(self):
        self._approach_refresh(latest_elapsed=(.001, .002))
        with (patch.object(_block_weight_link, "_hash", side_effect=AssertionError("Sender hash")),
              patch.object(_weight_link, "_digest", side_effect=AssertionError("Reader hash"))):
            frame, info = self._commit(REFRESH, elapsed=(3., 4.))
        self.assertEqual(frame, dict(mode="raw", phase=str(REFRESH), size=SIZE, keep=False))
        self.assertEqual(info["reason"], "block_fast_raw_probe")
        for reader in self.readers:
            offer = reader.offer()
            self.assertIsNone(offer["predecessor"])
            self.assertEqual(offer[OFFER]["receipt"]["phase"], REFRESH)
            self.assertEqual(offer[OFFER]["receipt"]["mode"], "raw")
        frame, _, info = self._prepare(REFRESH + 1)
        self.assertEqual(info["reason"], "block_full_reference")
        self.assertTrue(frame["keep"])
        self.assertIn("sha256", frame)

    def test_one_fast_reader_cannot_drop_the_periodic_raw_reference(self):
        self._approach_refresh(latest_elapsed=(.001, 2.1))
        # Force the periodic refresh without the earlier pair needed to defer it.
        self.sender._block.policy = replace(self.sender._block.policy, _delta=None)
        frame, _, info = self._prepare(REFRESH)
        self.assertEqual(info["reason"], "block_periodic_raw")
        self.assertTrue(frame["keep"])
        self.assertIn("sha256", frame)

    def test_unprofitable_trial_falls_back_to_raw(self):
        self._approach_refresh()
        with patch.object(_block_weight_policy, "accept_actual", return_value=False) as accept:
            frame, _, _ = self._prepare(REFRESH)
        accept.assert_called_once()
        self.assertEqual(frame["mode"], "raw")


if __name__ == "__main__":
    unittest.main()
