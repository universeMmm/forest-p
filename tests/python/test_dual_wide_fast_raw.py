from dataclasses import replace
import unittest

from forest_p._dual_wide import DualWideUplink, Peer
from forest_p._dual_wide_policy import FEW2, RAW


RAW_BYTES = 79_019_520
CONTEXT = (8, (4, 4, 4, 4, 4), 128)


def run_trial(faster_at, *, current_root=.35, shorten_frame=False, steps=8):
    trainer = DualWideUplink(0, RAW_BYTES, None)
    reports = []
    for phase in range(steps):
        mode = FEW2 if trainer.authorized else RAW
        encoded = mode == FEW2
        peers = ((Peer(mode, 66_600_000, 64, 'a' * 64, .04), Peer(mode, 66_700_000, 64, 'b' * 64, .04))
                 if encoded else (Peer(mode, RAW_BYTES, 76), Peer(mode, RAW_BYTES, 76)))
        evidence = ()
        if trainer.previous is not None:
            coded = trainer.previous.peers[0].mode == FEW2
            evidence = tuple([phase - 1, *peer.identity(), 1.6 if coded else 1.9, .06 if coded else 0.]
                             for peer in trainer.previous.peers)
        duration = 1.8 if encoded else 2.1
        if phase == faster_at:
            duration = current_root
            if shorten_frame:
                peers = peers[0], replace(peers[1], wire_bytes=RAW_BYTES - 4)
        trainer.received(peers, evidence, CONTEXT, duration, .12, .14)
        authorized, staged = trainer.prepare(phase, CONTEXT)
        if staged.reason == 'fast_raw_grant_skipped':
            assert trainer.policy.phase == phase - 1 and not trainer.authorized
        trainer.commit(authorized, staged=staged, ack_s=duration + .15)
        reports.append((mode, staged.reason, authorized))
    return reports


class FastRawTests(unittest.TestCase):
    def test_complete_fast_raw_rejects_an_uncommitted_probe_and_can_relearn(self):
        reports = run_trial(2)
        self.assertEqual(reports[2], (RAW, 'fast_raw_grant_skipped', False))
        self.assertEqual(reports[3], (RAW, 'raw_fast', False))
        self.assertEqual(reports[4], (RAW, 'collect_raw', False))
        self.assertEqual(reports[5], (RAW, 'trial_granted', True))
        self.assertEqual(reports[6][0], FEW2)

    def test_complete_fast_raw_rejects_a_pending_lease(self):
        reports = run_trial(5)
        self.assertEqual(reports[3][0], FEW2)
        self.assertEqual(reports[5], (RAW, 'fast_raw_grant_skipped', False))
        self.assertEqual(reports[6][0], RAW)

    def test_partial_or_still_slow_or_invalid_sample_retains_the_probe(self):
        for options in (dict(shorten_frame=True), dict(current_root=.7), dict(current_root=float('nan'))):
            with self.subTest(**options):
                self.assertEqual(run_trial(2, steps=4, **options)[2], (RAW, 'trial_granted', True))

    def test_ordinal_grant_is_phase_bound_and_legacy_grants_remain_boolean(self):
        legacy = DualWideUplink(0, RAW_BYTES, None)
        lane = DualWideUplink(0, RAW_BYTES, None, lanes=(2, 4))
        self.assertTrue(legacy.accept(0, [1, True]))
        for receiver, invalid in ((legacy, (0, 1, 3)), (lane, (True, -1, 4, 1.0))):
            for value in invalid:
                with self.assertRaisesRegex(ValueError, "FEW2 grant"):
                    receiver.accept(0, [1, value])

        chosen = lane.accept(0, [1, 2])
        self.assertFalse(lane.allows(1, 4))
        lane.commit(chosen)
        self.assertTrue(lane.allows(1, 4))
        self.assertFalse(lane.allows(1, 2))
        self.assertFalse(lane.allows(0, 4))


if __name__ == '__main__':
    unittest.main()
