"""Version isolation for wide gradient grants and acknowledged history."""

from hashlib import sha256
import unittest

from forest_p import _wide_gradient, _wide_uplink as uplink


_SIZE = 79_019_520
_COMPRESSED_SIZE = 66_000_000
_SEAL = sha256(b"verified training gradient").hexdigest()
_CONTEXT = 128, ((16, 8), (16, 8), (16, 8))


class WideUplinkVersionTests(unittest.TestCase):
    def test_wire_grants_are_version_specific_and_internal_policy_mode_is_shared(self):
        v1 = uplink.WideUplink(1, _SIZE, None)
        v2 = uplink.WideUplink(1, _SIZE, None, version=2)
        for version, transport, keys, own, other, session in (
                (1, _wide_gradient.MODE, (uplink.GRANT, uplink.EVIDENCE, uplink.RAW_SAMPLE), uplink.FEW1, uplink.FEW2, v1),
                (2, _wide_gradient.MODE_V2, (uplink.GRANT_V2, uplink.EVIDENCE_V2, uplink.RAW_SAMPLE_V2),
                 uplink.FEW2, uplink.FEW1, v2)):
            with self.subTest(version=version):
                self.assertEqual((session.version, session.transport_mode), (version, transport))
                self.assertEqual((session.grant_key, session.evidence_key, session.raw_sample_key), keys)
                self.assertEqual(session.wire_mode(uplink.RAW), uplink.RAW)
                self.assertEqual(session.wire_mode(uplink.FEW1), own)
                self.assertEqual(session.accept(0, [1, uplink.RAW]), uplink.RAW)
                with self.assertRaisesRegex(ValueError, "grant"):
                    session.accept(0, [1, other])
                with self.assertRaisesRegex(ValueError, "grant"):
                    session.accept(0, [True, own])
                with self.assertRaisesRegex(ValueError, "grant"):
                    session.accept(0, [2, own])
                accepted = session.accept(0, [1, own])
                self.assertEqual(accepted, uplink.FEW1)
                self.assertFalse(session.allows(1))
                session.commit(accepted)
                self.assertTrue(session.allows(1))

    def test_receipts_use_only_the_committed_phase_and_matching_wire_version(self):
        peers = {}
        for version in (1, 2):
            sender = uplink.WideUplink(2, _SIZE, None, version=version)
            root = uplink.WideUplink(0, _SIZE, None, version=version)
            sender.sent(0, uplink.FEW1, _COMPRESSED_SIZE, 67, .75, seal=_SEAL, encode=.08, context=_CONTEXT)
            packed = _wide_gradient.Decoded(_COMPRESSED_SIZE, _SEAL, .1, .09)
            root.received(0, 67, packed, .9, _CONTEXT, local_ready=None, local_placement=None)
            header = {}
            sender.evidence(1, header, None)
            self.assertEqual(header, {})
            self.assertIsNone(root._sample(1, None))
            sender.commit(uplink.FEW1)
            root.commit(uplink.FEW1, policy=root.policy, ack=1.1, periodic_weight_refresh=True)
            sender.evidence(1, header, None)
            self.assertEqual(list(header), [sender.evidence_key])
            evidence = header[sender.evidence_key]
            self.assertEqual(evidence[1], sender.wire_mode(uplink.FEW1))
            matched = root._sample(1, evidence)
            self.assertEqual((matched.mode, matched.ack_s, matched.periodic_weight_refresh, matched.context),
                             (uplink.FEW1, 1.1, True, _CONTEXT))
            self.assertIsNone(root._sample(2, evidence))
            invalid = [*evidence]
            invalid[4] = "f" * 64
            self.assertIsNone(root._sample(1, invalid))
            peers[version] = root, header
        for version, (root, _) in peers.items():
            other, foreign = peers[3 - version]
            self.assertIsNone(root._sample(1, foreign.get(root.evidence_key)))
            self.assertIsNone(root._sample(1, foreign[other.evidence_key]))

    def test_invalid_wire_versions_do_not_construct_policy(self):
        for version in (None, True, 0, 3, 2.0):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "wire version"):
                uplink.WideUplink(0, _SIZE, None, version=version)
