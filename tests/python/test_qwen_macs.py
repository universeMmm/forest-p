"""Offline regression for the physical Mac measurements, including the negative speed result."""
from copy import deepcopy
import unittest

from benchmarks import check_qwen_macs as study


class MacEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.published = study._load(study.DEFAULT)

    def setUp(self):
        self.data = deepcopy(self.published)
        self.row = self.data["trials"][0]
        self.pair = self.row["runs"]["pair"]
        self.peer = self.pair["report"]["workers"][1]

    def test_six_valid_comparisons_do_not_imply_a_speedup(self):
        replay = study.verify(self.data)
        self.assertEqual(replay, self.data["summary"])
        self.assertEqual(replay["valid_count"], 6)
        self.assertTrue(replay["eligible"])
        self.assertFalse(replay["passed"])
        self.assertAlmostEqual(replay["median_gap_percent"], 41.42518, places=5)
        self.assertAlmostEqual(replay["command_median_gap_percent"], 40.70875, places=5)
        self.assertEqual(replay["command_fastest_singles"], ["single_a"] + ["single_b"] * 5)
        self.assertAlmostEqual(sum(replay["command_mean_phase_gaps"].values()), replay["command_mean_gap_seconds"])

    def test_reject_wrong_inputs_or_changed_controller(self):
        self.data["controller"]["benchmarks/run_qwen_macs.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source files differ"):
            study.verify(self.data, check_sources=True)
        self.data["inputs"]["files"]["fixture/train.txt"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "Unexpected inputs"):
            study.verify(self.data)

    def test_preflight_must_match_training_and_weights(self):
        pre = self.data["preflight"]["report"]
        pre["contract"]["batch_size"] += 1
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            study.verify(self.data)
        pre["weights"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Invalid preflight"):
            study.verify(self.data)

    def test_command_cannot_be_shorter_than_internal_time_or_relabelled(self):
        for field, value in (("seconds", 1), ("label", "single_a"), ("seed", 0), ("seconds", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.pair["command"] = dict(self.published["trials"][0]["runs"]["pair"]["command"])
                self.pair["command"][field] = value
                study.verify(self.data)

    def test_missing_or_reordered_trials(self):
        self.row["order"].reverse()
        with self.assertRaisesRegex(ValueError, "plan"):
            study.verify(self.data)
        self.data["trials"].pop(0)
        with self.assertRaisesRegex(ValueError, "six"):
            study.verify(self.data)

    def test_single_phase_times_must_reconcile_with_wall_clock(self):
        self.row["runs"]["single_b"]["report"]["phase_seconds"]["loading"] += .1
        with self.assertRaisesRegex(ValueError, "phase timings"):
            study.verify(self.data)

    def test_no_mixed_tunnel_or_host_mapping(self):
        self.pair["report"]["ssh_tunnel"] = False
        with self.assertRaisesRegex(ValueError, "tunnel"):
            study.verify(self.data)
        self.pair["report"]["ssh_tunnel"] = True
        self.peer["host_sha256"] = study.HOSTS[0]
        with self.assertRaisesRegex(ValueError, "Invalid trials"):
            study.verify(self.data)

    def test_peer_frames_and_waits_must_be_observed_only_on_peer(self):
        for key, value in (("gradient_upload_bytes", 1), ("weights_download_bytes", 3_000_000_000),
                           ("gradient_store_seconds", False), ("weight_store_seconds", 1000)):
            previous = self.peer[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.peer[key] = value
                study.verify(self.data)
            self.peer[key] = previous
        self.pair["report"]["workers"][0]["weight_store_seconds"] = 0
        with self.assertRaisesRegex(ValueError, "root"):
            study.verify(self.data)

    def test_inconsistent_quality_or_worker_settings_invalidate_study(self):
        self.pair["report"]["validation_loss"] += .001
        with self.assertRaisesRegex(ValueError, "validation_loss"):
            study.verify(self.data)
        self.pair["report"]["validation_loss"] -= .001
        self.peer["cpu_threads"] = 8
        with self.assertRaisesRegex(ValueError, "cpu_threads"):
            study.verify(self.data)

