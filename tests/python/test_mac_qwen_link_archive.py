"""Recompute recovery and termination metrics from the sanitized dev51 runs."""
from copy import deepcopy
import unittest

from benchmarks import check_qwen_link as archive


class LinkArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = archive._load(archive.DEFAULT)

    def setUp(self):
        self.data = deepcopy(self.fixture)
        self.trial = self.data["trials"][0]
        self.baseline = self.trial["jobs"]
        self.fast = self.trial["fast"]

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            archive.verify(self.data)

    def test_archive(self):
        report = archive.verify(self.data)
        self.assertEqual(len(report["trials"]), 3)
        self.assertEqual(report["reloaded"], 12)
        self.assertTrue(report["same_topology_exact"])
        self.assertLessEqual(report["max_shrink_validation_delta"], .0002)
        self.assertEqual(report["damaged_restart_step"], 8)

    def test_missing_seed(self):
        self.data["trials"].pop()
        self.reject("three seeds")

    def test_cannot_change_driver_without_disclosure(self):
        self.data["baseline"][archive.DRIVER] = "f" * 64
        self.reject("baseline code")

    def test_source_verification(self):
        self.data["inputs"]["files"]["benchmarks/qwen_cluster.py"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "source files"):
            archive.verify(self.data, check_sources=True)

    def test_cut_must_be_after_commit(self):
        self.baseline["fault"]["command"]["cut"]["observed_seconds"] = 1000.
        self.reject("disconnect")

    def test_early_request_needs_real_peer_error(self):
        self.fast["fault"]["command"]["peer_failure"]["exit_code"] = 255
        self.reject("early exit")

    def test_grace_period_is_real(self):
        info = self.fast["fault"]["command"]["peer_failure"]
        info["requested_seconds"] = info["observed_seconds"] + .01
        self.reject("early exit")

    def test_publishing_on_failure_is_fatal(self):
        self.fast["fault"]["command"]["adapter_published"] = True
        self.reject("publication")

    def test_unrelated_strict_failure(self):
        self.baseline["strict"]["command"]["topology_rejected"] = False
        self.reject("rejection")

    def test_resume_must_use_original_commit(self):
        self.baseline["same"]["command"]["before"][-1]["sha256"] = "2" * 64
        self.reject("restart copy")

    def test_damage_must_rewind(self):
        self.baseline["damaged"]["report"]["recovery"]["resumed_from_step"] = 16
        self.reject("fallback cursor")

    def test_repeat_must_not_create_a_checkpoint(self):
        self.baseline["repeat"]["command"]["before"].pop()
        self.reject("Repeat changed")

    def test_supervised_resume_must_match(self):
        self.fast["shrink"]["report"]["history"][-1]["loss"] += 1
        self.reject("Supervised recovery")

    def test_cannot_claim_speedup_by_skipping_completion(self):
        self.fast["shrink"]["command"]["seconds"] = .2
        self.reject("worker time")

    def test_wrong_fault_does_not_bind_to_state(self):
        self.trial["states"]["phases"]["fault"]["checkpoint_sha256"] = "c" * 64
        self.reject("interrupted checkpoint")


if __name__ == "__main__":
    unittest.main()
