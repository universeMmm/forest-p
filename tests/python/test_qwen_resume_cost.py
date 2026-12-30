"""The speed comparison counts only equal work and equal recovered adapters."""
from copy import deepcopy
import unittest

from benchmarks import check_qwen_resume_cost as check


class QwenResumeCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = check._load(check.DEFAULT)

    def setUp(self):
        self.data = deepcopy(self.study)
        self.trial = self.data["matched"]["study"]["trials"][0]
        self.run = self.trial["runs"]["after"]

    def test_recompute_full_experiment_with_two_separate_cache_conditions(self):
        result = check.replay(self.data)
        self.assertEqual((result["training_runs"], result["exact_resume_matches"]), (48, 24))
        self.assertLess(result["initial"]["command"]["median_saved_percent"], 0)
        for group in ("matched", "initial"):
            self.assertEqual(result[group]["digest"]["faster"], 6)

    def test_wrong_order_or_count_is_not_a_paired_experiment(self):
        self.trial["order"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            check.replay(self.data)
        self.data["matched"]["study"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "six"):
            check.replay(self.data)

    def test_cache_inventory_cannot_be_mixed(self):
        self.data["matched"]["environments"]["after"] = self.data["initial"]["environments"]["after"]
        with self.assertRaisesRegex(ValueError, "bytecode"):
            check.replay(self.data)

    def test_spurious_digest_or_omitted_outer_time(self):
        for field, value in (("digest_seconds", [0.1, 0.2]), ("command_seconds", self.run["run_seconds"]),
                             ("run_seconds", float("inf")), ("digest_seconds", [True])):
            original = self.run[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run[field] = value
                check.replay(self.data)
            self.run[field] = original

    def test_different_input_snapshot_or_replayed_committed_batch(self):
        self.run["input_checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            check.replay(self.data)
        self.run["input_checkpoint_sha256"] = self.trial["runs"]["prefix"]["checkpoint_sha256"]
        self.run["batch_calls"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "batch"):
            check.replay(self.data)

    def test_disagreement_in_validation_adapter_or_loss_disqualifies_pair(self):
        for path, key in ((self.run, "validation_loss"), (self.run["check"], "adapter_sha256"),
                          (self.run["history"][-1], "loss")):
            saved = path[key]
            with self.subTest(field=key), self.assertRaises(ValueError):
                path[key] = "1" * 64 if isinstance(saved, str) else saved + 1.e-6
                check.replay(self.data)
            path[key] = saved

