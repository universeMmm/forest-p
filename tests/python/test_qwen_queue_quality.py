"""Replay and perturb the published dual-Mac reports without training."""

from copy import deepcopy
import unittest

from benchmarks.check_qwen_macs import DEFAULT, _load
from benchmarks.compare_qwen_cluster import compare
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_queue_quality import compare_seed, validate_run
from benchmarks.summarize_qwen_trials import LABELS


def _controls(row):
    return [(label, row["runs"][label]["report"]) for label in LABELS]


def _rehash(report):
    for worker in report["workers"]:
        worker["trajectory_sha256"] = _digest(report["history"])


class QueueQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = _load(DEFAULT)["trials"]
        cls.seed = cls.trials[0]["seed"]
        cls.controls = _controls(cls.trials[0])

    def test_published_trials_and_repeats_match_original_comparison(self):
        for trial in self.trials:
            runs = _controls(trial)
            expected = compare(**dict(runs))["max_abs_difference"]
            self.assertEqual(compare_seed(runs), expected)
            self.assertEqual(compare_seed(runs[::-1] + runs), expected)

    def test_wrong_seed_placement_or_missing_control(self):
        _, report = self.controls[0]
        for label, seed in [("single_a", self.seed + 1), ("pair", self.seed),
                            ("single", self.seed), ("single_a", True)]:
            with self.subTest(label=label, seed=seed), self.assertRaises(ValueError):
                validate_run(report, label, seed)
        for runs in [[], self.controls[:2], self.controls[1:] * 2, [("single_a", None)],
                     self.controls + _controls(self.trials[1])]:
            with self.assertRaises(ValueError):
                compare_seed(runs)

    def test_consistent_but_wrong_recipe_is_rejected(self):
        for key, value in [("config_sha256", "0" * 64), ("train_sha256", "1" * 64),
                           ("validation_sha256", "2" * 64), ("frozen_sha256", "3" * 64),
                           ("lr", 0.001), ("max_length", 128), ("trainable_parameters", 1)]:
            label, report = deepcopy(self.controls[0])
            report["contract"][key] = value
            if key == "frozen_sha256":
                report["workers"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_run(report, label, self.seed)

    def test_wrong_token_distribution_despite_unchanged_total(self):
        label, report = deepcopy(self.controls[0])
        report["history"][0]["valid_tokens"] += 1
        report["history"][1]["valid_tokens"] -= 1
        _rehash(report)
        with self.assertRaises(ValueError):
            validate_run(report, label, self.seed)

    def test_fresh_physical_mps_run_required(self):
        for label, original in self.controls:
            for key, value in [("ssh_tunnel", label != "pair"), ("validation_tokens", 374),
                               ("validation_loss", original["validation_before"]), ("recovery", {})]:
                with self.subTest(label=label, key=key), self.assertRaises(ValueError):
                    validate_run({**original, key: value}, label, self.seed)
            for key, value in [("resumed_from_step", 1), ("torch", "other"), ("cpu_threads", 1),
                               ("microbatch_size", 2), ("device", "cpu")]:
                report = deepcopy(original)
                report["workers"][-1][key] = value
                if key == "device":
                    report["contract"]["devices"][-1] = value
                with self.subTest(label=label, key=key), self.assertRaises(ValueError):
                    validate_run(report, label, self.seed)

    def test_every_repeat_must_match_its_host_and_prove_its_work(self):
        for label, original in self.controls:
            for key, value in [("host_sha256", "4" * 64), ("gradient_upload_bytes", 1),
                               ("starts", [99] * 32), ("trajectory_sha256", "5" * 64)]:
                report = deepcopy(original)
                report["workers"][-1][key] = value
                with self.subTest(label=label, key=key), self.assertRaises(ValueError):
                    compare_seed(self.controls + [(label, report)])
            report = deepcopy(original)
            report["contract"]["initial_adapter_sha256"] = "6" * 64
            with self.assertRaises(ValueError):
                compare_seed(self.controls + [(label, report)])

    def test_swapping_the_single_baselines_is_rejected(self):
        (_, a), (_, b), pair = self.controls
        with self.assertRaises(ValueError):
            compare_seed([("single_a", b), ("single_b", a), pair])

    def test_compare_extremes_over_all_repeats_at_each_step(self):
        for field in ("validation_before", "validation_loss", "trajectory"):
            repeats = []
            for delta in (-0.00015, 0.00015):
                label, report = deepcopy(self.controls[-1])
                if field == "trajectory":
                    report["history"][17]["loss"] += delta
                    _rehash(report)
                else:
                    report[field] += delta
                repeats.append((label, report))
                gaps = compare_seed(self.controls + [(label, report)])
                self.assertAlmostEqual(gaps[field], abs(delta), places=5)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare_seed(self.controls + repeats)


if __name__ == "__main__":
    unittest.main()
