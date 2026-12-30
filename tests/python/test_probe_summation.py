"""The offline probe auditor must match a complete cached profile exactly."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

from benchmarks.check_probe_budget import _matching_profiles
from benchmarks.check_probe_windows import replay
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


class ProbeSumTests(unittest.TestCase):
    def setUp(self):
        self.timing = [{"modeled_seconds": 1.5}, {"modeled_seconds": 1.75}]
        self.sequential, self.accurate = [], []
        for rank, record in enumerate(self.timing):
            values = [0.1] * 10
            total = 0.
            for value in values:
                total += value
            for rows, seconds in ((self.sequential, total), (self.accurate, math.fsum(values))):
                rows.append(dict(ranks=[rank], step_seconds=values,
                                 setup_seconds=record["modeled_seconds"]-seconds))
        self.assertNotEqual(self.sequential[0], self.accurate[0])
        self.assertNotEqual(self.sequential[1], self.accurate[1])

    def test_replay_in_either_direction_without_modifying_inputs(self):
        for observed, recorded in ((self.sequential, self.accurate), (self.accurate, self.sequential)):
            before = deepcopy(observed)
            result = _matching_profiles(observed, self.timing, _digest(recorded))
            self.assertEqual(result, recorded)
            self.assertEqual(observed, before)
            self.assertIs(_matching_profiles(observed, self.timing, _digest(before)), observed)

    def test_neither_mixed_sums_nor_similar_numbers_are_accepted(self):
        mixed = [self.sequential[0], self.accurate[1]]
        changed = deepcopy(self.accurate)
        changed[0]["setup_seconds"] = math.nextafter(changed[0]["setup_seconds"], 0.)
        for altered in (mixed, changed):
            with self.assertRaisesRegex(ValueError, "cached profile"):
                _matching_profiles(self.sequential, self.timing, _digest(altered))

    def test_no_substitution_for_different_work(self):
        for key, value in (("ranks", [2]), ("step_seconds", [0.1] * 9)):
            expected = deepcopy(self.accurate)
            expected[0][key] = value
            with self.assertRaisesRegex(ValueError, "cached profile"):
                _matching_profiles(self.sequential, self.timing, _digest(expected))
        with self.assertRaises(ValueError):
            _matching_profiles(self.sequential, self.timing[:-1], _digest(self.accurate))

    def test_archive_and_single_field_corruptions(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks" / "probe-windows-m5.json"
        data = _load(path)
        self.assertEqual(replay(data)["training_runs"], 46)
        for key in ("setup", "checksum", "timing"):
            altered = deepcopy(data)
            row = altered["cases"][0]["runs"]["window"]
            if key == "checksum":
                row["cache"]["profiles_sha256"] = "0"*64
            elif key == "timing":
                row["device_selection"]["plan"]["probe_timing"][0]["modeled_seconds"] += 1.e-6
            else:
                item = row["device_selection"]["candidates"][0]
                item["setup_seconds"] = math.nextafter(item["setup_seconds"], 0.)
            with self.subTest(field=key), self.assertRaises(ValueError):
                replay(altered)


if __name__ == "__main__":
    unittest.main()
