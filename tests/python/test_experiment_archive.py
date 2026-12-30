"""Reconstruct the measured two-experiment decision from the shipped receipts."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks.plan_qwen_jobs import replay


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[2] / "benchmarks"
        cls.archive = json.loads((folder / "experiment-m5.json").read_bytes())

    def test_replay_controls_and_actual_repeats(self):
        result = replay(self.archive)
        self.assertTrue(result["valid"])
        self.assertEqual(len(result["holdouts"]), 2)
        self.assertAlmostEqual(result["calibration_wall_s"], 140.997, places=3)
        self.assertAlmostEqual(result["summary"]["measured"]["worst_gap_percent"], .226, places=3)
        self.assertEqual([r["placement"] for r in result["repeats"]], ["reverse", "reverse"])
        for repeat in result["repeats"]:
            self.assertLessEqual(repeat["max_abs_difference"], .0002)
            self.assertGreater(repeat["overlap_s"], 0.)
        for key in ("measured", "isolated"):
            self.assertEqual(result["forecasts"][key]["placement"], "reverse")

    def test_reject_missing_or_mislabeled_repeat(self):
        for change in (dict(retries=1), dict(placement="split"), dict(case_number=1),
                       dict(makespan_seconds=1.), dict(quality_ok=False)):
            data = deepcopy(self.archive)
            data["executions"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data)
        with self.assertRaises(ValueError):
            replay(dict(self.archive, executions=self.archive["executions"][:1]))

    def test_recheck_receipts_even_with_success_flags(self):
        for field in ("quality", "resources", "attempt", "time", "metric"):
            data = deepcopy(self.archive)
            task = data["executions"][0]["tasks"][0]
            attempt = task["attempts"][0]
            result = attempt["result"]
            if field == "quality":
                result["run"]["report"]["validation_loss"] += 1.
            elif field == "resources":
                task["resources"] = ["mps"]
            elif field == "attempt":
                attempt["attempt"] = 2
            elif field == "time":
                result["run"]["end_s"] += 1.
            else:
                result["max_abs_difference"] = 0.
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(data)
