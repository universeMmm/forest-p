"""Prior-only gate forecasts and paired wall-time accounting on archived M5 jobs."""
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks import robust_archive as archive


class RobustArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(archive.__file__).parent
        cls.report = archive.replay()
        cls.rows = cls.report["cases"]

    def test_verified_sources_and_holdouts(self):
        report = self.report
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(len(report["sources"]), 6)
        for name, digest in report["sources"].items():
            self.assertEqual(digest, sha256((self.root / name).read_bytes()).hexdigest())
        self.assertEqual((report["holdouts"], report["fixed_joint_faster"], report["opportunities"]), (16, 7, 1))
        win, = [e for e in self.rows if e["opportunity"]]
        self.assertEqual(win["seed"], 54512)
        self.assertAlmostEqual(win["cold_saving_s"], .900430, places=6)

    def test_corrupt_source_is_rejected_before_scoring(self):
        data = archive._load(self.root / "launch-cost-m5.json")
        data["cases"][-1]["runs"]["fresh"]["wall_s"] += 10
        with patch.object(archive, "_load", return_value=data), self.assertRaises(ValueError):
            archive.replay()

    def test_short_job_skips_before_pricing_without_claiming_zero_savings(self):
        data = archive._load(self.root / "preview-m5.json")
        prior = [(case["seed"], next(iter(case["runs"].values()))) for case in data["cases"][:2]]
        with archive._offline_package(archive._PACKAGE):
            result = archive._plans(prior, 128, True, 1)
        self.assertIsNone(result["joint_wins"])
        self.assertEqual(result["joint_evidence"], "insufficient_amortization")
        for plan in result["plans"].values():
            self.assertFalse(plan["probe"])
            self.assertIsNone(plan["net_s"])
            self.assertIsNone(plan["saving_per_run_s"])

    def test_future_costs_and_choices_do_not_inform_gate(self):
        data = archive._load(self.root / "probe-windows-m5.json")
        fresh = data["cases"][-2]["runs"]["baseline"]
        fresh["wall_s"] += 100
        fresh["selection_s"] += 50
        fresh["device_selection"]["candidates"] = []
        original = [e for e in self.rows if e["source"] == "probe-windows"]
        with archive._offline_package(archive._PACKAGE):
            changed = archive._cases(data, archive.STUDIES[1])
            self.assertNotEqual(changed[0]["cold_s"], original[0]["cold_s"])
            for before, after in zip(original, changed, strict=True):
                self.assertEqual(after["prior_seeds"], [54601, 54602])
                self.assertEqual(before["plans"], after["plans"])
            fresh["device_selection"]["history_key"] = "different"
            with self.assertRaisesRegex(ValueError, "Mismatched probe reference"):
                archive._cases(data, archive.STUDIES[1])

    def test_only_planned_steps_are_known_before_early_stopping(self):
        short = [e for e in self.rows if e["cold_steps"] < e["steps"]]
        self.assertEqual([e["cold_steps"] for e in short], [448] * 2 + [48] * 6)
        for row in short:
            self.assertEqual((row["steps"], row["expected_runs"]), (512, 1))
            self.assertEqual(row["prior_seeds"], [row["seed"]] * (3 if row["source"] == "history-shift" else 2))

    def test_charge_missed_opportunity_and_substitute_zero_only_for_skips(self):
        for mode, stats in self.report["policies"].items():
            counts = (10, 5, 1) if mode == "optimistic" else (0, 15, 1)
            self.assertEqual((stats["probes"], stats["avoided"], stats["missed"]), counts)
            self.assertAlmostEqual(stats["missed_s"], .900430, places=6)
            routed = fsum(e["cold_s"] if e["plans"][mode]["probe"] else e["zero_s"] for e in self.rows)
            for ref, key in (("cold_s", "always_probe"), ("zero_s", "zero")):
                self.assertAlmostEqual(stats[f"estimated_saving_vs_{key}_s"], fsum(e[ref] for e in self.rows) - routed)

    def test_repeat_forecast_only_at_first_admission(self):
        four = self.report["four_runs"]
        self.assertEqual((four["expected_runs"], four["prior_seeds"]), (4, [55101, 55102]))
        self.assertEqual((four["joint_wins"], four["joint_evidence"]), (1, "no_majority"))
        self.assertAlmostEqual(four["plans"]["eligible"]["net_s"], .152835, places=6)
        self.assertAlmostEqual(four["observed_saving_vs_zero_s"]["eligible"], -2.479156, places=6)
        self.assertNotIn("robust", four["observed_saving_vs_zero_s"])
        robust = four["plans"]["robust"]
        self.assertFalse(robust["probe"])
        self.assertEqual(robust["saving_per_run_s"], 0.)
        self.assertAlmostEqual(robust["cost_s"], 3.496846, places=6)


if __name__ == "__main__":
    unittest.main()
