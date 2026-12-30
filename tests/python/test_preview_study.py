"""Keep observed launches, hypothetical repeats and the price of a preview distinct."""
from copy import deepcopy
from pathlib import Path
from statistics import median
import unittest

from benchmarks import check_preview as audit


class PreviewArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(audit.__file__).parent
        cls.archive = audit._load(cls.path / "preview-m5.json")

    def test_admission_and_wall_time_accounting(self):
        result = audit.replay(self.archive)
        self.assertTrue(result["complete"])
        self.assertEqual((result["training_runs"], result["previews"], result["matched_launches"]), (16, 16, 12))
        self.assertEqual(result["comparison_groups"], 2)
        all_calls = [p for c in self.archive["cases"] for r in c["runs"].values() for p in r.get("previews", [])]
        self.assertEqual(result["preview_wall_median_s"], median(p["wall_s"] for p in all_calls))
        for record, case in zip(result["comparisons"], self.archive["cases"][2:], strict=True):
            runs = case["runs"]
            best = min(runs[k]["wall_s"] for k in ("single", "joint"))
            for name in result["gap_percent"]:
                item, row = record["runs"][name], runs[name]
                self.assertEqual(item["with_one_preview_s"], row["wall_s"] + row["previews"][0]["wall_s"])
                self.assertEqual(item["gap_percent"], 100 * (row["wall_s"] / best - 1))
                self.assertEqual(item["previews"][0]["would_probe"], row["source"] == "measured")
                self.assertEqual([v["hypothetical"] for v in item["previews"]],
                                 [False, True, True] if name == "two_eligible" else [False])
        self.assertEqual(len(result["sensitivity"]["scenarios"]), 54)

    def test_prior_archive_and_policy_difference(self):
        result = audit.previous(audit._load(self.path / "probe-payback-m5.json"))
        self.assertTrue(result["hypothetical"])
        self.assertEqual(result["prior_seeds"], [54701, 54702])
        outlook = {r["policy"]: r for r in result["scenarios"] if r["steps"] == 384 and r["expected_runs"] == 3}
        self.assertTrue(outlook["median"]["approve"])
        self.assertFalse(outlook["eligible"]["approve"])
        self.assertEqual(outlook["eligible"]["cost_s"], outlook["median"]["cost_s"])
        self.assertLess(outlook["eligible"]["saving_s"], outlook["median"]["saving_s"])

    def test_reject_retrospective_winner_and_forged_costs(self):
        for mutate in (
            lambda r: r["cold"]["previews"][0]["report"].update(selected_ranks=[0]),
            lambda r: r["cold"]["previews"][0]["report"].update(cache_written=True),
            lambda r: r["two_eligible"]["previews"][1]["report"]["estimate"].update(minimum_runs=999),
            lambda r: r["two_eligible"]["previews"][2]["report"]["estimate"]["candidates"][0].update(setup_seconds=99),
            lambda r: r["two_eligible"]["previews"][0]["report"]["estimate"]["eligible_savings"][0].update(wins=12),
            lambda r: r["two"]["previews"][0]["report"]["plan"].update(completed_candidates=1),
        ):
            with self.subTest(change=mutate):
                data = deepcopy(self.archive)
                mutate(data["cases"][2]["runs"])
                with self.assertRaises(ValueError):
                    audit.replay(data)

    def test_reject_missing_observations_and_changed_state(self):
        for mutate in (
            lambda r: r["two_eligible"]["previews"].pop(),
            lambda r: r["zero"]["previews"][0].update(after="b" * 64),
            lambda r: r["two_median"]["previews"][0].update(wall_s=1e-12),
            lambda r: r["two_eligible"]["previews"][0].update(runs=True),
            lambda r: r["two"]["snapshot"].update(history_sha256="0" * 64),
            lambda r: r["single"].update(previews=[]),
            lambda r: r["joint"].update(loss=r["single"]["loss"] + .5),
        ):
            with self.subTest(change=mutate):
                data = deepcopy(self.archive)
                mutate(data["cases"][3]["runs"])
                with self.assertRaises(ValueError):
                    audit.replay(data)


if __name__ == "__main__":
    unittest.main()
