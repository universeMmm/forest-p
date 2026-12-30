"""Check same-launch forecast evidence independently of the installed training stack."""
from copy import deepcopy
from math import fsum
from pathlib import Path
import unittest

from benchmarks import check_explained_selection as check


class LaunchEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = check._load(Path(check.__file__).with_name("explained-selection-m5.json"))
        cls.checked = check.replay(cls.data)

    def test_recompute_matched_costs_and_quality(self):
        report = self.checked
        self.assertEqual((report["training_runs"], report["comparison_groups"], report["previews"]), (22, 4, 0))
        self.assertEqual(report["errors"]["scored_runs"], 6 + report["reused"])
        self.assertEqual(report["accounting"]["preview_s"], 0.)
        self.assertIn("no previews", check.summary(report))
        for raw, group in zip(self.data["cases"][2:], report["comparisons"], strict=True):
            self.assertEqual(group["steps"], 256)
            self.assertEqual(group["seed"], raw["seed"])
            base = raw["runs"]["zero"]
            self.assertLessEqual(group["validation_difference"], .0002)
            for name, pair in group["matched"].items():
                run = raw["runs"][name]
                self.assertAlmostEqual(pair["net_saved_s"], base["wall_s"] - run["wall_s"])
                self.assertAlmostEqual(pair["net_saved_s"], fsum((
                    pair["training_saved_s"], pair["other_saved_s"], pair["outside_saved_s"],
                    -pair["extra_selection_s"])))
                if pair["source"] == "budget":
                    self.assertIsNone(pair["error"])
                else:
                    self.assertAlmostEqual(pair["error"]["elapsed_seconds"],
                                           run["stored"]["elapsed_s"] - run["stored"]["predicted_s"])
                    self.assertEqual(group["runs"][name]["prior_count"], 2)
        self.assertEqual(self.data["cases"][2]["order"], self.data["cases"][3]["order"][::-1])
        self.assertEqual(self.data["cases"][4]["order"], self.data["cases"][5]["order"][::-1])

    def test_no_unearned_predictions_or_changed_charges(self):
        for name, change in (
            ("fresh", lambda e: e["actual"].update(steps=255)),
            ("fresh", lambda e: e["actual"].update(elapsed_seconds=0.001)),
            ("fresh", lambda e: e["error"].update(other_seconds=0)),
            ("fresh", lambda e: e["candidates"][0].update(uncertainty_seconds=-5)),
            ("fresh", lambda e: e["vs_fallback"].update(minimum_runs=True)),
            ("fresh", lambda e: e.update(source="cache")),
            ("profiles", lambda e: e.update(prior_count=False)),
            ("profiles", lambda e: e.update(prior_winners=[])),
            ("profiles", lambda e: e.update(reuse_reason="unverified")),
            ("pinned", lambda e: e.update(error={"elapsed_seconds": 0.})),
            ("paired", lambda e: e["actual"].update(training_seconds=12.)),
            ("zero", lambda e: e.update(candidates=[{}])),
        ):
            data = deepcopy(self.data)
            change(data["cases"][2]["runs"][name]["device_selection"]["explanation"])
            with self.subTest(change=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                check.replay(data)

    def test_reject_changes_to_coverage_and_actual_provenance(self):
        for change in (lambda c: c["runs"]["profiles"].update(previews=[]),
                       lambda c: c["runs"]["fresh"]["stored"].update(elapsed_s=23.),
                       lambda c: c["runs"]["paired"].update(loss=.8),
                       lambda c: c["runs"]["fresh"]["device_selection"].pop("explanation"),
                       lambda c: c["runs"]["zero"].update(report_sha256=c["runs"]["fresh"]["report_sha256"]),
                       lambda c: c.update(seed=55613),
                       lambda c: c["order"].reverse()):
            data = deepcopy(self.data)
            change(data["cases"][2])
            with self.subTest(change=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                check.replay(data)

    def test_strict_threshold_excludes_ties(self):
        self.assertIsNone(check._threshold(0., 5.))
        self.assertIsNone(check._threshold(-1., 2.))
        self.assertEqual(check._threshold(1., 2.), 3)
        self.assertEqual(check._threshold(.1, .3), 4)
        self.assertEqual(check._threshold(.1, .29), 3)
        self.assertIsNone(check._threshold(1e-20, 1.))


if __name__ == "__main__":
    unittest.main()
