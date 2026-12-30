"""The comparison must use prior-only history and account for full commands."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

from benchmarks import check_repeat_training as check, validate_repeat_training as live


class RepeatStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(check.__file__).parent
        cls.data = check._load(root / "repeat-training-m5.json")
        cls.prior = check._load(root / "preview-m5.json")["cases"][:2]

    def test_charge_each_observed_trajectory_once(self):
        data = self.data
        report = check.replay(data)
        self.assertEqual(data["prior"], self.prior)
        self.assertEqual((report["training_runs"], report["comparison_groups"]), (20, 4))
        self.assertEqual(report["forecast"]["minimum_runs"], 4)
        self.assertTrue(report["forecast"]["would_probe"])
        self.assertAlmostEqual(report["forecast"]["net_s"], .1528353, places=6)
        rows = [case["runs"] for case in data["cases"]]
        result = report["accounting"]
        for name, cost in result["total_seconds"].items():
            self.assertEqual(cost, math.fsum(r[name]["wall_s"] for r in rows))
        for name in ("eligible", "optimistic"):
            measured = result["against_zero"][name]
            with_prior = result["including_prior_vs_zero"][name]
            self.assertAlmostEqual(measured["total_saving_seconds"] - with_prior["total_saving_seconds"],
                                   sum(next(iter(c["runs"].values()))["wall_s"] for c in self.prior))
            self.assertEqual(measured["candidate"]["selection_seconds"],
                             math.fsum(r[name]["selection_s"] for r in rows))
            self.assertEqual(sum(measured["candidate"]["sources"].values()), 4)
            for n, step in enumerate(measured["trajectory"], 1):
                self.assertEqual(step["runs"], n)
                self.assertAlmostEqual(step["cumulative_saving_seconds"],
                                       sum(r["zero"]["wall_s"] - r[name]["wall_s"] for r in rows[:n]))
            self.assertEqual([r[name]["device_selection"]["plan"]["effective_runs"] for r in rows], [4, 3, 2, 1])
        self.assertEqual(result["best_manual"], min(("single", "joint"), key=result["total_seconds"].get))

    def test_reject_modified_history_cache_and_admissions(self):
        for mutation in (
            lambda cases: cases[0]["runs"]["eligible"]["snapshot"].update(rows=0),
            lambda cases: cases[1]["runs"]["optimistic"]["snapshot"].update(cache_sha256=None),
            lambda cases: cases[1]["runs"]["eligible"]["device_selection"].update(cache_written=True),
            lambda cases: cases[1]["runs"]["eligible"]["cache"].update(cache_key="8" * 64),
            lambda cases: cases[2]["runs"]["eligible"]["snapshot"].update(history_sha256="9" * 64),
            lambda cases: cases[2]["runs"]["zero"]["stored"].update(steps=64),
            lambda cases: cases[3]["runs"]["optimistic"]["device_selection"]["plan"].update(expected_runs=4),
            lambda cases: cases[3]["runs"]["eligible"].update(source="profiles"),
        ):
            with self.subTest(change=mutation):
                value = deepcopy(self.data)
                mutation(value["cases"])
                with self.assertRaises(ValueError):
                    check.replay(value)

    def test_reject_changed_clocks_shuffled_or_unequal_jobs(self):
        for mutation in (
            lambda data: data.update(complete=False),
            lambda data: data["preflight"]["report"]["estimate"].update(minimum_runs=3),
            lambda data: data["prior"].reverse(),
            lambda data: data["cases"].pop(),
            lambda data: data["cases"][0]["order"].reverse(),
            lambda data: data["cases"][0]["runs"]["single"].update(steps=5),
            lambda data: data["cases"][1]["runs"]["joint"].update(wall_s=1.),
            lambda data: data["cases"][2]["runs"]["zero"].update(loss=0.),
            lambda data: data["cases"][3]["runs"]["optimistic"].update(selection_s=0.),
        ):
            with self.subTest(change=mutation):
                value = deepcopy(self.data)
                mutation(value)
                with self.assertRaises(ValueError):
                    check.replay(value)

    def test_export_matches_api(self):
        from forest_p.payback import compare_runs, Run

        result = check.replay(self.data)
        with check._offline_package(check._PACKAGE):
            data = check._inputs(self.data["cases"], "eligible", "zero")
        for name in ("baseline", "candidate"):
            data[name] = [Run(**row) for row in data[name]]
        self.assertEqual(compare_runs(**data), result["accounting"]["against_zero"]["eligible"])


class ExpiryTests(unittest.TestCase):
    def test_cache_key_age_and_replacement_must_agree(self):
        original = dict(key="work", sha256="old")
        fresh = dict(key="work", sha256="new")
        measured = dict(cache_written=True, source="measured", completed=2)
        hit = dict(cache_written=False, source="cache", completed=0)
        live._verify(0, measured, None, original, None)
        live._verify(1, hit, original, original, .5)
        live._verify(2, measured, original, fresh, .5)
        live._verify(3, hit, fresh, fresh, .5)
        for args in ((0, measured, original, fresh, .5), (1, hit, original, fresh, .5),
                     (2, measured, original, fresh, 0.), (2, measured, original, original, .5),
                     (2, hit, original, fresh, .5), (3, hit, fresh, dict(fresh, key="changed"), .5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                live._verify(*args)


if __name__ == "__main__":
    unittest.main()
