"""Check reconstruction, time order and single-launch accounting on archived M5 runs."""
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import median
import unittest
from unittest.mock import patch

from benchmarks import observed_archive as archive


class ObservedArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(archive.__file__).parent
        cls.report = archive.replay()
        cls.rows = cls.report["cases"]

    def _study(self, name):
        data = json.loads((self.root / (name + "-m5.json")).read_bytes())
        spec, = [s for s in archive.STUDIES if s[0] == name]
        return data, spec

    def test_sources_and_coverage(self):
        report = self.report
        self.assertTrue(report["complete"])
        self.assertEqual(report["protocol"], "observed-archive-v1")
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(len(report["sources"]), 9)
        for name, digest in report["sources"].items():
            self.assertEqual(digest, sha256((self.root / name).read_bytes()).hexdigest())
        self.assertEqual({k: v["holdouts"] for k, v in report["cohorts"].items()},
                         {"early": 16, "dev32": 2, "dev33": 4, "dev34": 4})
        self.assertEqual(len({(r["source"], r["case"]) for r in self.rows}), 26)
        self.assertEqual({r["paid_arm"] for r in self.rows}, {"baseline", "cold", "robust", "fresh"})
        self.assertEqual([r["seed"] for r in report["exclusions"]], [55431, 55432])
        self.assertTrue(all(r["reason"] == "no_paid_probe" for r in report["exclusions"]))
        self.assertEqual((report["fixed_joint_faster"], report["opportunities"]), (8, 1))
        self.assertEqual([r["seed"] for r in self.rows if r["opportunity"]], [54512])
        self.assertIn("26 matched M5", archive.summary(report))

    def test_admission_uses_validation_free_loop_only_on_selected_ranks(self):
        for r in self.rows:
            candidates = r["plans"]["observed"]["candidates"]
            if not candidates:
                self.assertEqual(r["steps"], 128)
                for plan in r["plans"].values():
                    self.assertEqual(plan["reason"], "insufficient_amortization")
                    self.assertIsNone(plan["net_s"])
                continue
            errors = [p["projected_loop_error_s"] for p in r["prior"]]
            for c in candidates:
                self.assertFalse(c["paired_support"])
                self.assertEqual(c["candidate_loop"], dict(runs=0, median_error_seconds=None, penalty_seconds=0.))
                self.assertEqual(c["fallback_loop"]["runs"], len(errors))
                self.assertAlmostEqual(c["fallback_loop"]["median_error_seconds"], median(errors))
        early = [r for r in self.rows if r["paid_steps"] < r["steps"]]
        self.assertEqual([r["paid_steps"] for r in early], [448] * 2 + [48] * 6)
        self.assertTrue(all(r["steps"] == 512 for r in early))
        raw, _ = self._study("probe-payback")
        for r in early[:2]:
            case, = [c for c in raw["cases"] if c["seed"] == r["seed"] and c["steps"] == 64]
            for prior in r["prior"]:
                job = case["runs"][prior["arm"]]
                p, = [p for p in job["device_selection"]["candidates"] if p["ranks"] == [0]]
                loop = job["startup_s"]["training"] - job["quality"]["validation_seconds"]
                projected = p["step_seconds"][0] + 63 * p["median_step_seconds"]
                self.assertAlmostEqual(prior["loop_error_s"], loop - projected)

    def test_640_step_change_is_limited_extrapolation_and_not_a_penalty(self):
        changed = [r for r in self.rows if r["plans"]["robust"]["probe"] != r["plans"]["observed"]["probe"]]
        self.assertEqual([r["seed"] for r in changed], [55411, 55412])
        for r in changed:
            self.assertEqual(r["paid_arm"], "robust")
            self.assertEqual([p["seed"] for p in r["prior"]], [55401, 55402])
            for p, expected in zip(r["prior"], (.264877, .172963), strict=True):
                self.assertAlmostEqual(p["loop_error_s"] * 639 / 63, expected, places=6)
            robust, observed = (r["plans"][k] for k in ("robust", "observed"))
            self.assertAlmostEqual(robust["net_s"], .735094, places=6)
            self.assertEqual(robust["cost_s"], observed["cost_s"])
            joint, = observed["candidates"]
            self.assertEqual(joint["reason"], "limited_horizon")
            self.assertEqual(joint["fallback_loop"]["penalty_seconds"], 0.)
            self.assertEqual(joint["capped_seconds"], 0.)
            self.assertEqual(observed["net_s"], -observed["cost_s"])

    def test_holdout_never_becomes_evidence_or_an_extra_vote(self):
        data, spec = self._study("robust-probe")
        paid = data["cases"][2]["runs"]["robust"]
        paid["wall_s"] += 12
        paid["training_s"] += 10
        paid["device_selection"]["candidates"] = []
        with archive._offline_package(archive._PACKAGE):
            changed, _ = archive._cases(data, spec)
            before = [r for r in self.rows if r["cohort"] == "dev32"]
            self.assertNotEqual(before[0]["paid_saving_s"], changed[0]["paid_saving_s"])
            for a, b in zip(before, changed, strict=True):
                self.assertEqual(a["plans"], b["plans"])
                self.assertEqual(a["prior"], b["prior"])
            paid["device_selection"]["history_key"] = "wrong"
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                archive._cases(data, spec)

    def test_missing_loop_cannot_be_reconstructed_from_total_elapsed(self):
        data, spec = self._study("robust-probe")
        del data["cases"][0]["runs"]["collect"]["training_s"]
        with archive._offline_package(archive._PACKAGE):
            cases, _ = archive._cases(data, spec)
        first = cases[0]
        self.assertIsNone(first["prior"][0]["training_s"])
        self.assertNotIn("loop_error_s", first["prior"][0])
        self.assertEqual(first["plans"]["observed"]["candidates"][0]["fallback_loop"]["runs"], 1)

    def test_all_sources_verified_before_using_their_clocks(self):
        data, _ = self._study("launch-cost")
        data["cases"][-1]["runs"]["fresh"]["wall_s"] += 10
        with patch.object(archive.robust_archive, "_load", return_value=data), self.assertRaises(ValueError):
            archive.replay()

    def test_accounting_charges_collections_once_and_prices_each_route(self):
        cost = self.report["collection"]
        self.assertEqual(cost["records"], 23)
        self.assertEqual(cost["loop_support"], [dict(ranks=[0], runs=23)])
        self.assertAlmostEqual(cost["wall_s"], 231.444951, places=6)
        self.assertAlmostEqual(cost["selection_s"], 99.749284, places=6)
        self.assertEqual(self.report["excluded_collection"]["records"], 2)
        for mode, stats in self.report["policies"].items():
            self.assertEqual(stats["probes"], 2 if mode == "robust" else 0)
            self.assertEqual(stats["missed"], 1)
            self.assertAlmostEqual(stats["missed_s"], .900430, places=6)
            routed = [r["paid_s"] if r["plans"][mode]["probe"] else r["zero_s"] for r in self.rows]
            gaps = [100 * (t / min(r["fixed_single_s"], r["fixed_joint_s"]) - 1)
                    for r, t in zip(self.rows, routed, strict=True)]
            self.assertEqual(stats["gap_vs_fastest_fixed_percent"], dict(median=median(gaps), worst=max(gaps)))
            for key, ref in (("zero", "zero_s"), ("always_probe", "paid_s")):
                value = fsum(r[ref] for r in self.rows) - fsum(routed)
                self.assertAlmostEqual(stats["estimated_saving_vs_" + key + "_s"], value)
                self.assertAlmostEqual(stats["including_collection_vs_" + key + "_s"], value - cost["wall_s"])


if __name__ == "__main__":
    unittest.main()
