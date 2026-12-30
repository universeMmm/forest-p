"""Matched-path timing, history isolation and preview evidence on both direct reuse studies."""
from copy import deepcopy
from math import fsum
from pathlib import Path
from statistics import median
import unittest

from benchmarks import check_direct_reuse as check, check_direct_short as short


ARMS = ("pinned", "profiles", "fresh", "zero", "paired")


class DirectReuseArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(check.__file__).parent
        cls.groups = []
        for checker, name in ((check, "direct-reuse"), (short, "direct-short")):
            data = check._load(root / (name + "-m5.json"))
            cls.groups.append((data, checker.replay(data)))

    def test_distinct_studies_run_every_arm_on_one_backend(self):
        seen = set()
        for (data, result), steps in zip(self.groups, (512, 128), strict=True):
            self.assertTrue(result["complete"])
            self.assertEqual((result["training_runs"], result["comparison_groups"], result["previews"]), (12, 2, 2))
            self.assertEqual(result["preparation_s"], data["preparation"]["wall_s"])
            cases = data["cases"]
            self.assertEqual([c["steps"] for c in cases], [64, 64, steps, steps])
            self.assertEqual(cases[2]["order"], list(ARMS))
            self.assertEqual(cases[3]["order"], list(ARMS[::-1]))
            for case in cases:
                self.assertNotIn(case["seed"], seen)
                seen.add(case["seed"])
                self.assertTrue(all(r["formal"]["schedule"] == "dynamic" for r in case["runs"].values()))
            for raw, verified in zip(cases[2:], result["comparisons"], strict=True):
                runs = raw["runs"]
                for name, ranks in (("pinned", [0]), ("paired", [0, 1])):
                    self.assertEqual(runs[name]["source"], "manual")
                    self.assertEqual(runs[name]["device_selection"]["selected_ranks"], ranks)
                self.assertEqual(runs["zero"]["source"], "budget")
                self.assertEqual(runs["fresh"]["source"], "measured")
                self.assertEqual(verified["manual_joint_saving_s"], runs["pinned"]["wall_s"] - runs["paired"]["wall_s"])
                errors = [r["loss"] for r in runs.values()]
                self.assertEqual(verified["validation_difference"], max(errors) - min(errors))
                self.assertLessEqual(verified["validation_difference"], .0002)
        with self.assertRaises(ValueError):
            short.replay(self.groups[0][0])
        with self.assertRaises(ValueError):
            check.replay(self.groups[1][0])

    def test_votes_use_only_the_first_two_records_and_reweight_for_the_requested_steps(self):
        for data, result in self.groups:
            cases = data["cases"]
            prior = [next(iter(c["runs"].values())) for c in cases[:2]]
            steps = cases[2]["steps"]
            for old, vote in zip(prior, result["forecast"], strict=True):
                def estimate(item):
                    cold, *warm = item["step_seconds"]
                    return item["setup_seconds"] + cold + median(warm) * (steps - 1)
                single, pair = old["device_selection"]["candidates"]
                self.assertAlmostEqual(vote["joint_saving_s"], estimate(single) - estimate(pair))
                self.assertEqual(vote["selected"], [0, 1] if vote["above_threshold_s"] > 0 else [0])
            accepted = 0
            for case, report in zip(cases[2:], result["comparisons"], strict=True):
                for name, row in case["runs"].items():
                    before = row["snapshot"]
                    if name in ("profiles", "fresh"):
                        self.assertEqual(before, dict(rows=2, history_sha256=prior[-1]["history_sha256"], cache_sha256=None))
                    else:
                        self.assertIsNone(before)
                    info = report["runs"][name]
                    self.assertEqual(info["elapsed_s"], row["stored"]["elapsed_s"])
                    self.assertEqual(info["prediction_s"], row["stored"]["predicted_s"])
                candidate = case["runs"]["profiles"]
                preview = candidate["previews"][0]["report"]
                self.assertEqual(preview["source"], candidate["source"])
                self.assertEqual(preview["selected_ranks"], candidate["device_selection"]["selected_ranks"])
                self.assertEqual(preview["estimate"]["planned_probe_cost_seconds"], 0.)
                self.assertFalse(preview["estimate"]["would_probe"])
                details = report["runs"]["profiles"]
                self.assertEqual(details["evidence_count"], preview["estimate"]["profile_count"])
                if details["evidence_count"]:
                    self.assertEqual(details["vote"]["trial_winners"], [v["selected"] for v in result["forecast"]])
                    self.assertEqual(details["evidence_count"], 2)
                accepted += int(details["vote"]["reason"] == "accepted")
                self.assertEqual(details["source"] == "profiles", details["vote"]["reason"] == "accepted")
            self.assertEqual(result["reused"], accepted)

    def test_preview_collection_validation_and_selection_charged_once(self):
        for data, result in self.groups:
            totals = result["accounting"]
            prior = fsum(next(iter(c["runs"].values()))["wall_s"] for c in data["cases"][:2])
            cases = data["cases"][2:]
            previews = fsum(c["runs"]["profiles"]["previews"][0]["wall_s"] for c in cases)
            cost = {k: fsum(c["runs"][k]["wall_s"] for c in cases) for k in ARMS}
            self.assertEqual(cost, totals["total_s"])
            self.assertEqual(totals["prior_wall_s"], prior)
            self.assertEqual(totals["preview_s"], previews)
            for arm in ARMS:
                components = totals["phases_s"][arm]
                self.assertAlmostEqual(cost[arm], fsum(components.values()))
                for field in ("selection_s", "training_s"):
                    self.assertEqual(components[field], fsum(c["runs"][arm][field] for c in cases))
            for name, base, fee in (("against_fresh", "fresh", 0.), ("against_zero", "zero", 0.),
                                     ("including_preview_vs_zero", "zero", previews),
                                     ("including_prior_vs_zero", "zero", prior),
                                     ("including_both_vs_zero", "zero", prior + previews)):
                self.assertAlmostEqual(totals[name]["total_saving_seconds"], cost[base] - cost["profiles"] - fee)
            first = cases[0]["runs"]
            first_saving = first["zero"]["wall_s"] - first["profiles"]["wall_s"] - first["profiles"]["previews"][0]["wall_s"]
            for name, initial in (("including_preview_vs_zero", 0.), ("including_both_vs_zero", prior)):
                self.assertEqual(totals[name]["candidate"]["setup_seconds"], initial)
                self.assertAlmostEqual(totals[name]["trajectory"][0]["cumulative_saving_seconds"], first_saving - initial)
            summary = check._summary(result)
            self.assertIn(f"{result['reused']} of 2 reuse requests accepted", summary)
            for case in cases:
                line, = [r for r in summary.splitlines() if r.startswith(str(case["seed"]))]
                self.assertEqual(line.split()[2:7], [f"{case['runs'][k]['wall_s']:.3f}"
                                 for k in ("pinned", "paired", "zero", "fresh", "profiles")])

    def reject(self, **changes):
        for label, change in changes.items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                data = deepcopy(self.groups[0][0])
                change(data["cases"])
                check.replay(data)

    def test_history_and_decision_tampering(self):
        self.reject(
            repeated=lambda c: c[0]["runs"]["collect"].update(history_sha256=c[1]["runs"]["confirm"]["history_sha256"]),
            future=lambda c: c[2]["runs"]["profiles"]["snapshot"].update(
                history_sha256=c[3]["runs"]["fresh"]["history_sha256"]),
            foreign=lambda c: c[2]["runs"]["paired"]["device_selection"].update(
                history_key=c[2]["runs"]["profiles"]["device_selection"]["history_key"]),
            wrong_ranks=lambda c: c[2]["runs"]["paired"]["device_selection"].update(selected_ranks=[0]),
            source=lambda c: c[2]["runs"]["profiles"].update(source="cache"),
            cache=lambda c: c[3]["runs"]["profiles"].update(cache_count=1),
            stale=lambda c: c[3]["runs"]["profiles"]["previews"][0]["report"]["estimate"].update(profile_count=7),
            preview_write=lambda c: c[2]["runs"]["profiles"]["previews"][0].update(after="a" * 64),
            missing=lambda c: c[3]["runs"]["profiles"].pop("previews"),
            overwrite=lambda c: c[3]["runs"]["fresh"]["trial_traces"].pop(),
            duplicate=lambda c: c[2]["runs"]["fresh"].update(report_sha256=c[3]["runs"]["fresh"]["report_sha256"]),
        )

    def test_only_independent_runs_can_supply_first_batch_evidence(self):
        from benchmarks.check_probe_windows import _formal

        case = self.groups[0][0]["cases"][2]
        row = deepcopy(case["runs"]["pinned"])
        batch = row["stored"]["first_batch"]
        self.assertTrue(_formal(row, "pinned", case["steps"]))
        row["source"] = row["stored"]["source"] = "profiles"
        with self.assertRaisesRegex(ValueError, "first-batch"):
            _formal(row, "profiles", case["steps"])
        row["stored"]["first_batch"] = None
        self.assertTrue(_formal(row, "profiles", case["steps"]))
        row["source"] = row["stored"]["source"] = "manual"
        row["stored"]["first_batch"] = dict(batch, allocations=[0])
        with self.assertRaisesRegex(ValueError, "first allocation"):
            _formal(row, "pinned", case["steps"])

    def test_training_and_accounting_tampering(self):
        def include_imports(cases):
            row = cases[2]["runs"]["fresh"]
            row["stored"]["elapsed_s"] = row["wall_s"] - row["selection_s"] - row["startup_s"]["exit"]

        def omit_initialization(cases):
            row = cases[2]["runs"]["fresh"]
            row["stored"]["elapsed_s"] = fsum(row["startup_s"][key] for key in
                                              ("training", "before_validation", "validation"))

        self.reject(
            imports=include_imports,
            initialization=omit_initialization,
            omitted=lambda c: c.pop(),
            missing=lambda c: c[3]["runs"].pop("zero"),
            order=lambda c: c[3]["order"].reverse(),
            inputs=lambda c: c[2]["fixture"].update(train=c[3]["fixture"]["train"]),
            corpus=lambda c: c[0]["fixture"].update(corpus="0"*64),
            mismatch=lambda c: c[2]["runs"]["profiles"].update(optimizer_steps=42),
            schedule=lambda c: c[3]["runs"]["pinned"]["formal"].update(schedule="native"),
            batch=lambda c: c[2]["runs"]["zero"]["formal"]["cpu_samples"].pop(),
            quality=lambda c: c[3]["runs"]["fresh"]["validation"].update(loss=1.),
            selection=lambda c: c[2]["runs"]["profiles"].update(selection_s=0.),
            timing=lambda c: c[2]["runs"]["fresh"]["phases_s"].update(validation=0.),
            setup=lambda c: c[0]["runs"]["collect"].update(wall_s=1.),
            projection=lambda c: c[2]["runs"]["fresh"]["stored"].update(predicted_s=10.),
        )


if __name__ == "__main__":
    unittest.main()
