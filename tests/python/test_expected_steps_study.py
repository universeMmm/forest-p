"""Replay the real study and reject leaked priors and incomplete controls."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks import check_expected_steps as audit


class StepStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(audit.__file__).with_name("expected-steps-m5.json").read_bytes())

    def reject(self, edit):
        data = deepcopy(self.data)
        edit(data["cases"])
        with self.assertRaises(ValueError):
            audit.replay(data)

    def test_full_comparisons_use_earlier_independent_seeds(self):
        report = audit.replay(self.data)
        self.assertTrue(report["complete"] and report["all_targets_reached"])
        self.assertEqual([report[k] for k in ("training_runs", "prior_runs", "held_out_runs")], [23, 3, 20])
        self.assertLessEqual(report["max_validation_difference"], .0002)
        for job in report["cases"]:
            prior = job["forecast"]
            observed = [r["seed"] for r in prior["observations"]]
            self.assertEqual(observed, [54901, 54902] if job["group"] == "short" else [54921])
            self.assertNotIn(job["seed"], observed)
            self.assertEqual(job["runs"]["cold"]["completed_candidates"], 2)
            self.assertEqual(job["runs"]["zero"]["completed_candidates"], 0)
            self.assertEqual(job["runs"]["forecast"]["completed_candidates"], 0 if job["group"] == "short" else 2)
            for field in ("end_to_end", "time_to_target"):
                metric = "wall_s" if field == "end_to_end" else "first_hit_s"
                self.assertAlmostEqual(job[field]["forecast_saving_s"],
                                       job["runs"]["zero"][metric] - job["runs"]["forecast"][metric])

    def test_reject_same_seed_self_report_or_reordered_input(self):
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["quality_prior"]["observations"][0]
                    .update(seed=rows[2]["seed"]))
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["quality_prior"]["observations"][0]
                    .update(sha256=rows[2]["runs"]["zero"]["report_sha256"]))
        self.reject(lambda rows: rows[0]["runs"]["single"].update(report_sha256="1"*64))
        self.reject(lambda rows: rows[1]["fixture"].update(train=rows[0]["fixture"]["train"]))
        self.reject(lambda rows: rows[2]["fixture"].update(initial_weights=rows[0]["fixture"]["initial_weights"]))
        self.reject(lambda rows: rows.reverse())
        self.reject(lambda rows: rows[3]["runs"].update(cold=rows[2]["runs"]["cold"]))

    def test_reject_hindsight_budget_and_changed_decision(self):
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["quality_prior"].update(expected_steps=512))
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["device_selection"]["plan"].update(expected_steps=512))
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["device_selection"].update(steps=48))
        self.reject(lambda rows: rows[2]["runs"]["cold"].update(quality_prior=rows[2]["runs"]["forecast"]["quality_prior"]))
        self.reject(lambda rows: rows[5]["runs"]["forecast"]["device_selection"]["plan"].update(completed_candidates=0))

    def test_reject_wrong_quality_costs_and_history(self):
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["history_write"].update(status="recorded"))
        self.reject(lambda rows: rows[2]["runs"]["forecast"]["quality"]["trajectory"][0].update(loss=1.))
        self.reject(lambda rows: rows[4]["runs"]["single"]["quality"]["trajectory"].pop(0))
        self.reject(lambda rows: rows[6]["runs"]["cold"]["rank_seconds"][0].pop())
        self.reject(lambda rows: rows[2]["runs"]["cold"].update(wall_s=1.))
        self.reject(lambda rows: rows[3]["runs"]["joint"]["quality"].update(training_with_validation_seconds=0.))

    def test_admission_separate_from_speed_and_unavailable_when_ambiguous(self):
        def row(time, joint=False, probe=False):
            return dict(wall_s=time, reached=True, devices=["mps", "cpu"] if joint else ["mps"],
                        source="measured" if probe else "budget", completed_candidates=2 if probe else 0)
        rows = dict(single=row(5.), joint=row(3., True), zero=row(5.), cold=row(4., True, True),
                    forecast=row(5.))
        compare = lambda: audit._comparison(rows, "wall_s")
        self.assertEqual(compare()["admission"], "missed_opportunity")
        rows["forecast"] = row(7., False, True)
        self.assertEqual(compare()["admission"], "admitted_opportunity")
        self.assertEqual(compare()["forecast_saving_s"], -2.)
        rows["cold"] = row(4., False, True)
        self.assertEqual(compare()["admission"], "inconclusive")
        rows["cold"]["wall_s"] = 6.
        self.assertEqual(compare()["admission"], "unprofitable_probe")
        rows["forecast"] = row(5.)
        self.assertEqual(compare()["admission"], "avoided_probe")
        rows["forecast"]["completed_candidates"] = 1
        self.assertEqual(compare()["admission"], "inconclusive")
        rows["cold"]["reached"] = False
        self.assertIsNone(compare()["cold_saving_s"])
        self.assertIsNone(compare()["gaps_percent"]["cold"])
