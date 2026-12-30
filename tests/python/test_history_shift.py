"""Paired real controls must constrain any claim about missed or wasted probes."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks import check_history_shift as check


class ReferenceTests(unittest.TestCase):
    def classify(self, fresh, direct):
        jobs = [dict(cold=dict(wall_s=f), zero=dict(wall_s=d)) for f, d in zip(fresh, direct, strict=True)]
        return check._reference(jobs, "wall_s")

    def test_disjoint_repeats_only_and_no_hindsight_vote(self):
        self.assertEqual(self.classify([1, 1.5], [2, 3]), "probe_faster")
        self.assertEqual(self.classify([2, 3], [1, 1.5]), "direct_faster")
        for first, second in (([1, 2], [2, 3]), ([1, 3], [2, 4]), ([2, 4], [1, 5])):
            self.assertEqual(self.classify(first, second), "overlap")

    def test_actual_admission_and_opportunity_are_separate(self):
        probe = dict(source="measured", completed_candidates=2)
        skip = dict(source="budget", completed_candidates=0)
        self.assertEqual(check._outcome(probe, "direct_faster"), "unprofitable_probe")
        self.assertEqual(check._outcome(skip, "direct_faster"), "avoided_probe")
        self.assertEqual(check._outcome(probe, "probe_faster"), "profitable_probe")
        self.assertEqual(check._outcome(skip, "probe_faster"), "missed_opportunity")
        self.assertEqual(check._outcome(probe, "overlap"), "inconclusive")
        self.assertEqual(check._outcome(dict(skip, completed_candidates=1), "probe_faster"), "partial")


class HistoryShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(check.__file__).with_name("history-shift-m5.json").read_bytes())

    def reject(self, change):
        data = deepcopy(self.data)
        change(data["cases"])
        with self.assertRaises(ValueError):
            check.replay(data)

    def test_replay_includes_every_timing_and_both_orders(self):
        report = check.replay(self.data)
        self.assertEqual((report["training_runs"], report["calibration_runs"], report["target_runs"]), (57, 3, 54))
        self.assertEqual(report["competition_runs"], 18)
        self.assertEqual(sum(report["hit_steps"].values()), 54)
        self.assertLessEqual(report["max_validation_difference"], .0002)
        for metric in ("end_to_end", "time_to_target"):
            table = report[metric]["methods"]
            for name in ("three", "three_median"):
                self.assertEqual(sum(table[name]["outcomes"].values()), 6)
                self.assertEqual(len(table[name]["repeat_spread_s"]), 3)
            self.assertEqual(table["zero"]["median_extra_vs_zero_s"], 0.)

    def test_reject_replaced_history_or_evidence(self):
        self.reject(lambda c: c[1]["runs"]["three"]["snapshot"].update(rows=2))
        self.reject(lambda c: c[1]["runs"]["three_median"]["device_selection"]["plan"]["cost_prior"].update(runs=1))
        self.reject(lambda c: c[0]["runs"]["third"].update(history_sha256=c[0]["runs"]["confirm"]["history_sha256"]))
        self.reject(lambda c: c[6]["runs"]["cache"]["snapshot"].update(cache_sha256="0"*64))
        self.reject(lambda c: c[1]["runs"]["three_median"]["history_write"].update(full_calibration=True))

    def test_reject_unequal_work_and_incomplete_stop(self):
        self.reject(lambda c: c[2]["fixture"].update(train="0"*64))
        self.reject(lambda c: c[5].update(seed=999))
        self.reject(lambda c: c[2]["order"].reverse())
        self.reject(lambda c: c[5]["runs"]["single"]["quality"].update(first_hit_seconds=0.))
        self.reject(lambda c: c[1]["runs"]["zero"].update(optimizer_steps=1))
        self.reject(lambda c: c[3]["runs"]["joint"]["quality"]["trajectory"][0].update(loss=0.))
        self.reject(lambda c: c.pop())

    def test_reject_unobserved_or_expired_competition(self):
        self.reject(lambda c: c[3]["runs"]["zero"]["environment"].pop("start"))
        self.reject(lambda c: c[4]["runs"]["cache"]["environment"]["end"].update(expired=True))
        self.reject(lambda c: c[3]["runs"]["three"]["environment"]["end"]["completed"].__setitem__(0, 0))
        self.reject(lambda c: c[1]["runs"]["single"]["environment"].update(start={}))
        self.reject(lambda c: c[3]["runs"]["cpu"]["environment"]["end"].update(elapsed_s=.001))
        self.reject(lambda c: c[4]["runs"]["zero"]["environment"]["after"].update(status="bogus"))
        self.reject(lambda c: c[3]["runs"]["three"]["environment"]["before"].update(seconds=179.))
        self.reject(lambda c: c[2]["runs"]["zero"].update(c[1]["runs"]["zero"]))
