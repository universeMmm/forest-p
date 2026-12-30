"""The payback verifier must reconstruct decisions and charges from pre-run evidence."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks import check_probe_payback as audit
from benchmarks.check_qwen_series import _offline_package, _PACKAGE


class TargetTimingTests(unittest.TestCase):
    def test_charge_every_check_and_disallow_continuation_after_success(self):
        points = [dict(step=k, loss=loss, seconds=.25, elapsed_seconds=t, tokens=k * 8192, cpu_threads=4)
                  for k, loss, t in [(64, 2.9, 2.), (128, 2., 4.)]]
        q = dict(max_steps=512, target_loss=2.15, validate_every=64, trajectory=points,
                 reached=True, first_hit_step=128, first_hit_seconds=4., first_hit_tokens=128 * 8192,
                 validation_seconds=.5, training_with_validation_seconds=4.125)
        row = dict(steps=128, optimizer_steps=128, loss=2., quality=q, training_s=3.625, tokens=128 * 8192)
        with _offline_package(_PACKAGE):
            checks, total = audit._quality(row, 512, True)
            self.assertEqual(checks, {64: 2.9, 128: 2.})
            self.assertEqual(total, row["training_s"] + q["validation_seconds"])
            for change in (dict(validation_seconds=.25), dict(first_hit_seconds=2.),
                           dict(trajectory=points[1:]), dict(trajectory=[dict(points[0], loss=2.1), points[1]]),
                           dict(trajectory=[points[0], dict(points[1], seconds=3.)])):
                with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                    audit._quality(dict(row, quality=dict(q, **change)), 512, True)

    def test_missed_target_cannot_win_even_if_its_wall_time_is_shorter(self):
        with _offline_package(_PACKAGE):
            from benchmarks.run_probe_payback import ORDER
            rows = {n: dict(wall_s=12., first_hit_s=11., reached=True, selection_s=0., source="fixed") for n in ORDER}
            rows["joint"].update(reached=False, wall_s=4., first_hit_s=None)
            rows["two_median"].update(reached=False, wall_s=3., first_hit_s=None)
            rows["one"].update(source="measured", completed_candidates=2)
            rows["one_median"].update(source="budget", completed_candidates=1)
            rows["single"].update(wall_s=10., first_hit_s=9.)
            rows["cpu"].update(wall_s=11., first_hit_s=8.)
            case = dict(runs=rows)
            audit._compare(case, [dict(wall_s=6.), dict(wall_s=8.)])
            self.assertEqual(case["best_fixed"], "single")
            self.assertAlmostEqual(rows["one"]["gap_percent"], 20.)
            self.assertAlmostEqual(rows["one"]["first_hit_gap_percent"], 37.5)
            self.assertEqual(rows["one"]["dedicated_collection_s"], 6.)
            self.assertEqual(rows["cache"]["dedicated_collection_s"], 14.)
            self.assertIsNone(rows["two_median"]["gap_percent"])
            self.assertNotIn("two", case["paired"])
            self.assertFalse(case["paired"]["one"]["avoided_probe"])
            summary = audit._summaries([case])
            self.assertEqual(summary["one_median"]["partial"], 1)
            self.assertEqual(summary["two_median"]["missed"], 1)
            self.assertIsNone(summary["two_median"]["median_gap_percent"])


class ArchivedPaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(audit.__file__).with_name("probe-payback-m5.json").read_bytes())

    def rejected(self, mutate):
        data = deepcopy(self.data)
        mutate(data["cases"])
        with self.assertRaises(ValueError):
            audit.replay(data)

    def test_archive_reconstructs_all_fresh_decisions_and_no_duplicate_calibrations(self):
        result = audit.replay(self.data)
        self.assertEqual((result["training_runs"], result["calibration_runs"]), (50, 6))
        self.assertTrue(result["all_targets_reached"])
        self.assertLessEqual(result["max_validation_difference"], .0002)
        for case in result["fixed"] + result["targets"]:
            rows = case["runs"]
            self.assertEqual(rows["one_median"]["available"], 1)
            self.assertEqual(rows["one"]["cost_source"], "step_count")
            self.assertEqual(rows["cache"]["source"], "cache")
            self.assertEqual(rows["zero"]["completed_candidates"], 0)

    def test_prior_samples_cannot_be_substituted_or_credited_twice(self):
        self.rejected(lambda c: c[2]["runs"]["one_median"].update(snapshot=c[2]["runs"]["two"]["snapshot"]))
        self.rejected(lambda c: c[2]["runs"]["cache"]["cache"].update(cache_sha256="0" * 64))
        self.rejected(lambda c: c[1]["runs"]["confirm"].update(history_sha256=c[0]["runs"]["collect"]["history_sha256"]))
        self.rejected(lambda c: c[2]["runs"]["two"]["device_selection"]["plan"].update(cost_source="explicit"))
        self.rejected(lambda c: c[2]["runs"]["one_median"]["device_selection"]["plan"]["cost_prior"].update(runs=2))

    def test_reject_changed_worker_timings_trial_count_or_startup_cost(self):
        self.rejected(lambda c: c[2]["runs"]["joint"]["rank_seconds"][-1].pop())
        self.rejected(lambda c: c[2]["runs"]["joint"]["rank_seconds"][0].__setitem__(0, .00001))
        self.rejected(lambda c: c[2]["runs"]["cold"]["trial_traces"].pop())
        self.rejected(lambda c: c[3]["runs"]["cache"]["startup_s"].update(dispatch=400.))
        self.rejected(lambda c: c[2]["runs"]["single"]["formal"]["cpu_samples"].__setitem__(0, 1))

    def test_reject_spurious_early_stop_and_history_write(self):
        self.rejected(lambda c: c[5]["runs"]["single"]["quality"].update(first_hit_step=1))
        self.rejected(lambda c: c[5]["runs"]["joint"]["quality"]["trajectory"][0].update(loss=2.))
        self.rejected(lambda c: c[5]["runs"]["two_median"]["history_write"].update(status="invalid"))
        self.rejected(lambda c: c[5]["runs"]["zero"].update(optimizer_steps=1))
        self.rejected(lambda c: c[5]["fixture"].update(initial_weights="0" * 64))
        self.rejected(lambda c: c[5]["runs"]["cache"].update(history_count=99))

    def test_earlier_reported_hit_must_fit_the_timed_updates(self):
        def shorten(cases):
            quality = cases[5]["runs"]["joint"]["quality"]
            previous, final = quality["trajectory"][-2:]
            final["elapsed_seconds"] = previous["elapsed_seconds"] + final["seconds"] + .00001
            quality["first_hit_seconds"] = final["elapsed_seconds"]

        self.rejected(shorten)

    def test_reject_missing_or_reordered_launches(self):
        self.rejected(lambda c: c[7]["runs"].pop("zero"))
        self.rejected(lambda c: c[3]["order"].reverse())
        self.rejected(lambda c: c.pop())
