"""Separate placement errors, timing spread and the cost of collecting evidence."""
from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_payback import _group, _projection, _summary, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_payback import HORIZONS
from benchmarks.summarize_qwen_trials import _load


def group(placement, seconds, *, fallback=None, priced=("fresh", "series", "parallel")):
    controls = dict(fresh=(8., 12.), series=(7., 5.), parallel=(3., 13.))
    fixed = {name: [dict(seconds=t) for t in times] for name, times in controls.items()}
    auto = dict(seconds=seconds, fallback=fallback, placement=placement, plan_s=.2, rejected_s=0.,
                selected="independent" if placement == "parallel" else placement,
                reference_estimates_seconds={name: 1. for name in priced})
    return _group((1, 2), fixed, auto)


class PaybackTests(unittest.TestCase):
    def test_repeat_median_is_the_control_even_if_one_run_is_much_faster(self):
        g = group("parallel", 4.)
        self.assertEqual(g["best"], "series")
        self.assertEqual(g["controls"]["parallel"],
                         dict(seconds=[3., 13.], median_seconds=8., span_seconds=10., span_percent=125.))
        self.assertEqual(g["priced_placements"], 3)
        self.assertTrue(g["misselected"])
        self.assertTrue(g["misselected_among_priced"])
        self.assertAlmostEqual(g["placement_gap_percent"], 100 / 3)
        self.assertEqual(g["timing_gap_percent"], -50.)
        self.assertAlmostEqual(g["gap_percent"], -100 / 3)

    def test_coverage_and_ranking_errors_are_separate(self):
        only = group("parallel", 8., priced=("parallel",))
        partial = group("parallel", 8., priced=("fresh", "parallel"))
        self.assertIsNone(only["misselected_among_priced"])
        self.assertIs(partial["misselected_among_priced"], False)
        summary = _summary([only, partial], 12.)
        self.assertEqual(summary["comparable"], 2)
        self.assertEqual(summary["misselected"], 2)
        self.assertEqual(summary["multiple_priced"], 1)
        self.assertEqual(summary["compared_among_priced"], 1)
        self.assertEqual(summary["misselected_among_priced"], 0)
        with self.assertRaisesRegex(ValueError, "verified estimate"):
            group("series", 6., priced=("parallel", "fresh"))

    def test_manual_fallback_counts_in_elapsed_time_and_never_as_an_automatic_choice(self):
        manual = group("series", 12., priced=(), fallback="no_estimate")
        self.assertIsNone(manual["misselected"])
        result = _summary([group("series", 5.), manual], 16.)
        self.assertEqual((result["planned"], result["manual"], result["adoption_percent"]), (1, 1, 50.))
        self.assertEqual(result["automatic_choices"], {"series": 1})
        self.assertEqual(result["executed"], {"series": 2})
        self.assertEqual(result["seconds"], dict(fresh=20., series=12., parallel=16., auto=17.))
        self.assertEqual(result["auto_with_collection_seconds"], 33.)
        self.assertEqual(result["worst_gap_percent"], 100.)
        self.assertAlmostEqual(result["median_gap_percent"], 100 * (17 / 12 - 1))

    def test_unmatched_schedule_is_not_scored_as_a_fixed_placement(self):
        g = group("split_serial", 10.)
        for key in ("placement_gap_percent", "timing_gap_percent", "misselected", "misselected_among_priced"):
            self.assertIsNone(g[key])
        self.assertAlmostEqual(g["gap_percent"], 100 * (10 / 6 - 1))

    def test_collection_is_charged_once_and_break_even_is_inclusive(self):
        projected = _projection(30., 26., 2, 10.)
        self.assertEqual(projected["mean_saved_seconds"], 2.)
        self.assertEqual(projected["break_even_groups"], 5)
        self.assertEqual(projected["projections"], [
            dict(groups=n, net_saved_seconds=2*n - 10., recovered=n >= 5) for n in HORIZONS])
        self.assertEqual(_projection(30., 26., 2, 10.01)["break_even_groups"], 6)
        for auto in (30., 32.):
            losing = _projection(30., auto, 2, 10.)
            self.assertIsNone(losing["break_even_groups"])
            self.assertFalse(any(p["recovered"] for p in losing["projections"]))


class PaybackArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _load(Path(__file__).resolve().parents[2] / "benchmarks/qwen-payback-m5.json")

    def test_offline_replay_projects_costs_from_collection_only(self):
        class NoTraining:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"sqlite3", "torch", "transformers", "peft", "psutil"}:
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoTraining(), *sys.meta_path]), \
                patch("time.time", side_effect=AssertionError), patch("subprocess.run", side_effect=AssertionError):
            for name in tuple(sys.modules):
                if name == "forest_p" or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            result = replay(self.raw)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual((result["training_runs"], result["scheduled_jobs"], result["comparisons"]), (45, 21, 84))
        self.assertLessEqual(result["max_difference"], .0002)
        records = self.raw["records"]
        cost = sum(row["wall_s"] for row in records[6:15])
        self.assertEqual(result["collection_seconds"], cost)
        self.assertEqual(len(result["groups"]), 2)
        for index, group in enumerate(result["groups"], 1):
            auto = group["auto"]
            estimates = auto["reference_estimates_seconds"]
            self.assertEqual(set(estimates), {"series", "parallel", "fresh"})
            self.assertEqual((group["priced_placements"], auto["placement"]), (3, "parallel"))
            for key, control in group["controls"].items():
                times = [r["wall_s"] for r in records if r["index"] == index and r["arm"] == key]
                self.assertEqual(control["seconds"], times)
                self.assertEqual(control["median_seconds"], median(times))
            for name, reference in (("single", "fresh"), ("series", "series")):
                report = auto["projected_before_execution"][name]
                self.assertEqual((report["baseline"], report["selected"], report["status"]),
                                 (name, "independent", "measured"))
                self.assertEqual((report["repetitions"], report["acquisition_seconds"]), (20, cost))
                self.assertEqual(report["selected_forecast"], auto["forecast"])
                saving = estimates[reference] - estimates["parallel"]
                floor = report["baseline_forecast"]["low_seconds"] - auto["forecast"]["high_seconds"]
                self.assertAlmostEqual(report["point"]["net_seconds"], 20 * saving - cost)
                self.assertAlmostEqual(report["conservative"]["net_seconds"], 20 * floor - cost)
        overall = result["overall"]
        self.assertEqual((overall["planned"], overall["manual"], overall["compared_among_priced"]), (2, 0, 2))
        auto_time = sum(row["wall_s"] for row in records[15:17])
        self.assertEqual(overall["auto_with_collection_seconds"], cost + auto_time)
        fresh = sum(row["wall_s"] for row in records if row["arm"] == "fresh") / 2
        for n, projection in zip(HORIZONS, result["payback"]["fresh"]["projections"], strict=True):
            self.assertEqual(projection["groups"], n)
            self.assertAlmostEqual(projection["net_saved_seconds"], (fresh - auto_time) * n / 2 - cost)

    def test_even_a_resealed_plan_must_reference_the_same_collected_copy(self):
        raw = deepcopy(self.raw)
        plan = raw["records"][16]["plan"]
        history = plan["history"]
        del history["seal"]
        history["window"]["revision"] = "e" * 64
        history["seal"] = _digest(plan)
        with self.assertRaisesRegex(ValueError, "Unequal history copy revisions"):
            replay(raw)

    def test_reject_contaminated_histories_changed_controls_and_post_hoc_horizons(self):
        records = self.raw["records"]
        for path, value in (
            (("horizons", 4), 25),
            (("records", 1, "seeds", 0), 53501),
            (("records", 6, "input_digest"), records[5]["output_digest"]),
            (("records", 11, "commit_s"), -1.),
            (("records", 13, "pressure", "end", "expired"), True),
            (("records", 15, "plan", "history", "forecast", "seconds"), .5),
            (("records", 16, "input_digest"), records[15]["output_digest"]),
            (("records", 17, "input_digest"), records[5]["output_digest"]),
            (("records", 18, "wall_s"), .1),
            (("records", 19, "execution", "series", "cleanup_seconds"), -1.),
            (("records", 22, "arm"), "series"),
            (("quality", "53518", 0, "quality_ok"), False),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                raw = deepcopy(self.raw)
                obj = raw
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                replay(raw)
