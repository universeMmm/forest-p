"""Archive-only accounting for selected workers and their matched zero-budget controls."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import unittest

from benchmarks import analyze_selection_errors as analysis


class SelectionErrorArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(analysis.__file__)
        cls.report = analysis.replay()
        cls.rows = cls.report["observations"]
        cls.direct = json.loads(cls.path.with_name("direct-reuse-m5.json").read_bytes())

    def test_sources_coverage_and_exclusions(self):
        report = self.report
        self.assertEqual(len(report["sources"]), 8)
        total = 0
        for name, meta in report["sources"].items():
            raw = self.path.with_name(name).read_bytes()
            self.assertEqual(meta["sha256"], sha256(raw).hexdigest())
            self.assertEqual(meta["count"], sum(name == row["study"] + "-m5.json" for row in self.rows))
            total += sum(len(case["runs"]) for case in json.loads(raw)["cases"])
        self.assertEqual(sum(report["exclusions"].values()) + len(self.rows), total)
        self.assertEqual(report["exclusions"]["partial"], 8)
        self.assertEqual(len(self.rows), 44)
        self.assertEqual(len({(r["study"], r["seed"], r["arm"]) for r in self.rows}), 44)
        self.assertEqual(report["stats"]["all"]["seeds"], 18)
        self.assertEqual(report["matching_key"]["all"]["count"], 34)
        self.assertEqual({r["study"] for r in self.rows if not r["same_history_key"]}, {"probe-windows"})
        self.assertLessEqual(report["max_validation_difference"], .0002)

    def test_observed_worker_interval_is_distinct_from_the_later_fixed_pair(self):
        first = next(x for x in self.rows if x["seed"] == 55511)
        raw = self.direct["cases"][2]["runs"]
        measured, zero = raw["fresh"], raw["zero"]
        candidate = measured["device_selection"]["candidates"][-1]
        forecast = candidate["step_seconds"][0] + 511 * median(candidate["step_seconds"][1:])
        self.assertAlmostEqual(first["loop_error_s"], measured["training_s"] - forecast)
        remaining = measured["stored"]["elapsed_s"] - measured["training_s"]
        self.assertAlmostEqual(first["nonloop_error_s"], remaining - candidate["setup_seconds"])
        self.assertAlmostEqual(first["wall_saving_s"], zero["wall_s"] - measured["wall_s"])
        self.assertGreater(first["before_selection_s"], 0)
        self.assertLess(first["wall_saving_s"], 0)
        controls = self.report["manual_controls"]
        self.assertEqual(len(controls), 4)
        self.assertAlmostEqual(controls[0]["observed_wall_s"], raw["pinned"]["wall_s"] - raw["paired"]["wall_s"])
        self.assertNotAlmostEqual(controls[0]["observed_wall_s"], first["wall_saving_s"])
        self.assertGreater(controls[0]["history_midpoint_s"], 0)
        self.assertEqual(controls[0]["reuse_source"], "budget")
        self.assertEqual(controls[0]["reuse_reason"], "profile_disagreement")

    def test_totals_keep_selection_and_extra_charges_separate(self):
        for r in self.rows:
            self.assertAlmostEqual(r["elapsed_error_s"], r["loop_error_s"] + r["nonloop_error_s"])
            self.assertAlmostEqual(r["projected_saving_s"], r["predicted_loop_saving_s"] + r["predicted_nonloop_saving_s"])
            self.assertAlmostEqual(r["before_selection_s"], r["loop_saving_s"] + r["nonloop_saving_s"] + r["other_saving_s"])
            self.assertAlmostEqual(r["wall_saving_s"], r["before_selection_s"] - r["selection_extra_s"])
        stats = self.report["stats"]
        self.assertEqual(stats["all"]["larger_loop_error"], 42)
        for source, expected in (("measured", (11, 8, 1)), ("cache", (4, 1, 1))):
            joint = stats[source]["joint"]
            self.assertEqual((joint["count"], joint["before_selection_wins"], joint["net_wins"]), expected)
        matched = self.report["matching_key"]["measured"]["joint"]
        self.assertEqual((matched["count"], matched["before_selection_wins"], matched["net_wins"]), (10, 7, 1))

    def test_reject_mismatched_control_clock_cost_and_step_counts(self):
        for edit in (
            lambda r: r["fresh"]["stored"].update(steps=128),
            lambda r: r["fresh"]["stored"].update(elapsed_s=1.),
            lambda r: r["fresh"]["stored"].update(predicted_s=True),
            lambda r: r["fresh"]["device_selection"]["candidates"][-1].update(root_cost_seconds=2.),
            lambda r: r["fresh"]["device_selection"]["candidates"][-1].update(median_step_seconds=.01),
            lambda r: r["fresh"]["startup_s"].update(exit=float("nan")),
            lambda r: r["fresh"].update(source="manual"),
            lambda r: r["zero"].update(tokens=7),
            lambda r: r["zero"].update(devices=["cpu"]),
            lambda r: r["zero"].update(loss=1., validation=dict(r["zero"]["validation"], loss=1.)),
            lambda r: r.pop("fresh"),
        ):
            data = deepcopy(self.direct)
            edit(data["cases"][2]["runs"])
            with self.subTest(line=edit.__code__.co_firstlineno), self.assertRaises(ValueError):
                analysis._read_study("direct-reuse", data, Counter(), [])

    def test_standalone_cli_and_optimized_interpreter(self):
        def run(*options):
            return subprocess.check_output([sys.executable, "-B", "-S", "-O", str(self.path), *options], text=True)
        self.assertEqual(json.loads(run()), self.report)
        self.assertEqual(run("--summary").strip(), analysis.summary(self.report))
