"""Audit the recency comparison with real reports and synthetic clock edges."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_recency import _visible, _window, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


class PlanningClockTests(unittest.TestCase):
    def test_filter_inclusive_expiry_and_keep_other_profiles_isolated(self):
        rows = [(20., "busy", "older"), (29., "clear", "unrelated"),
                (30., "busy", "first"), (30., "busy", "second")]
        profiles, expired = _visible(rows, "busy", (39., 40.), 10.)
        self.assertEqual(dict(profiles), {"busy": ["second", "first"]})
        self.assertEqual(expired, 1)
        at_deadline, count = _visible(rows, "busy", (40., 40.), 10.)
        self.assertEqual(at_deadline, profiles)
        self.assertEqual(count, expired)
        after, count = _visible(rows, "busy", (40.001, 41.), 10.)
        self.assertEqual((dict(after), count), ({}, 3))
        self.assertEqual(len(rows), 4)

    def test_refuse_ambiguous_windows_future_writes_and_reversed_clocks(self):
        rows = [(50., "clear", "one")]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            _visible(rows, "clear", (60., 60.01), 10.)
        with self.assertRaisesRegex(ValueError, "Future"):
            _visible(rows, "clear", (49., 51.), 10.)
        for window in (None, [], [.1], [True, 8.], [4., 3.], [0., 12.], [0., float("inf")]):
            with self.subTest(window=window), self.assertRaises(ValueError):
                _window(window, 0., 10.)


class RecencyArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _load(Path(__file__).resolve().parents[2] / "benchmarks/qwen-recency-m5.json")

    def test_offline_replay_never_reads_live_state_and_reconstructs_complete_study(self):
        class NoNative:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"sqlite3", "torch", "transformers", "peft", "psutil"}:
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoNative(), *sys.meta_path]), \
                patch("time.time", side_effect=AssertionError), patch("subprocess.run", side_effect=AssertionError):
            for name in tuple(sys.modules):
                if name == "forest_p" or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            result = replay(self.raw)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual((result["training_runs"], result["scheduled_jobs"], result["comparisons"]), (34, 18, 40))
        self.assertLessEqual(result["max_difference"], .0002)
        self.assertEqual(len(result["groups"]), 2)
        collection = [r for r in self.raw["records"] if r["arm"].startswith("collect_")]
        self.assertEqual(len(collection), 8)
        self.assertAlmostEqual(result["collection_seconds"], sum(r["wall_s"] for r in collection))
        for group in result["groups"]:
            runs = group["runs"]
            best = min(runs[a]["seconds"] for a in ("parallel", "fresh", "series"))
            self.assertEqual(best, runs[group["best"]]["seconds"])
            for arm in ("recent", "expired"):
                self.assertAlmostEqual(group["gap_percent"][arm], 100 * (runs[arm]["seconds"]/best - 1))
                self.assertEqual(len(runs[arm]["sessions"]), 2)
                self.assertIs(runs[arm]["execution_gap_vs_forecast_percent"] is None,
                              runs[arm]["fallback"] is not None)
            self.assertEqual(runs["expired"]["visible_entries"], 0)
            self.assertIsNone(runs["expired"]["decision"])
            self.assertEqual(runs["expired"]["fallback"], "no_estimate")
            for name, run in runs.items():
                for session in run["sessions"]:
                    if run["series"]:
                        self.assertIsNone(session["launch_s"])
                        self.assertIsNone(session["exit_and_dispatch_s"])
                        continue
                    total = session["launch_s"] + sum(session["phases"].values()) + session["exit_and_dispatch_s"]
                    self.assertAlmostEqual(total, session["callback_s"], msg=name)
        for arm, totals in result["overall"].items():
            self.assertEqual(totals["planned"] + totals["manual"], 2)
            for name, cost in totals["seconds"].items():
                self.assertAlmostEqual(cost, sum(r["wall_s"] for r in self.raw["records"] if r["arm"] == name))
            self.assertEqual(totals["worst_gap_percent"], max(g["gap_percent"][arm] for g in result["groups"]))

    def test_newer_sealed_plan_age_must_fit_both_clock_bounds(self):
        raw = deepcopy(self.raw)
        for row in raw["records"]:
            if row["kind"] != "auto":
                continue
            plan = row["plan"]
            info = plan["history"]
            del info["seal"]
            info["window"] = dict(max_age_seconds=row["max_age_seconds"], newest_age_seconds=0., revision="e" * 64)
            info["seal"] = _digest(plan)
        with self.assertRaisesRegex(ValueError, "Reported age outside"):
            replay(raw)

    def test_detect_contaminated_histories_and_modifications(self):
        # The second block executes its controls before collection and
        # deliberately attempts the short-lived copy before the normal one.
        wrong = "0" * 64
        records = self.raw["records"]
        for index, path, value in (
            (0, ("commit_s",), -1.),
            (0, ("window_s",), [8., 1.]),
            (1, ("max_age_seconds",), .05),
            (1, ("pressure", "end", "expired"), True),
            (2, ("seeds", 0), 12345),
            (3, ("output_digest",), wrong),
            (4, ("input_digest",), _digest([])),
            (4, ("plan", "history", "forecast", "seconds"), .5),
            (4, ("plan_s",), 0.),
            (4, ("plan_window_s",), records[1]["window_s"]),
            (5, ("input_digest",), records[4]["output_digest"]),
            (5, ("plan", "history", "status"), "hit"),
            (5, ("wall_s",), .01),
            (6, ("input_digest",), records[3]["output_digest"]),
            (6, ("execution", "tasks", 0, "attempts", 0, "result", "run", "report", "training_seconds"), 999.),
            (7, ("execution", "tasks", 0, "attempts", 0, "result", "run", "report", "validation_loss"), 100.),
            (8, ("execution", "series", "cleanup_seconds"), -1.),
            (12, ("input_digest",), records[11]["output_digest"]),
            (17, ("arm",), "expired"),
        ):
            with self.subTest(index=index, path=path), self.assertRaises(ValueError):
                raw = deepcopy(self.raw)
                obj = raw["records"][index]
                for field in path[:-1]:
                    obj = obj[field]
                obj[path[-1]] = value
                replay(raw)
