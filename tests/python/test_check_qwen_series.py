"""Recompute Qwen job and process boundaries, paired quality, time and memory summaries."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_series import compare, replay


class SeriesArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/qwen-series-m5.json").read_bytes())

    def test_offline_replay_without_devices_or_model(self):
        class NoProbes:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("torch", "psutil", "transformers", "peft"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoProbes(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError):
            for name in list(sys.modules):
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            result = replay(self.data)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual((result["training_runs"], result["processes"], result["scheduled_jobs"],
                          result["comparisons"]), (32, 24, 8, 48))
        self.assertLessEqual(result["max_difference"], .0002)

    def test_parent_wall_time_and_sampled_peaks_by_load(self):
        report = replay(self.data)
        for label, indices in (("overall", range(4)), ("normal", (0, 3)), ("pressure", (1, 2))):
            part = report[label]
            for arm, total in part["seconds"].items():
                rows = [r for r in self.data["records"] if r["arm"] == arm and r["index"] in indices]
                self.assertAlmostEqual(total, sum(r["wall_s"] for r in rows))
                self.assertEqual(part["peak_sampled_rss_bytes"][arm], max(r["sampled_peak_rss_bytes"] for r in rows))
            t = part["seconds"]
            self.assertAlmostEqual(part["reuse_vs_inline_saved_percent"], 100 * (1 - t["reuse"] / t["inline"]))
        for g in report["groups"]:
            baseline = min(g["runs"][a]["seconds"] for a in ("fresh", "parallel"))
            for arm in ("inline", "reuse"):
                row = g["runs"][arm]
                self.assertEqual(row["base_loads"], 1 if arm == "reuse" else 2)
                self.assertAlmostEqual(g["gap_percent"][arm], 100 * (row["seconds"] / baseline - 1))
                self.assertEqual(len(g["exact"][arm]), 2)

    def test_reject_inconsistent_process_and_job_data(self):
        for path, value in (
            ((0, "rss_samples"), 0), ((0, "sampled_peak_rss_bytes"), True), ((0, "rss_samples"), 100000),
            ((0, "processes", 1, "start_s"), 0), ((0, "processes", 0, "device"), "cpu"),
            ((1, "processes", 0, "report", "jobs", 1, "start_s"), 0),
            ((1, "processes", 0, "report", "jobs", 0, "seed"), 1),
            ((1, "processes", 0, "report", "jobs", 0, "report", "phase_seconds", "loading"), .1),
            ((1, "processes", 0, "report", "jobs", 0, "report", "validation_loss"), 6.),
            ((1, "processes", 0, "report", "jobs", 0, "report", "contract", "initial_adapter_sha256"), "e"*64),
            ((2, "processes", 0, "status"), 1), ((2, "processes", 0, "report", "peak_rss_bytes"), 0),
            ((3, "processes", 0, "report", "base_loads"), 2),
            ((3, "processes", 0, "report", "reuse"), False), ((4, "pressure"), {}),
        ):
            data = deepcopy(self.data)
            row = data["records"]
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(data)

    def test_require_complete_comparisons_in_protocol_order(self):
        for key, value in (("complete", False), ("quality", {}), ("errors", ["crash"]), ("workers", 7),
                           ("records", list(reversed(self.data["records"])))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(dict(self.data, **{key: value}))

    def test_repetitions_use_the_same_tasks_and_never_add_parallel_job_times(self):
        pilot = json.loads((Path(__file__).resolve().parents[2] /
                            "benchmarks/qwen-series-pilot-m5.json").read_bytes())
        result = compare(pilot, self.data)
        self.assertEqual((result["training_runs"], result["scheduled_jobs"]), (64, 8))
        self.assertEqual((result["within_round_comparisons"], result["between_round_comparisons"]), (96, 32))
        summary = result["overall"]
        self.assertNotIn("parallel", summary["serial_phase_seconds"])
        for arm, phases in summary["serial_phase_seconds"].items():
            self.assertAlmostEqual(sum(phases.values()), summary["seconds"][arm])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare(pilot, pilot)
        changed = deepcopy(pilot)
        changed["settings"]["model_sha256"] = "1"*64
        with self.assertRaisesRegex(ValueError, "settings"):
            compare(changed, self.data)
