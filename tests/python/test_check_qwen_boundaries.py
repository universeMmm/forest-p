"""Audit real and counterfactual batch writes without device or history access."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_installation import _offline_package
from benchmarks.check_qwen_boundaries import _PACKAGE, replay
from benchmarks.qwen_cluster import _digest


class BatchArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "benchmarks/qwen-boundaries-m5.json"
        cls.data = json.loads(path.read_bytes())

    def test_timings_include_checks_and_compare_each_policy_with_both_controls(self):
        with _offline_package(_PACKAGE), patch("forest_p._cpu_load.observe", side_effect=AssertionError), \
                patch("forest_p._experiment_store.recent", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            result = replay(self.data)
        self.assertEqual((result["training_runs"], result["scheduled_jobs"], result["comparisons"]),
                         (40, 12, 48))
        self.assertLessEqual(result["max_difference"], .0002)
        for arm in ("whole", "between", "control"):
            rows = [r for r in self.data["records"] if r["directory"] == arm]
            self.assertEqual(sorted(s for r in rows for s in r["seeds"]), list(range(52801, 52813)))
            self.assertAlmostEqual(sum(r["wall_s"] for r in rows), result["total_seconds"][arm])
        for g in result["groups"]:
            best = min(g["runs"][k]["seconds"] for k in ("control", "parallel"))
            for a in ("whole", "between"):
                self.assertAlmostEqual(g["gap_percent"][a], 100 * (g["runs"][a]["seconds"] / best - 1))
        for group in result["queue"] + result["groups"]:
            for report in group["runs"].values():
                process_times = [sum(phase.values()) for phase in report["process_phases"]]
                self.assertEqual(len(process_times), len(group["seeds"]))
                lower = max(process_times) if report["parallel"] else sum(process_times)
                self.assertGreaterEqual(report["seconds"], lower + report["plan_s"] + report["sampling_seconds"])

    def test_replay_does_not_import_torch_or_start_device_detection(self):
        class NoProbe:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("torch", "psutil"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoProbe(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError):
            for name in list(sys.modules):
                # Reload the planner and the factories that cache its RunEstimate type together.
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            replay(self.data)
            self.assertNotIn("forest_p", sys.modules)

    def test_endpoint_comparison_uses_only_the_same_executions(self):
        detail = replay(self.data)["evidence"]["between"]
        histories = [r["execution"]["history"] for r in self.data["records"] if r["directory"] == "between"]
        self.assertEqual(detail["saved"], sum(h["batches"] for h in histories))
        self.assertAlmostEqual(detail["sampling_seconds"], sum(h["sampling_seconds"] for h in histories))
        counterfactual = gains = excluded = 0
        for h in histories:
            a, b = (h["cpu_load"][k]["status"] for k in ("before", "after"))
            eligible = len(h["outcomes"]) if a == b and a in ("clear", "busy") else 0
            counterfactual += eligible
            gains += max(0, h["batches"] - eligible)
            excluded += max(0, eligible - h["batches"])
        self.assertEqual((detail["same_endpoints_saved"], detail["gained"], detail["excluded"]),
                         (counterfactual, gains, excluded))
        self.assertGreater(detail["middle_samples"], 0)

    def test_missing_misplaced_or_mistimed_readings_fail(self):
        for change in ("extra", "missing", "overlap", "short", "duration", "profile", "write"):
            data = deepcopy(self.data)
            report = data["records"][1]["execution"]
            h = report["history"]
            marks = h["cpu_load"]["between"]
            if change == "extra":
                marks.append(marks[0])
            elif change == "missing":
                marks.clear()
            elif change == "overlap":
                marks[0]["start_seconds"] = report["tasks"][0]["start_seconds"]
            elif change == "short":
                marks[0]["end_seconds"] = marks[0]["start_seconds"] + .001
            elif change == "duration":
                h["sampling_seconds"] += .1
            elif change == "profile":
                h["outcomes"][0]["profile"] = "clear"
            else:
                h["batches"] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data)

    def test_reject_pressure_outside_first_job_or_with_stalled_threads(self):
        for change in ("second", "workers", "expired", "idle", "missing", "late"):
            data = deepcopy(self.data)
            first = data["records"][0]
            pressure = first["pressure"]
            if change == "second":
                pressure["joined_s"] = first["wall_s"]
            elif change == "workers":
                data["workers"] = True
            elif change == "expired":
                pressure["end"]["expired"] = True
            elif change == "idle":
                pressure["end"]["completed"][0] = pressure["start"]["completed"][0]
            elif change == "missing":
                del first["pressure"]
            else:
                data["records"][3]["pressure"] = pressure
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data)

    def test_reject_merged_histories_wrong_controls_or_quality_shortcuts(self):
        for change in ("order", "contexts", "coverage", "seeds", "quality", "steps", "omit"):
            data = deepcopy(self.data)
            records = data["records"]
            if change == "order":
                records[2]["directory"] = "whole"
            elif change == "contexts":
                records[1]["plan"]["history"]["context"] = records[0]["plan"]["history"]["context"]
            elif change == "coverage":
                plan = records[1]["plan"]
                del plan["history"]["seal"]
                plan["history"]["coverage"][0]["needed"] = 99
                plan["history"]["seal"] = _digest(plan)
            elif change == "seeds":
                records[-1]["seeds"][0] += 1
            elif change == "quality":
                data["quality"]["52801"].pop()
            elif change == "steps":
                data["settings"]["steps"]["first"] += 1
            else:
                records.pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data)
