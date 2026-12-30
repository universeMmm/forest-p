"""Audit the archived Qwen confirmation intervals without executing any jobs."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks import check_qwen_confirmation as check
from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import _load


ARCHIVE = Path(__file__).resolve().parents[2] / "benchmarks/qwen-reuse-m5.json"


class ConfirmationArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _load(ARCHIVE)

    def test_automatic_requests_match_their_own_fixed_controls(self):
        before = _digest(self.raw)
        audit = check.replay(self.raw)
        self.assertEqual(_digest(self.raw), before)
        self.assertEqual((audit["training_runs"], audit["comparisons"], audit["requests"]), (77, 120, 6))
        self.assertEqual(audit["resume"], self.raw["resume"])
        self.assertEqual((audit["pending"], audit["could_beat_selected"], audit["fixed_within_interval"]), (1, 0, 0))
        self.assertIn("Offline interval check", audit["scope"])
        self.assertIn("never enter the decision", audit["scope"])
        groups = audit["groups"]
        self.assertEqual([g["coverage"]["samples"] for g in groups], [3, 4, 5, 5, 5, 1])
        self.assertEqual(sum(g["fixed_parallel"]["before_reuse"] for g in groups), 3)
        for index, group in enumerate(groups, 1):
            rows = [r for r in self.raw["records"] if r["index"] == index]
            reuse, = [r for r in rows if r["arm"] == "reuse"]
            fixed, = [r for r in rows if r["arm"] == "parallel"]
            control = group["fixed_parallel"]
            self.assertEqual((group["seeds"], group["label"], control["label"]),
                             (fixed["seeds"], reuse["label"], fixed["label"]))
            self.assertEqual(control["before_reuse"], rows.index(fixed) < rows.index(reuse))
            self.assertEqual(control["execution_seconds"], fixed["execution"]["makespan_seconds"])
            self.assertEqual(control["wall_seconds"], fixed["wall_s"])
            self.assertEqual(group["coverage"]["assignments"], {"first": ["cpu"], "second": ["mps"]})
        self.assertEqual(groups[1]["fixed_parallel"]["history_status"], "cpu_load_changed")
        for group in groups[:-1]:
            self.assertTrue(group["coverage"]["eligible"])
            self.assertIsNone(group["confirmation"])
            self.assertIsNone(group["fixed_parallel"]["within_interval"])

    def test_last_request_would_need_more_than_a_single_in_range_sample_to_beat_series(self):
        last = check.replay(self.raw)["groups"][-1]
        advice, control = last["confirmation"], last["fixed_parallel"]
        self.assertEqual((last["seeds"], advice["reason"], advice["selected"]),
                         ([53628, 53629], "timing_changed", "series"))
        self.assertEqual(advice["assignments"], last["coverage"]["assignments"])
        self.assertAlmostEqual(advice["sample_seconds"], 28.816578167)
        self.assertAlmostEqual(advice["selected_seconds"], 22.895710584)
        lo, hi = advice["compatible_seconds"]
        self.assertAlmostEqual(lo, 24.494091442)
        self.assertAlmostEqual(hi, 33.139064892)
        self.assertAlmostEqual(advice["median_seconds"][0], 26.655334804)
        self.assertAlmostEqual(advice["median_seconds"][1], 30.977821530)
        self.assertIs(advice["can_beat_selected"], False)
        self.assertAlmostEqual(control["execution_seconds"], 21.106410291)
        self.assertIs(control["within_interval"], False)

    def test_only_the_executor_duration_affects_the_range_check(self):
        # Vary a comparison input after verification. Neither wall time nor
        # the fixed duration can influence advice drawn from the sealed plan.
        group = check.verify_reuse(self.raw)["groups"][-1]
        plan, = [r["plan"] for r in self.raw["records"] if r["label"] == group["runs"]["reuse"]["label"]]
        with check._offline_package(check._PACKAGE):
            original = check._group(group, plan)["confirmation"]
            control = group["runs"]["parallel"]
            control["seconds"] = 100.
            for seconds in original["compatible_seconds"]:
                control["execution_s"] = seconds
                result = check._group(group, plan)
                self.assertEqual(result["confirmation"], original)
                self.assertIs(result["fixed_parallel"]["within_interval"], True)
            control["execution_s"] = original["compatible_seconds"][0] - .1
            self.assertIs(check._group(group, plan)["fixed_parallel"]["within_interval"], False)

    def test_untrusted_measurements_must_pass_the_original_replay_first(self):
        raw = deepcopy(self.raw)
        plan = raw["records"][36]["plan"]
        del plan["history"]["seal"]
        plan["history"]["observations"][0]["seconds"] *= .5
        plan["history"]["seal"] = _digest(plan)
        for invalid in (raw, dict(self.raw, complete=False), dict(self.raw, quality={})):
            with patch.object(check, "_group", side_effect=AssertionError), self.assertRaises(ValueError):
                check.replay(invalid)

    def test_cli_is_read_only_and_needs_no_training_dependencies(self):
        class NoTraining:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"torch", "transformers", "peft", "psutil", "sqlite3"}:
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoTraining(), *sys.meta_path]), \
                patch("time.time", side_effect=AssertionError), patch("subprocess.run", side_effect=AssertionError):
            for name in tuple(sys.modules):
                if name == "forest_p" or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            results = []
            for args in ([], ["--input", str(ARCHIVE)]):
                with redirect_stdout(StringIO()) as output:
                    check.main(args)
                results.append(json.loads(output.getvalue()))
                self.assertNotIn("forest_p", sys.modules)
            self.assertEqual(results[0], results[1])
