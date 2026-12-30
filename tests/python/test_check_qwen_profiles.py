"""Exercise decision provenance and end-to-end accounting without training."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from benchmarks.check_qwen_profiles import replay
from benchmarks.run_qwen_profiles import _automatic


class DispatchTests(unittest.TestCase):
    def dispatch(self, decisions, errors):
        store = Mock()
        store.plan.side_effect = [dict(selected=k) for k in decisions]
        store.execute.side_effect = errors
        store.run.return_value = "fallback"
        record = dict(decisions=[], fallback=None)
        result = _automatic(store, "jobs", "run", "serial", record)
        return store, record, result

    def test_no_forecast_uses_explicit_serial_once(self):
        store, record, result = self.dispatch([None], [])
        self.assertEqual((result, record["fallback"]), ("fallback", "missing_estimate"))
        store.run.assert_called_once_with("serial", "run")
        store.execute.assert_not_called()

    def test_load_change_retries_only_before_callbacks(self):
        changed = ValueError("CPU load changed to busy. Plan again.")
        store, record, result = self.dispatch(["single", "independent"], [changed, "done"])
        self.assertEqual(result, "done")
        self.assertIsNone(record["fallback"])
        self.assertEqual(record["decisions"][0]["error"], str(changed))
        store.run.assert_not_called()
        store, record, result = self.dispatch(["single", "single"], [changed, changed])
        self.assertEqual((result, record["fallback"]), ("fallback", "changing_load"))
        self.assertEqual(store.execute.call_count, 2)
        store.run.assert_called_once_with("serial", "run")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.dispatch(["single"], [ValueError("corrupt")])


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/qwen-profiles-m5.json").read_bytes())

    def test_rebuild_history_and_costs_without_live_database_or_counters(self):
        with (patch("forest_p._cpu_load.observe", side_effect=AssertionError),
              patch("forest_p._experiment_store.recent", side_effect=AssertionError)):
            summary = replay(self.data)
        self.assertEqual((summary["training_runs"], summary["comparisons"]), (42, 133))
        self.assertEqual(summary["final_decisions_changed"], 0)
        self.assertLessEqual(summary["max_difference"], .0002)
        for condition, totals in summary["summary"].items():
            pressure = condition == "pressure"
            records = [r for r in self.data["records"] if r["pressure"] == pressure]
            total = sum(r["wall_s"] for r in records if r["directory"] == "history")
            self.assertAlmostEqual(totals["auto_with_collection_s"], total)
            self.assertEqual(sum(v["count"] for v in summary["phase_summary"][condition].values()), 21)
            gaps = [row["gap_percent"] for row in summary["groups"] if row["condition"] == condition]
            self.assertEqual(totals["worst_gap_percent"], max(gaps))
            self.assertEqual(totals["median_gap_percent"], sum(gaps) / 2)

    def test_record_order_load_coverage_and_rejected_timings(self):
        for index, name, value in ((1, "directory", "controls"), (4, "kind", "pair"), (5, "pressure", False),
                                   (8, "competition_end", None), (9, "wall_s", .01), (10, "decisions", []),
                                   (10, "fallback", "bad"), (11, "directory", "history"), (12, "seeds", [0, 1])):
            state = deepcopy(self.data)
            state["records"][index][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                replay(state)

    def test_no_mixed_profiles_or_changed_inputs(self):
        for field, value in (("snapshot", "a" * 64), ("context", ""), ("forecast", {}), ("status", "bad")):
            state = deepcopy(self.data)
            state["records"][10]["decisions"][0]["plan"]["history"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(state)
        state = deepcopy(self.data)
        state["records"][0]["execution"]["history"]["batches"] = 99
        with self.assertRaises(ValueError):
            replay(state)

    def test_phase_and_quality_cross_checks(self):
        for key in ("phase_seconds", "validation_loss", "history"):
            state = deepcopy(self.data)
            report = state["records"][0]["execution"]["tasks"][0]["attempts"][0]["result"]["run"]["report"]
            if key == "phase_seconds":
                report[key]["loading"] += .5
            elif key == "history":
                report[key][0]["valid_tokens"] += 1
            else:
                report[key] = 9.
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(state)
        state = deepcopy(self.data)
        state["quality"]["52601"][0]["quality_ok"] = False
        with self.assertRaisesRegex(ValueError, "pairwise"):
            replay(state)
