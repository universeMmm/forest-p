"""Offline checks for the four-arm queue, including recomputed decision metadata."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_fallbacks import replay
from benchmarks.qwen_cluster import _digest


class FallbackArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/qwen-fallbacks-m5.json").read_bytes())

    def test_offline_without_optional_packages_training_or_history_access(self):
        class NoProbes:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("torch", "psutil", "transformers"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoProbes(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError):
            for name in list(sys.modules):
                # Reload the planner and the factories that cache its RunEstimate type together.
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            result = replay(self.data)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual((result["training_runs"], result["scheduled_jobs"], result["comparisons"]), (32, 8, 48))
        self.assertLessEqual(result["max_difference"], .0002)
        self.assertTrue(all(len(g["runs"]) == 4 for g in result["groups"]))

    def test_totals_include_unpriced_fallbacks_and_rejected_plans(self):
        data = self.data["records"]
        result = replay(self.data)
        for name, indices in (("overall", (0, 1, 2, 3)), ("normal", (0, 3)), ("pressure", (1, 2))):
            part = result[name]
            self.assertEqual(part["submissions_per_arm"], len(indices))
            for arm, total in part["seconds"].items():
                rows = [r for r in data if r["directory"] == arm and r["index"] in indices]
                self.assertAlmostEqual(total, sum(r["wall_s"] for r in rows))
                if arm not in ("adaptive", "conservative"):
                    self.assertTrue(all(r["plan"] is None for r in rows))
                    continue
                scores = part["scores"][arm]
                flags = Counter(r["fallback"] for r in rows)
                self.assertEqual(scores["measured"], flags[None])
                self.assertEqual(scores["approved"], flags["suggested_primary"] + flags["suggested_pair"])
                self.assertEqual(scores["manual"], len(rows) - scores["measured"] - scores["approved"])
                self.assertEqual(scores["rejected"], sum(r["rejected_s"] > 0 for r in rows))
                self.assertEqual(scores["planning_evidence"].get("no_estimate", 0),
                                 sum(r["plan"]["selected"] is None for r in rows))
            t = part["seconds"]
            self.assertAlmostEqual(part["saved_vs_conservative_percent"], 100 * (1 - t["adaptive"] / t["conservative"]))
        for g in result["groups"]:
            fastest = min(g["runs"][a]["seconds"] for a in ("control", "parallel"))
            for arm in ("adaptive", "conservative"):
                self.assertAlmostEqual(g["gap_percent"][arm], 100 * (g["runs"][arm]["seconds"] / fastest - 1))

    def test_suggestions_and_gaps_are_rebuilt_even_with_a_new_seal(self):
        for field in ("suggested", "price", "coverage", "approval", "reason", "missing", "estimate"):
            data = deepcopy(self.data)
            row = next(r for r in data["records"] if r["directory"] == "adaptive" and r["index"] == 1)
            plan = row["plan"]
            history = plan["history"]
            advice = history["fallback"]
            pair = advice["candidates"]["pair"]
            if field == "suggested":
                advice["suggested"] = "forged"
            elif field == "price":
                pair["observed_seconds"] = .5
            elif field == "coverage":
                history["coverage"][-1]["needed"] = 99
            elif field == "approval":
                pair["assignments"]["first"] = ["other"]
            elif field == "reason":
                advice["reason"] = "fastest"
            elif field == "missing":
                pair["may_fill"] = [{"second": ["other"]}]
            else:
                plan["selected"] = "mixed"
            del history["seal"]
            history["seal"] = _digest(plan)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "fallback"):
                replay(data)

    def test_reject_wrong_arm_or_fabricated_load_and_dispatch(self):
        for change in ("label", "folder", "count", "order", "pressure", "missing", "expiry", "time",
                       "fallback", "receipt", "dispatch", "control", "progress", "quality"):
            data = deepcopy(self.data)
            rows = data["records"]
            if change == "label":
                rows[0]["launch_label"] = rows[1]["launch_label"]
            elif change == "folder":
                rows[1]["directory"] = "adaptive"
            elif change == "count":
                rows.pop()
            elif change == "order":
                rows[1], rows[2] = rows[2], rows[1]
            elif change == "pressure":
                rows[0]["pressure"] = rows[4]["pressure"]
            elif change == "missing":
                del rows[4]["pressure"]
            elif change == "expiry":
                rows[4]["pressure"]["end"]["expired"] = True
            elif change == "time":
                rows[4]["wall_s"] = .01
            elif change == "fallback":
                rows[0]["fallback"] = "arbitrary"
            elif change == "receipt":
                rows[0]["execution"]["fallback"] = dict(name="pair", reason="forged")
            elif change == "dispatch":
                rows[0]["rejected_s"] = -1
            elif change == "control":
                rows[2]["plan"] = rows[0]["plan"]
            elif change == "progress":
                rows[4]["pressure"]["end"]["completed"][0] = rows[4]["pressure"]["start"]["completed"][0]
            else:
                data["quality"]["52901"].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data)

    def test_tampered_loss_and_wrong_overlap_cannot_pass(self):
        for field in ("validation", "steps", "tokens", "overlap", "write"):
            data = deepcopy(self.data)
            result = data["records"][3]["execution"]
            task = result["tasks"][0]
            report = task["attempts"][0]["result"]["run"]["report"]
            if field == "validation":
                report["validation_loss"] = 4.8
            elif field == "steps":
                report["contract"]["steps"] += 1
            elif field == "tokens":
                report["history"][0]["valid_tokens"] += 1
            elif field == "overlap":
                task["end_seconds"] = result["tasks"][1]["start_seconds"]
            else:
                result["history"]["batches"] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(data)
