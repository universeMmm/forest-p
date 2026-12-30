"""Diagnose the verified history snapshot before comparing independent controls."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.audit_queue_gaps import _PACKAGE, _attempt, _diagnose, _summary, main, replay
from benchmarks.check_installation import _offline_package
from benchmarks.summarize_qwen_trials import _load


class QueueGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "benchmarks"
        cls.queue = _load(root / "qwen-queue-m5.json")
        cls.boundaries = _load(root / "qwen-boundaries-m5.json")

    def test_replay_counts_auto_only_and_shares_controls_across_policies(self):
        original = deepcopy((self.queue, self.boundaries))
        with _offline_package(_PACKAGE), patch("forest_p._cpu_load.observe", side_effect=AssertionError), \
                patch("forest_p._experiment_store.recent", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            result = replay(self.queue, self.boundaries)
        self.assertEqual(original, (self.queue, self.boundaries))
        counts = result["counts"]
        self.assertEqual((counts["seed_pairs"], counts["automatic_requests"], counts["categories"]["no_estimate"]),
                         (4, 6, 6))
        self.assertEqual(counts["profile_unreadable"], 1)
        self.assertEqual(counts["requests_missing_solo_by_task"], dict(first=3, second=5))
        for study, archive, arms in (("queue", self.queue, {"history"}),
                                     ("boundaries", self.boundaries, {"whole", "between"})):
            audit = result[study]
            records = archive["records"]
            self.assertEqual(len(audit["groups"]), 2)
            self.assertEqual(set(audit["by_policy"]), arms)
            self.assertAlmostEqual(audit["fixed_serial_queue_seconds"],
                                   sum(r["wall_s"] for r in records if r["kind"] == "control"))
            self.assertAlmostEqual(audit["fixed_held_seconds"]["parallel"],
                                   sum(r["wall_s"] for r in records if r["kind"] == "parallel"))
            for g in audit["groups"]:
                self.assertEqual(set(g["attempts"]), arms)
                same = [r for r in records if r["seeds"] == g["seeds"]]
                fixed = {name: next(r["wall_s"] for r in same if r["kind"] == kind)
                         for name, kind in (("serial", "control"), ("parallel", "parallel"))}
                self.assertEqual(g["fixed_seconds"], fixed)
                self.assertEqual(g["fastest_fixed"], min(fixed, key=fixed.get))
                for arm, attempt in g["attempts"].items():
                    row, = [r for r in same if r["directory"] == arm]
                    self.assertAlmostEqual(attempt["gap_percent"], 100 * (row["wall_s"] / min(fixed.values()) - 1))
                    self.assertEqual(attempt["planning_seconds"], row["plan_s"])
                    self.assertIsNone(attempt["proposed"])
                    self.assertEqual(attempt["executed"], dict(strategy="assigned", parallel=False,
                                                               assignments=dict(first=["mps"], second=["mps"])))
            for arm, totals in audit["by_policy"].items():
                self.assertEqual((totals["requests"], totals["categories"]["no_estimate"],
                                  totals["fallbacks"], totals["execution_rate"]), (2, 2, 2, 0.))
                self.assertAlmostEqual(totals["queue_seconds"],
                                       sum(r["wall_s"] for r in records if r["directory"] == arm))
                self.assertAlmostEqual(totals["held_seconds"],
                                       sum(g["attempts"][arm]["wall_seconds"] for g in audit["groups"]))

    def test_distinguish_unreadable_profile_blocking_tasks_and_pair_cost(self):
        audit = replay(self.queue, self.boundaries)
        uncertain, clear = [g["attempts"]["history"]["decision"] for g in audit["queue"]["groups"]]
        self.assertEqual(uncertain["profile"], "uncertain")
        self.assertIsNone(uncertain["need_one_solo_per_task"])
        self.assertIsNone(uncertain["overlap"]["needed"])
        # CPU can already run first. Its missing MPS alternative does not block a complete plan.
        self.assertEqual(clear["need_one_solo_per_task"], {"second": [["mps"]]})
        pair = clear["overlap"]
        self.assertEqual((pair["needed"], pair["reason"], pair["blocked_by"]), (1, "timing_changed", ["second"]))
        first, second = [g["attempts"]["between"] for g in audit["boundaries"]["groups"]]
        self.assertEqual(first["decision"]["need_one_solo_per_task"],
                         {"first": [["cpu"], ["mps"]], "second": [["mps"]]})
        self.assertEqual(first["decision"]["overlap"]["needed"], 1)
        self.assertTrue(all(o["accepted"] for o in first["outcomes"]))
        self.assertEqual(second["decision"]["profile"], "busy")
        self.assertEqual(second["decision"]["overlap"]["needed"], 2)
        self.assertFalse(any(o["accepted"] for o in second["outcomes"]))

    def test_control_times_cannot_change_the_recorded_diagnosis(self):
        changed = deepcopy(self.boundaries)
        # Enlarge the final pair's fixed parallel wall time (including time outside dispatch).
        # This control ran *before* both auto submissions.
        trial = next(r for r in changed["records"] if r["seeds"][0] == 52811 and r["kind"] == "parallel")
        trial["wall_s"] += 100.
        a, b = (replay(self.queue, d)["boundaries"]["groups"][-1] for d in (self.boundaries, changed))
        self.assertNotEqual(a["fastest_fixed"], b["fastest_fixed"])
        for arm in ("whole", "between"):
            original, updated = (r["attempts"][arm] for r in (a, b))
            self.assertEqual(original["decision"], updated["decision"])
            self.assertEqual(original["executed"], updated["executed"])
            self.assertNotEqual(original["gap_percent"], updated["gap_percent"])

    def test_selection_and_prelaunch_rejection_are_distinct_even_for_same_execution(self):
        # Exercise branches absent in the measured runs with a synthetic eligible plan.
        row = deepcopy(next(r for r in self.queue["records"] if r["kind"] == "auto"))
        plan = row["plan"]
        plan.update(selected="independent", missing_tasks=[])
        plan["plans"]["independent"] = dict(schedule=[
            dict(task="first", resources=["cpu"], start_seconds=0., end_seconds=1.),
            dict(task="second", resources=["mps"], start_seconds=0., end_seconds=2.)])
        plan["history"]["cpu_load"]["status"] = "clear"
        pair = plan["history"]["coverage"][-1]
        pair.update(eligible=False, needed=1, reason="insufficient_samples", blocked_by=[])
        self.assertEqual(_diagnose(plan, None)["category"], "selected_without_overlap_evidence")
        pair.update(eligible=True, needed=0, reason=None)
        self.assertEqual(_diagnose(plan, None)["category"], "selected")
        row.update(fallback="CPU load changed to busy. Plan again.", rejected_s=.2)
        attempt = _attempt(row)
        self.assertEqual(attempt["decision"]["category"], "rejected_before_dispatch")
        self.assertTrue(attempt["proposed"]["parallel"])
        self.assertFalse(attempt["executed"]["parallel"])
        totals = _summary([dict(attempt, gap_percent=5.)])
        self.assertEqual((totals["fallbacks"], totals["plans_executed"], totals["rejection_seconds"]), (1, 0, .2))

    def test_both_archives_must_pass_replay_before_diagnosis(self):
        for name in ("coverage", "quality", "clock"):
            queue, boundaries = deepcopy((self.queue, self.boundaries))
            if name == "coverage":
                queue["records"][8]["plan"]["history"]["coverage"][-1]["needed"] = 1
            elif name == "quality":
                boundaries["quality"] = {}
            else:
                boundaries["records"][-1]["wall_s"] = .001
            with self.subTest(name=name), patch("benchmarks.audit_queue_gaps._diagnose", side_effect=AssertionError), \
                    self.assertRaises(ValueError):
                replay(queue, boundaries)

    def test_cli_without_optional_modules_rejects_malformed_json(self):
        class NoProbe:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("torch", "psutil"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoProbe(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError), redirect_stdout(StringIO()) as output:
            for name in list(sys.modules):
                # Reload the planner and the factories that cache its RunEstimate type together.
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            main([])
            self.assertNotIn("forest_p", sys.modules)
            result = json.loads(output.getvalue())
            self.assertEqual([result[k]["quality_comparisons"] for k in ("queue", "boundaries")], [19, 48])
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "bad.json")
            for args, content in (("--queue", '{"x":1,"x":2}'), ("--boundaries", '{"x":NaN}')):
                path.write_text(content)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main([args, str(path)])
                self.assertNotEqual(error.exception.code, 0)
