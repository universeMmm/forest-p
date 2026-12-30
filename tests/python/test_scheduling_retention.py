"""Reconstruct scheduling history with and without civil clock gaps."""
from collections import defaultdict
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_scheduling import replay
from benchmarks.qwen_cluster import _digest
from benchmarks.scheduling_retention import Timeline, attach
from benchmarks.summarize_qwen_trials import _load


ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


class SchedulingRetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load(ROOT / "qwen-scheduling-matched-m5.json")

    def test_earlier_request_has_two_placements_later_history_expires(self):
        with patch("time.time", side_effect=AssertionError):
            out = replay(self.data)
        self.assertEqual((out["training_runs"], out["comparisons"], out["scheduled_jobs"]), (27, 24, 15))
        self.assertLessEqual(out["max_difference"], .0002)
        self.assertEqual(out["expired_entries"], [
            dict(label="12-fresh", phase="write", entries=2),
            dict(label="13-auto", phase="plan", entries=7)])
        earlier, later = [g["runs"]["auto"] for g in out["groups"]]
        self.assertEqual(set(earlier["reference_estimates_seconds"]), {"fresh", "parallel"})
        self.assertEqual(earlier["decision"], "independent")
        self.assertEqual(later["reference_estimates_seconds"], {})
        self.assertEqual(later["history_status"], "expired")
        self.assertEqual(later["fallback"], "no_estimate")
        self.assertEqual((out["overall"]["planned"], out["overall"]["manual"]), (1, 1))

    def test_missing_foreign_or_changed_transaction_fails(self):
        for edit in (lambda d: d.pop("retention"),
                     lambda d: d["retention"]["commits"].pop(),
                     lambda d: d["retention"]["commits"][2].update(digest="a"*64),
                     lambda d: d["retention"]["commits"][4].update(offset_s=.1),
                     lambda d: d["retention"]["commits"][8].update(offset_s=4095.),
                     lambda d: d["records"][5].update(wall_s=24.),
                     lambda d: d["retention"]["commits"].__setitem__(1, None)):
            other = deepcopy(self.data)
            edit(other)
            with self.assertRaises(ValueError):
                replay(other)

    def test_cutoff_inclusive_and_unproven_expiry_rejected(self):
        row = self.data["records"][6]
        for lo, hi, expected in ((3599., 3600., False), (3600., 3601., None), (3600.1, 3601., True)):
            clock = Timeline(deepcopy(self.data))
            entry = {}
            profile = defaultdict(list, busy=[entry])
            clock.stamps[id(entry)] = 0.
            clock.seen.add(("history", "busy"))
            clock.last = lo
            clock.commits[6]["offset_s"] = hi
            if expected is None:
                with self.assertRaisesRegex(ValueError, "Uncertain history expiry"):
                    clock.filter(6, row, profile, planning=True)
            else:
                self.assertIs(clock.filter(6, row, profile, planning=True), expected)
                self.assertEqual(len(profile["busy"]), int(not expected))

    @unittest.skipUnless(find_spec("sqlite3"), "requires sqlite3")
    def test_export_reads_two_separate_histories_and_rejects_unrelated_rows(self):
        from forest_p import _experiment_store as store

        entry = dict(signature=["a"*64], seconds=.125, quality_ok=True, retries=0)
        row = dict(kind="auto", execution=dict(history=dict(batches=1, status="recorded")))
        data = dict(records=[row, dict(row, kind="fresh")])
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            for scope, now in (("history", 80000.), ("controls", 83901.)):
                with patch("time.time", return_value=now):
                    self.assertTrue(store.append(folder / scope, "b"*64, [entry]))
            report = attach(data, folder)
            self.assertEqual(report["retention"]["original_digest"], _digest(data))
            self.assertEqual([r["offset_s"] for r in report["retention"]["commits"]], [0., 3901.])
            self.assertNotIn(str(folder), str(report))
            self.assertTrue(store.append(folder / "controls", "b"*64, [entry]))
            with self.assertRaisesRegex(ValueError, "Unattributed"):
                attach(data, folder)
