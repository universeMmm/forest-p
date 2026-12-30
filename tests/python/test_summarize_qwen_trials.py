"""Offline tests use synthetic Qwen reports and no training dependencies."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.qwen_cluster import _digest
from benchmarks.summarize_qwen_trials import LABELS, main, summarize
if __package__:
    from .test_compare_qwen_cluster import _rehash, _report
else:
    from test_compare_qwen_cluster import _rehash, _report


class TrialSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "trials.json"

    def trials(self, times=(8.,) * 6, *, mode="physical"):
        hosts = ["a", "b" if mode == "physical" else "a"]
        devices = ["mps", "cuda:0" if mode == "physical" else "cpu"]
        entries = []
        for i, seconds in enumerate(times):
            seed = 171 + i
            entry = dict(seed=seed, order=list(LABELS if i % 2 == 0 else reversed(LABELS)))
            for j, label in enumerate(LABELS):
                if label == "pair":
                    report = _report(mode, devices, hosts, seconds)
                else:
                    report = _report("single", [devices[j]], [hosts[j]], 10. if j == i % 2 else 12.)
                report["contract"].update(seed=seed, initial_adapter_sha256=_digest(seed))
                entry[label] = f"{seed}-{label}.json"
                (self.root / entry[label]).write_text(json.dumps(report), encoding="utf-8")
            entries.append(entry)
        return entries

    def summary(self, entries):
        self.manifest.write_text(json.dumps(dict(trials=entries)), encoding="utf-8")
        return summarize(self.manifest)

    def edit(self, entry, label, change):
        path = self.root / entry[label]
        report = json.loads(path.read_bytes())
        change(report)
        path.write_text(json.dumps(report), encoding="utf-8")

    def test_per_seed_best_wall_exact_threshold_and_uncertainty(self):
        entries = self.trials((6., 8., 9., 9., 10., 11.5))
        result = self.summary(entries)
        self.assertTrue(result["eligible"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["median_gap_percent"], -10.)
        self.assertAlmostEqual(result["worst_gap_percent"], 15.)
        self.assertEqual(result["median_gap_interval"],
                         dict(lower_percent=-40., upper_percent=15., minimum_coverage=.96875))
        self.assertEqual([row["fastest_single"] for row in result["trials"]], ["single_a", "single_b"] * 3)
        for row in result["trials"]:
            self.assertEqual(row["errors"], [])
        self.assertEqual(result["trials"][-1]["gap_seconds"], 1.5)

    def test_eligible_but_slow_and_larger_interval_sample(self):
        result = self.summary(self.trials((5., 8., 9., 9., 9.1, 10., 10., 11., 14.)))
        self.assertTrue(result["eligible"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["median_gap_interval"],
                         dict(lower_percent=-20., upper_percent=10., minimum_coverage=.9609375))

    def test_local_and_short_trials_cannot_pass(self):
        for mode, count in [("local-pair", 6), ("physical", 5)]:
            result = self.summary(self.trials((4.,) * count, mode=mode))
            self.assertEqual(result["failure_count"], 0)
            self.assertEqual(result["median_gap_percent"], -60.)
            self.assertFalse(result["eligible"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["median_gap_interval"] is None, count < 6)

    def test_missing_and_invalid_jobs_are_retained_even_with_six_good_trials(self):
        entries = self.trials((8.,) * 7)
        entries[3]["pair"] = "missing.json"
        del entries[3]["single_b"]
        (self.root / entries[3]["single_a"]).write_text('{"loss": NaN}', encoding="utf-8")
        result = self.summary(entries)
        self.assertEqual((result["trial_count"], result["valid_count"], result["failure_count"]), (7, 6, 1))
        self.assertEqual(len(result["trials"][3]["errors"]), 3)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["median_gap_percent"], -20.)

    def test_failed_quality_reports_both_errors_and_excludes_timing(self):
        entries = self.trials((2., 9., 11.))

        def change(report):
            report["validation_loss"] += .02
            report["history"][1]["loss"] -= .01
            _rehash(report)

        self.edit(entries[0], "pair", change)
        result = self.summary(entries)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(len(result["trials"][0]["errors"]), 2)
        self.assertAlmostEqual(result["max_abs_difference"]["trajectory"], .01)
        self.assertAlmostEqual(result["max_abs_difference"]["validation_loss"], .02)
        self.assertEqual(result["median_gap_percent"], 0.)

    def test_different_training_settings_or_topology_never_pool(self):
        entries = self.trials((8.,) * 8)
        for label in LABELS:
            self.edit(entries[6], label, lambda r: r["contract"].update(lr=.002))
            self.edit(entries[7], label, lambda r: [w.update(cpu_threads=1) for w in r["workers"]])
        result = self.summary(entries)
        self.assertEqual(result["failure_count"], 2)
        self.assertIn("contract", result["trials"][6]["errors"][0])
        self.assertIn("workers", result["trials"][7]["errors"][0])
        self.assertFalse(result["eligible"])

    def test_order_seed_reuse_and_declaration_errors(self):
        entries = self.trials((8.,) * 7)
        entries[1]["order"].reverse()
        entries[2]["seed"] = entries[0]["seed"]
        entries[3]["seed"] = 999
        entries[4]["single_b"] = entries[0]["single_b"]
        entries[5]["order"] = ["pair", "pair", "single_a"]
        entries[6]["error"] = "retry"
        result = self.summary(entries)
        self.assertEqual(result["valid_count"], 1)
        for row, message in zip(result["trials"][1:], ("reverse", "Duplicate", "differs", "used", "order", "retry")):
            self.assertIn(message, row["errors"][0])

    def test_all_failed_and_invalid_manifest(self):
        result = self.summary([None, {"order": []}])
        self.assertEqual(result["failure_count"], 2)
        self.assertIsNone(result["median_gap_percent"])
        self.assertIsNone(result["max_abs_difference"])
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            self.summary([])

    def test_cli_resolves_relative_paths_and_writes_only_fresh_output(self):
        expected = self.summary(self.trials())
        output = self.root / "out" / "summary.json"
        args = ["--manifest", str(self.manifest), "--output", str(output)]
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()):
            main(args)
            self.assertEqual(json.loads(stdout.getvalue()), expected)
            with self.assertRaises(SystemExit):
                main(args)
        self.assertEqual(json.loads(output.read_bytes()), expected)


if __name__ == "__main__":
    unittest.main()
