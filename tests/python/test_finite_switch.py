"""Offline replay of the finite-suffix comparison. No training or accelerators needed."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import check_finite_switch as audit
from benchmarks import measure_finite_switch as study


class RecordingTests(unittest.TestCase):
    def test_atomic_publication_on_completion_and_interruption(self):
        def collect(data, _):
            data["snapshots"].append({"n": 1})
            if fail:
                raise RuntimeError("interrupted")
            data["complete"] = True

        for fail in (False, True):
            with self.subTest(fail=fail), TemporaryDirectory() as td:
                output = Path(td) / "run.json"
                args = ["study", "--output", str(output), "--wheel", study.__file__]
                with patch.object(study, "preflight", return_value={}), patch.object(study, "collect", collect), \
                        patch.object(study.sys, "argv", args), redirect_stdout(StringIO()):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "interrupted"):
                            study.main()
                    else:
                        study.main()
                data = audit.read(output)
                self.assertEqual(data.pop("sha256"), study.digest(data))
                self.assertEqual(data["snapshots"], [{"n": 1}])
                self.assertIs(data["complete"], not fail)
                self.assertEqual(list(output.parent.iterdir()), [output])


class FiniteSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.read(Path(study.__file__).with_name("finite-switch-m5-dev54.json"))

    def changed(self, path, value):
        data = deepcopy(self.data)
        obj = data
        for item in path[:-1]:
            obj = obj[item]
        self.assertNotEqual(obj[path[-1]], value, path)
        obj[path[-1]] = value
        # A valid outer checksum must not hide a change to the experiment.
        del data["sha256"]
        data["sha256"] = study.digest(data)
        return data

    def rejects(self, changes):
        for path, value in changes:
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.verify(self.changed(path, value))

    def test_replay_and_collection_cost(self):
        result = audit.verify(self.data)
        self.assertTrue(result["passed"])
        self.assertEqual(result["controls"], 16)
        self.assertEqual(result["comparisons"], 196)
        self.assertEqual(result["training_launches"], 220)
        self.assertEqual(result["read_only_previews"], 24)
        self.assertEqual(result["rejected_restores"], 4)
        self.assertLessEqual(result["max_spread"], audit.LIMIT)
        for cell, summary in result["cells"].items():
            self.assertEqual(len(summary["fastest"]), 7)
            totals = summary["total_seconds"]
            fixed = [r["runs"][cell] for r in self.data["blocks"]]
            actual = sum(min(r[a]["seconds"] for a in audit.FIXED) for r in fixed)
            self.assertAlmostEqual(summary["fastest_seconds"], actual)
            self.assertAlmostEqual(summary["with_acquisition_seconds"], totals["interval"]
                                   + sum(r["seconds"] for r in self.data["controls"][cell]))
            self.assertAlmostEqual(summary["vs_zero_with_acquisition_seconds"],
                                   summary["with_acquisition_seconds"] - totals["zero"])
            pairs = [(min(r["cpu"]["seconds"], r["torch-cpu"]["seconds"]),
                      min(r["mps"]["seconds"], r["torch-mps"]["seconds"])) for r in fixed]
            self.assertEqual(summary["near_ties"], sum(max(p) <= 1.05*min(p) for p in pairs))
            for arm, row in summary["automatic"].items():
                self.assertEqual(sum(row["devices"].values()), 7)
                self.assertGreaterEqual(row["worst_pct"], row["median_pct"])
                self.assertEqual(row["within_five_pct"], sum(r[arm]["seconds"] <= 1.05*min(p)
                                                            for r, p in zip(fixed, pairs, strict=True)))

    def test_balanced_placement_order_and_matched_prefix(self):
        for cell in study.CELLS:
            for position in range(7):
                self.assertEqual({study.order(i, cell)[position] for i in range(7)}, set(study.ARMS))
        for threads in (2, 4):
            short, _ = study.settings(f"short-{threads}")
            long, _ = study.settings(f"long-{threads}")
            self.assertEqual(short[:6], long[:6])
            self.assertNotEqual(short[6:], long[6:])
            for sequence in (short, long):
                self.assertEqual([sequence.count(n) for n in dict.fromkeys(sequence)], [6, 11, 7])
        self.assertEqual(set(study.SEEDS).intersection(seed for seed, _ in study.CONTROL), set())
        self.assertNotIn(study.RESTART_SEED, study.SEEDS)

    def test_read_only_previews_and_four_distinct_keys(self):
        keys, _ = audit.check_snapshots(self.data)
        self.assertEqual(len(set(keys.values())), 4)
        self.rejects([
            (("snapshots", 0, "after"), "e"*64),
            (("snapshots", 1, "previews", "long-4", "decision", "key"), keys["short-4"]),
            (("snapshots", 1, "previews", "short-2", "decision", "history"), "insufficient_evidence"),
            (("snapshots", 2, "previews", "long-2", "decision", "write"), {"status": "recorded"}),
            (("snapshots", 3, "previews", "long-4", "decision", "probes"), 1),
            (("snapshots", 4, "previews", "short-4", "decision", "controls", "controls"), []),
            (("snapshots", 4, "previews", "long-2", "decision", "controls", "recent_fallback_seconds"), [0.5]),
        ])

    def test_no_transfer_between_cells_or_methods(self):
        keys, _ = audit.check_snapshots(self.data)
        prefix = ("blocks", 0, "runs", "long-2")
        self.rejects([
            (("controls", "short-4", 0, "decision", "key"), keys["short-2"]),
            (("controls", "short-2", 1, "decision", "write", "status"), "skipped"),
            (prefix + ("interval", "decision", "key"), keys["short-2"]),
            (prefix + ("interval", "decision", "controls", "controls", 0, "runs"), 3),
            (prefix + ("interval", "decision", "controls", "required_seconds"), 0.),
            (prefix + ("interval", "decision", "controls", "recent_fallback_seconds"), [0.01]),
            (prefix + ("interval", "decision", "controls", "reason"), "contrary_training_times"),
            (prefix + ("probe", "decision", "probes"), 1),
            (prefix + ("probe", "decision", "seconds"), 0.),
            (prefix + ("torch-mps", "decision", "seconds"), 0.01),
            (prefix + ("zero", "decision", "key"), keys["long-2"]),
            (prefix + ("zero", "device"), "cpu"),
        ])

    def test_worker_times_must_follow_the_actual_sequence(self):
        cell = "short-4"
        _, sources = audit.check_snapshots(self.data)
        controls = sources[cell]
        invalid = deepcopy(controls)
        invalid[0]["last_seconds"][0] = 999.
        with self.assertRaisesRegex(ValueError, "entire launch"):
            audit.verify_timeline(self.data, cell, invalid)

        data = deepcopy(self.data)
        winner = min(controls, key=lambda rec: rec["median_seconds"])
        for index, block in enumerate(data["blocks"]):
            row = block["runs"][cell]["interval"]
            row["device"] = audit.DEVICES[winner["ranks"][0]]
            row["decision"]["controls"]["recent_fallback_seconds"] = [0.01] * min(2, index)
        final = data["snapshots"][-1]["previews"][cell]
        final["decision"]["controls"]["recent_fallback_seconds"] = [0.01, 0.01]
        audit.verify_timeline(data, cell, controls)
        final["decision"]["controls"]["recent_fallback_seconds"][0] = 0.02
        with self.assertRaisesRegex(ValueError, "preceding decisions"):
            audit.verify_timeline(data, cell, controls)

    def test_unmeasured_or_different_work_is_rejected(self):
        row = ("blocks", 2, "runs", "short-2", "mps")
        self.rejects([
            (("complete",), False),
            (("lengths", "long-4", 17), 8),
            (("blocks", 1, "seed"), study.SEEDS[0]),
            (row + ("counts", 18), 0),
            (row + ("check", "optimizer_steps"), 23),
            (row + ("decision", "schedule", "indices"), [0, 1, 2, 3]),
            (row + ("seconds",), 0.0),
            (row + ("threads",), 4),
            (row + ("check_seconds",), 500.0),
            (row + ("device",), "cpu"),
        ])

    def test_reference_and_cross_placement_quality_both_required(self):
        row = ("blocks", 4, "runs", "long-4", "torch-cpu")
        self.rejects([
            (row + ("check", "quality_ok"), False),
            (row + ("check", "max_optimizer_difference"), 0.001),
            (row + ("losses", 7), 15.0),
            (row + ("validation",), 12.0),
        ])

    def test_recovery_denial_and_original_cursor(self):
        path = ("restarts", "long-2")
        self.rejects([
            (path + ("before",), "a"*64),
            (path + ("reject", "denied"), ["preview"]),
            (path + ("reject", "cell"), "long-2"),
            (path + ("resume", "device"), "cpu"),
            (path + ("resume", "resumed"), 0),
            (path + ("resume", "hint", "cursor"), 5),
            (path + ("resume", "hint", "remaining", "counts"), [6, 11, 7]),
            (path + ("resume", "losses", 5), 5.123),
        ])

    def test_missing_or_reordered_measurement_rejected(self):
        rows = self.data["blocks"][0]["runs"]["short-2"]
        for new in (dict(list(rows.items())[1:]), dict(reversed(list(rows.items())))):
            data = deepcopy(self.data)
            data["blocks"][0]["runs"]["short-2"] = new
            data.pop("sha256")
            data["sha256"] = study.digest(data)
            with self.assertRaises(ValueError):
                audit.verify(data)

    def test_ambiguous_receipt_and_wrong_binary(self):
        with TemporaryDirectory() as td:
            fake = Path(td) / "file"
            fake.write_bytes(b'{"arm":1,"arm":2}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit.read(fake)
            fake.write_bytes(b'{"seconds":NaN}')
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                audit.read(fake)
            with self.assertRaisesRegex(ValueError, "different wheel"):
                audit.verify(self.data, fake)


if __name__ == "__main__":
    unittest.main()
