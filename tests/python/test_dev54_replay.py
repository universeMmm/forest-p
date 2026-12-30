"""Whole-checkout dev54 evidence checks with just the Python standard library."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import check_dev54 as report


class Dev54ReplayTests(unittest.TestCase):
    def test_replay_from_outside_the_checkout(self):
        with TemporaryDirectory() as folder:
            child = subprocess.run([sys.executable, "-IBS", report.__file__], cwd=folder,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
            result = json.loads(child.stdout)
        self.assertTrue(result["passed"])
        self.assertFalse(result["trained"])
        self.assertIsNone(result["supplied_wheel"])
        self.assertEqual(result["records"], 15)
        self.assertEqual(result["templates"], ["bert", "gpt2", "qwen2", "qwen2-lora"])
        self.assertEqual(result["queue_trainings"], 96)
        self.assertEqual(result["held_out_comparisons"], 196)
        self.assertEqual(result["rejected_restores"], 4)
        checks = result["checks"]
        self.assertIsNone(checks["finite-m5"]["wheel_sha256"])
        self.assertIsNone(checks["minimum-cli-mps"]["wheel_sha256"])
        self.assertEqual({k for k, row in checks.items() if row["wheel_sha256"] == report.MEASURED},
                         {"pair-queue-m5", "queue-recovery-cpu", "finite-switch-m5",
                          "minimum-templates-cpu", "minimum-templates-mps",
                          "minimum-required-cpu", "minimum-required-mps"})

    def test_lower_bound_claim_requires_recorded_versions(self):
        self.assertEqual(report.FLOOR["torch"], "2.7.0")
        for name, script, key, value in (
                ("cli", "validate_cli", "trainer_version", "0.4.0"),
                ("required", "validate_required_hosts", "version", "0.4.0"),
                ("templates", "validate_hf_templates", "lora", False)):
            raw = json.loads((report.HERE / f"minimum-{name}-cpu-dev54.json").read_bytes())
            report.check_floor(script, raw)
            with self.assertRaisesRegex(ValueError, "minimum-version"):
                report.check_floor(script, dict(raw, **{key: value}))
        for package in report.FLOOR:
            data = dict(raw, versions={**raw["versions"], package: "9.99.0"})
            with self.subTest(package=package), self.assertRaisesRegex(ValueError, "minimum-version"):
                report.check_floor("validate_hf_templates", data)

    def test_changed_dependency_pins_stop_before_replay(self):
        with TemporaryDirectory() as folder, patch.object(report, "HERE", Path(folder)):
            (report.HERE / report.REQUIREMENTS).write_bytes(b"torch\n")
            with self.assertRaisesRegex(ValueError, "Changed reference requirements"):
                report.check()

    def test_changed_source_stops_before_replay(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "python").mkdir()
            (root / "python/forest_p_prepare.py").write_bytes(b"")
            with patch.object(report, "ROOT", root), patch.object(report, "run") as run:
                with self.assertRaisesRegex(ValueError, "sources differ"):
                    report.check()
                run.assert_not_called()

    def test_missing_record_relabelled_device_or_candidate_rejected(self):
        stage, script, name = report.RECORDS[1]
        other = report.HERE / "hf-templates-mps-dev54.json"
        with TemporaryDirectory() as folder, patch.object(report, "HERE", Path(folder)):
            file = report.HERE / (name + "-dev54.json")
            with self.assertRaises(FileNotFoundError):
                report.replay(stage, script, name)
            file.write_bytes(other.read_bytes())
            with patch.object(report, "run", return_value={}):
                with self.assertRaisesRegex(ValueError, "Wrong device"):
                    report.replay(stage, script, name)
            file.write_text(json.dumps({"device": "cpu", "wheel_sha256": report.MEASURED}))
            with self.assertRaisesRegex(ValueError, "Unexpected wheel"):
                report.replay(stage, script, name)

    def test_record_mutation_during_verification_is_detected(self):
        stage, script, name = report.RECORDS[0]
        with TemporaryDirectory() as folder, patch.object(report, "HERE", Path(folder)):
            path = report.HERE / (name + "-dev54.json")
            path.write_bytes(b"{}")
            with patch.object(report, "run", side_effect=lambda *_: path.write_bytes(b"{ }")):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    report.replay(stage, script, name)


if __name__ == "__main__":
    unittest.main()
