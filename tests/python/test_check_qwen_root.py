"""Check the physical dev53 archive using only public data and Python's standard library."""
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest

from benchmarks import check_qwen_root as audit


class RootStudy(unittest.TestCase):
    def setUp(self):
        self.data = audit._load(audit.ARCHIVE)
        self.raw = self.data["trials"][0]
        self.reloads = [audit._load(audit.ARCHIVE.with_name("qwen-root-" + d + ".json"))
                        for d in ("cpu", "mps")]

    def reject(self, data, **kwargs):
        data["sha256"] = audit._digest({k: v for k, v in data.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            audit.verify(data, **kwargs)

    def test_committed_endpoints_and_paired_command_costs(self):
        result = audit.verify(self.data, check_sources=True, reloads=self.reloads)
        self.assertEqual(set(result["reloads"]), {"cpu", "mps"})
        self.assertTrue(all(v["count"] == 9 for v in result["reloads"].values()))
        pairs = []
        for record, summary in zip(self.data["trials"], result["trials"], strict=True):
            self.assertEqual(summary["same"]["validation_gap"], 0)
            self.assertLessEqual(summary["shrink"]["validation_gap"], audit.TOLERANCE)
            jobs = record["jobs"]
            same, root = (jobs[k]["command"]["seconds"] for k in ("same", "shrink"))
            pairs.append(100 * (same-root) / same)
            self.assertEqual(summary["group_check_seconds"], record["exits"]["fault"]["seconds"])
            self.assertEqual(summary["stopped_seconds"], jobs["fault"]["command"]["seconds"]
                             - jobs["fault"]["command"]["cut"]["disconnected_seconds"])
        self.assertEqual(result["summary"]["median_saved_percent"], median(pairs))
        self.assertEqual(result["summary"]["least_saved_percent"], min(pairs))

    def test_reject_changed_environment_and_preflight(self):
        for path, value in (("inputs.engine", "0"*64), ("inputs.wheel_sha256", "f"*64),
                            ("inputs.versions.forest-p", "0.5.0.dev52"),
                            ("preflight.command.seconds", 1.e-10), ("preflight.report.checkpoint.enabled", False),
                            ("preflight.report.physical_hosts_checked", False),
                            ("preflight.report.weights.files", True),
                            ("preflight.report.contract.seed", 96002), ("preflight.exit.host_matched", False)):
            with self.subTest(path=path):
                record = deepcopy(self.data)
                target = record
                *parts, field = path.split(".")
                for part in parts:
                    target = target[part]
                target[field] = value
                self.reject(record)

    def test_invalid_exit_and_copy_even_with_new_checksum(self):
        for field, value in (("host_matched", False), ("groups_gone", 1), ("seconds", -1.)):
            with self.subTest(field=field):
                record = deepcopy(self.data)
                record["trials"][0]["exits"]["fault"][field] = value
                self.reject(record)
        self.raw["copies"]["same"] = 0.
        self.reject(self.data)

    def test_reject_missing_or_duplicate_trial_and_order(self):
        trials = self.data["trials"]
        for subset in [trials[:2], [trials[0], trials[0], trials[2]], trials[::-1]]:
            self.reject(dict(self.data, trials=subset))
        self.raw["order"].reverse()
        self.reject(self.data)

    def test_reject_missing_wrong_or_repeated_reloads(self):
        cpu, mps = self.reloads
        for rows in ((cpu,), (cpu, cpu), (cpu, mps, mps)):
            with self.assertRaises(ValueError):
                audit.verify(self.data, reloads=rows)
        cpu["deliveries"][0]["validation_loss"] += 1
        with self.assertRaises(ValueError):
            audit.verify(self.data, reloads=self.reloads)

    def test_changed_source_wheel_and_digest(self):
        self.data["sha256"] = "1"*64
        with self.assertRaises(ValueError):
            audit.verify(self.data)
        self.data["sources"]["benchmarks/run_qwen_root.py"] = "0"*64
        self.reject(self.data, check_sources=True)
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "invalid.whl"
            wheel.write_bytes(b"bad archive")
            self.reject(self.data, wheel=wheel)

    def test_pair_export_and_state_not_interchangeable(self):
        for field in ("model_sha256", "optimizer_sha256", "rng_sha256", "nonpersistent_sha256"):
            record = deepcopy(self.data)
            record["trials"][0]["states"]["phases"]["same"][field] = "f"*64
            self.reject(record)
        self.raw["jobs"]["same"]["report"]["adapter_export"]["sha256"] = "e"*64
        self.reject(self.data)

    def test_no_mixed_prefix_between_seeds(self):
        jobs = self.raw["jobs"]
        jobs["shrink"]["command"]["before"] = self.data["trials"][1]["jobs"]["fault"]["command"]["after"]
        self.reject(self.data)

