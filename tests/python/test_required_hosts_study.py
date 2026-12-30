"""Re-evaluate the local three-process fault and transfer receipts without torch."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks import validate_required_hosts as study


class RequiredHostStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(study.__file__).resolve().parent
        cls.runs = {device: study._load(root / f"required-{device}-dev54.json") for device in ("cpu", "mps")}

    def test_same_wheel_and_compatible_quality(self):
        self.assertEqual(len({r["wheel_sha256"] for r in self.runs.values()}), 1)
        for device, receipt in self.runs.items():
            info = study.verify(receipt)
            self.assertEqual(info["device"], device)
            self.assertLessEqual(info["max_gap"], .0002)
            for key in ("weights_download", "checkpoint"):
                self.assertLess(info["compact"][key], info["full"][key])

    def test_reject_inconsistent_rehashed_phases(self):
        for phase, field, value in (
            ("failure", "helper_exit", False),
            ("same", "cursor", 2),
            ("shrink", "nodes", [4, 1]),
            ("shrink", "retired", []),
            ("shrink", "counts", [16, 0, 34, 12]),
            ("rollback", "checkpoints", dict(interval=1, commits=2, skipped={})),
            ("repeat", "checkpoint_sha256", "1" * 64),
            ("repeat", "rng", ["a" * 64, "b" * 64]),
            ("absent", "updates", 4),
            ("absent", "validation", 10.),
            ("compact", "losses", [1., 0., 3., 3.]),
            ("compact", "helpers", []),
        ):
            data = deepcopy(self.runs["cpu"])
            data.pop("sha256")
            data["phases"][phase][field] = value
            data["sha256"] = study._digest(data)
            with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                study.verify(data)
