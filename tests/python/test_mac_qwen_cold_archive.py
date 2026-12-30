"""Offline integrity checks for delivery measurements, exports and reloads."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import check_qwen_cold as archive
from benchmarks import qwen_delivery as delivery


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class MacColdArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = archive._load(archive.DEFAULT)

    def setUp(self):
        self.data = deepcopy(self.original)
        self.trials = self.data["trials"]
        self.learn = [next(r for r in trial["requests"] if r["requested"] == "learn") for trial in self.trials]
        self.first = self.learn[0]
        self.one, self.two = self.first["execution"]["tasks"]
        self.report = self.one["attempts"][0]["result"]["report"]
        self.proof = self.data["reload"]

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            archive.verify(self.data)

    def test_full_replay(self):
        summary = archive.verify(self.data)
        self.assertEqual(len(summary["rounds"]), 4)
        self.assertEqual(summary["reload"]["count"], 40)
        self.assertEqual(summary["bytes_per_adapter"], [2175168])
        self.assertEqual([r["decision"]["action"] for r in summary["rounds"][:2]], ["first", "confirm"])
        self.assertTrue(all(len(t["requests"]) == 5 for t in self.trials))

    def test_sources_and_input_digest(self):
        self.data["controller"]["examples/qwen_deliver.py"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Source files"):
            archive.verify(self.data, check_sources=True)
        self.data["preflight"]["weights"]["sha256"] = "0" * 64
        self.reject("preflight")

    def test_changed_budget(self):
        self.learn[1]["remaining"] += 1
        self.reject("horizon")

    def test_cannot_substitute_fixed_or_warm_history(self):
        self.first["plan"] = self.learn[1]["plan"]
        self.reject("preceding learning")

    def test_never_mark_first_measurement_as_a_measured_winner(self):
        self.first["decision"]["action"] = "execute"
        self.reject("preceding learning")

    def test_wrong_confirmation(self):
        self.learn[1]["execution"].pop("confirmation")
        self.reject("confirmation")

    def test_changed_time_invalidates_later_planning(self):
        self.first["execution"]["makespan_seconds"] += 1
        self.first["seconds"] += 1
        self.reject("preceding learning")

    def test_no_overlap(self):
        shift = self.one["end_seconds"]
        for r in (self.two, self.two["attempts"][0]):
            r["start_seconds"] += shift
            r["end_seconds"] += shift
        self.two["attempts"][0]["elapsed_seconds"] = self.two["end_seconds"] - self.two["start_seconds"]
        self.first["execution"]["makespan_seconds"] += shift
        self.first["seconds"] += shift
        self.reject("overlap")

    def test_invalid_timer(self):
        self.first["seconds"] = self.first["execution"]["makespan_seconds"] * .9
        self.reject("shorter")

    def test_export_must_be_complete_and_timed(self):
        self.report["adapter_export"]["tensor_count"] -= 1
        self.reject("size")
        self.report["adapter_export"]["tensor_count"] += 1
        self.report["time_scope"] = "training only"
        self.reject("time scope")

    def test_duplicate_reload_path(self):
        item = self.proof["deliveries"]
        item[1]["path"] = item[0]["path"]
        self.reject("adapter path")

    def test_forged_reload(self):
        item = self.proof["deliveries"][0]
        item["sha256"] = "f" * 64
        self.reject("Reloaded weights")

    def test_unreported_regression(self):
        self.proof["deliveries"][0]["validation_loss"] += .1
        self.reject("after loading")

    def test_tampered_aggregate(self):
        self.proof["max_gap"] += .01
        self.reject("maximum gap")

    def test_cross_seed_or_host_confusion(self):
        self.report["workers"][0]["host_sha256"] = archive.HOSTS[1]
        self.reject("worker identity")

    def test_transfer_loss_does_not_publish_partial_adapter(self):
        args = SimpleNamespace(port=29597, fixture=Path("."), model_dir=Path("."))
        with TemporaryDirectory() as folder, patch.object(delivery, "_remote_job") as copy:
            root = Path(folder)
            def interrupted(args, remote, prefix, stage, log):
                (stage / "adapter").mkdir()
                (stage / "adapter" / "adapter_config.json").write_text("{}")
                raise OSError("interrupted")
            copy.side_effect = interrupted
            with self.assertRaisesRegex(OSError, "interrupted"):
                delivery.deliver(args, root, 5, "single_b", archive.HOSTS)
            self.assertEqual([p.name for p in root.iterdir()], ["5.log"])


if __name__ == "__main__":
    unittest.main()
