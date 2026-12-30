"""Offline replay and corruption tests for the delivered queue studies."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks import validate_pair_queue as study
from benchmarks import validate_queue_recovery as recovery

HERE = Path(study.__file__).parent


def change(source, keys, value):
    data = deepcopy(source)
    row = data
    for key in keys[:-1]:
        row = row[key]
    row[keys[-1]] = value
    return data


class QueueComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = study.loads((HERE / "pair-queue-m5-dev54.json").read_bytes())

    def test_all_seeds_and_strategies_are_counted(self):
        self.assertEqual(study.checksum(self.data), self.data["sha256"])
        summary = study.evaluate(self.data)
        self.assertEqual(summary, self.data["summary"])
        self.assertEqual(summary["submissions"], 48)
        self.assertEqual(summary["trainings"], 96)
        self.assertEqual(len(summary["fastest"]), 8)
        self.assertEqual(len(summary["policies"]["prefix"]["decisions"]), 8)
        self.assertEqual(summary["quality_ok"], max(summary[k] for k in (
            "max_spread", "max_train_spread", "max_reload_gap")) <= study.GATE)

    def test_recomputed_checksum_does_not_hide_changes(self):
        mutations = (
            (("seeds", 2), 1),
            (("rechecks", "cpu", "verified"), 7),
            (("rechecks", "prefix", "submitted"), 1),
            (("blocks", 0, "runs", "learn", "verified"), 1),
            (("blocks", 1, "runs", "prefix", "mode"), "cpu"),
            (("blocks", 0, "runs", "cpu", "tasks", 0, "valid_tokens"), 64),
            (("blocks", 0, "runs", "parallel", "tasks", 0, "devices"), ["cpu"]),
            (("blocks", 2, "runs", "joint", "tasks", 1, "updates"), 3),
            (("blocks", 3, "runs", "accelerator", "tasks", 1, "adapter_parameters"), 10),
            (("blocks", 4, "runs", "prefix", "tasks", 1, "revision"), "f"*64),
            (("blocks", 4, "runs", "learn", "evidence", "remaining"), 5),
            (("blocks", 7, "runs", "learn", "tasks", 0, "validation_difference"), .01),
            (("blocks", 7, "runs", "cpu", "seconds"), 0),
            (("blocks", 0, "runs", "joint", "workload"), "f"*64),
        )
        for keys, value in mutations:
            data = change(self.data, keys, value)
            data["sha256"] = study.checksum(data)
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                study.evaluate(data)

    def test_pair_loss_spread_independently_fails_the_quality_gate(self):
        data = deepcopy(self.data)
        task = data["blocks"][0]["runs"]["cpu"]["tasks"][0]
        task["training_validation"] = task["validation"] = 9.
        task["validation_difference"] = 0.
        self.assertFalse(study.evaluate(data)["quality_ok"])

    def test_missing_control_rejected(self):
        data = deepcopy(self.data)
        data["blocks"][0]["runs"].pop("parallel")
        with self.assertRaises(ValueError):
            study.evaluate(data)

    def test_no_receipt_reuse(self):
        data = deepcopy(self.data)
        block = data["blocks"][1]["runs"]
        block["cpu"]["receipt_sha256"] = block["prefix"]["receipt_sha256"]
        with self.assertRaises(ValueError):
            study.evaluate(data)

    def test_counterbalanced_start_and_explicit_prefix(self):
        for pos in range(len(study.ARMS)):
            self.assertEqual({study.order(n)[pos] for n in range(6)}, set(study.ARMS))
        self.assertEqual(study.first("prefix"), ["cpu", "parallel", "parallel", "cpu"])
        self.assertEqual(study.first("learn"), [])
        self.assertEqual(study.first("joint"), ["joint"]*8)


class QueueRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = recovery.load((HERE / "queue-recovery-cpu-dev54.json").read_bytes())

    def test_real_recovery(self):
        summary = recovery.validate(self.data)
        self.assertEqual(summary["attempts"], 3)
        self.assertEqual(summary["submitted_on_repeat"], 0)
        self.assertEqual(summary["reloaded"], 6)
        self.assertLessEqual(summary["max_reload_gap"], .0002)

    def test_missing_crash_or_false_acceptance_rejected(self):
        changes = (
            (("commands","fault","exit"), 0),
            (("commands","damaged","exit"), 0),
            (("progress","repeat",1), 1),
            (("progress","retry",0), 2),
            (("actions",2), "execute"),
            (("tasks",0,0,"export_verified"), False),
            (("tasks",1,0,"reload"), -1.),
            (("tasks",2,0,"quality_ok"), False),
            (("unchanged","prior",0), "a"*64),
            (("different_directories",), False),
            (("same_retrained_tensors",), False),
        )
        for keys, value in changes:
            data = change(self.data, keys, value)
            data.pop("sha256")
            data["sha256"] = recovery.digest(data)
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                recovery.validate(data)

    def test_reject_ambiguous_json(self):
        for reader in (study.loads, recovery.load):
            with self.assertRaises(ValueError):
                reader('{"seed": 1, "seed": 1}')


if __name__ == "__main__":
    unittest.main()
