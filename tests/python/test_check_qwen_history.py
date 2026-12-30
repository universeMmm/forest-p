"""Replay and perturb the archived Qwen study without any training."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from statistics import median
import unittest

from benchmarks.check_qwen_history import main, replay
from benchmarks.qwen_cluster import _digest


def _row(record, index=0):
    return record["execution"]["tasks"][index]["attempts"][0]["result"]["run"]


class CheckHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "benchmarks" / "history-m5.json"
        cls.archive = json.loads(path.read_bytes())

    def test_archive_replay_and_end_to_end_errors(self):
        data = deepcopy(self.archive)
        result = replay(data)
        self.assertEqual(data, self.archive)
        records = data["records"]
        self.assertAlmostEqual(result["collection_s"], sum(r["wall_s"] for r in records[:3]))
        self.assertFalse(result["before_overlap"]["parallel"])
        self.assertLessEqual(result["max_validation_loss_difference"], result["max_abs_difference"])
        self.assertLessEqual(result["max_abs_difference"], .0002)
        self.assertEqual(len(result["holdouts"]), data["holdouts"])
        pair_times = [records[2]["execution"]["makespan_seconds"]]
        solo = records[1]["execution"]["makespan_seconds"]
        for i, row in enumerate(result["holdouts"], 1):
            pair = {r["kind"]: r for r in records if r["index"] == i}
            actual, serial = pair["history"]["wall_s"], pair["control"]["wall_s"]
            self.assertEqual(row["seeds"], pair["history"]["seeds"])
            self.assertEqual(row["devices"], ["cpu", "mps"])
            self.assertAlmostEqual(row["saved_vs_serial_percent"], 100 * (serial - actual) / serial)
            self.assertAlmostEqual(row["history_abs_error_s"], abs(median(pair_times) - actual))
            self.assertAlmostEqual(row["isolated_abs_error_s"], abs(solo - actual))
            pair_times.append(pair["history"]["execution"]["makespan_seconds"])
        for field, worst in (("saved_vs_serial_percent", min), ("history_abs_error_s", max),
                             ("isolated_abs_error_s", max)):
            values = [h[field] for h in result["holdouts"]]
            self.assertAlmostEqual(result["summary"]["median_" + field], median(values))
            self.assertAlmostEqual(result["summary"]["worst_" + field], worst(values))
        with redirect_stdout(StringIO()) as out:
            main([])
        self.assertEqual(json.loads(out.getvalue()), result)

    def test_seal_optional_for_legacy_archives_and_controls_never_feed_forward(self):
        data = deepcopy(self.archive)
        original = replay(data)
        plan = data["records"][3]["plan"]
        plan["history"].pop("seal", None)
        plan["history"]["seal"] = _digest(plan)
        data["records"][4]["wall_s"] += 10.
        result = replay(data)
        self.assertNotEqual(original["holdouts"][0]["serial_s"], result["holdouts"][0]["serial_s"])
        for a, b in zip(result["holdouts"], original["holdouts"]):
            self.assertEqual(a["predicted_s"], b["predicted_s"])
        plan["history"]["seal"] = _digest("wrong")
        with self.assertRaisesRegex(ValueError, "seal"):
            replay(data)

    def reject_changes(self, changes):
        for path, value in changes:
            with self.subTest(path=path):
                data = deepcopy(self.archive)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(data)

    def test_order_fresh_seeds_and_settings(self):
        self.reject_changes([
            (["holdouts"], True), (["first_seed"], 2**64 - 1), (["initial"], "hit"),
            (["changed_environment"], "hit"), (["records", 0, "index"], False),
            (["records", 3, "kind"], "control"), (["records", 3, "seeds"], self.archive["records"][0]["seeds"]),
            (["settings", "epochs"], True), (["settings", "target"], 5.),
            (["settings", "microbatch_size"], 2), (["settings", "cpu_threads"], 999),
            (["records"], self.archive["records"][:-1]), (["records", 1], None),
        ])
        data = deepcopy(self.archive)
        data["records"][3:5] = reversed(data["records"][3:5])
        with self.assertRaises(ValueError):
            replay(data)

    def test_recording_resources_and_clocks(self):
        pair = ["records", 2, "execution"]
        task = pair + ["tasks", 0]
        attempt = task + ["attempts", 0]
        run = attempt + ["result", "run"]
        self.reject_changes([
            (["records", 0, "wall_s"], .01), (["records", 2, "plan_s"], 5.),
            (pair + ["makespan_seconds"], float("nan")), (pair + ["history", "batches"], 2),
            (pair + ["quality_ok"], 1), (task + ["resources"], ["mps"]), (task + ["retries"], 1),
            (attempt + ["elapsed_seconds"], 0.), (attempt + ["attempt"], True),
            (run + ["device"], "accelerator"), (run + ["file"], "wrong.json"),
            (run + ["seed"], 0), (run + ["status"], False), (run + ["end_s"], 1.e6),
        ])

    def test_process_overlap_required_even_when_callbacks_overlap(self):
        data = deepcopy(self.archive)
        pair = data["records"][2]
        first, second = _row(pair), _row(pair, 1)
        for row in (first, second):
            row["report"].update(wall_seconds=1., training_seconds=.5, validation_before_seconds=.1,
                                 validation_seconds=.1)
            row["report"]["workers"][0]["trainer_init_seconds"] = .1
        first["end_s"] = first["start_s"] + 2.
        second["start_s"] = first["end_s"] + .1
        with self.assertRaisesRegex(ValueError, "overlap"):
            replay(data)

    def test_quality_threshold_step_tokens_and_same_seed_contract(self):
        report = ["records", 3, "execution", "tasks", 0, "attempts", 0, "result", "run", "report"]
        self.reject_changes([
            (report + ["validation_before"], 4.65), (report + ["validation_loss"], 4.6501),
            (report + ["validation_loss"], 4.), (report + ["contract", "max_length"], 128),
            (report + ["contract", "initial_adapter_sha256"], _digest("other")),
            (report + ["workers", 0, "samples", 1], 1), (report + ["validation_tokens"], 1),
        ])
        data = deepcopy(self.archive)
        report = _row(data["records"][3])["report"]
        a, b = report["history"][:2]
        a["valid_tokens"] -= 1
        b["valid_tokens"] += 1
        report["workers"][0]["trajectory_sha256"] = _digest(report["history"])
        with self.assertRaisesRegex(ValueError, "quality"):
            replay(data)

    def test_environment_drift_within_a_complete_new_group(self):
        data = deepcopy(self.archive)
        for record in data["records"][3:5]:
            for i in range(2):
                _row(record, i)["report"]["workers"][0]["torch"] = "another version"
        with self.assertRaisesRegex(ValueError, "environment"):
            replay(data)

    def test_history_must_explain_recommendations_and_measured_durations(self):
        archived = ["records", 3, "plan"]
        self.reject_changes([
            (["before_overlap", "history", "observations", 0, "seconds"], 1.),
            (["final_plan", "history", "snapshot"], _digest("stale")),
            (archived + ["selected"], "single"), (archived + ["plans", "independent", "makespan_seconds"], 1.),
            (archived + ["history", "observations", 1, "samples"], 2),
            (archived + ["history", "observations", 1, "seconds"], 15.),
            (archived + ["history", "context"], _digest("other")),
            (archived + ["concurrent_evidence", 0, "assignments", "first"], ["mps"]),
        ])
