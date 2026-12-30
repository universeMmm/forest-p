"""Cold process receipts must preserve the complete comparable set."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks import validate_experiment_cli as study


class ExperimentCliStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(study.__file__).with_name("experiment-cli-m5-dev54.json")
        cls.data = study._load(path)

    def test_rescore_all_pairs(self):
        summary = study.verify(self.data)
        self.assertEqual(summary["trainings"], 76)
        self.assertEqual(summary["submissions"], 38)
        self.assertLessEqual(summary["max_gap"], study.TOL)
        self.assertEqual(len(summary["choices"]), 6)
        self.assertGreater(summary["chosen_including_collection_s"], summary["chosen_total_s"])

    def test_even_a_rehashed_mutation_fails(self):
        for path, value in ((("advice", "remaining"), 1), (("history",), "failed"),
                            (("seconds",), .000001), (("workload",), "f" * 64),
                            (("tasks", 0, "check", "max_state_difference"), 1.),
                            (("tasks", 1, "seed"), 1234), (("tasks", 1, "reload"), .9),
                            (("tasks", 0, "export_sha256"), "unchecked")):
            data = deepcopy(self.data)
            current = data["blocks"][2]["runs"]["learn"]
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = value
            data.pop("sha256")
            data["sha256"] = study._digest(data)
            with self.subTest(path=path), self.assertRaises(ValueError):
                study.verify(data)

    def test_missing_and_crossed_observations(self):
        for alteration in ("drop", "move"):
            data = deepcopy(self.data)
            if alteration == "drop":
                data["blocks"][1]["runs"].pop("accelerator")
            else:
                data["blocks"][0], data["blocks"][4] = data["blocks"][4], data["blocks"][0]
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                study.evaluate(data)
