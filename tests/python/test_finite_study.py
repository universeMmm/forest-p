"""Offline gate for the seven-arm comparison, including unencoded worker receipts."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks import validate_finite_plan as study


class FiniteStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(study.__file__).with_name("finite-m5-dev54.json")
        cls.data = json.loads(path.read_bytes())

    def test_generation_and_offline_replay_use_the_same_order_type(self):
        self.assertEqual(study.verify(self.data), self.data["summary"])
        data = deepcopy(self.data)
        for block, (seed, order) in zip(data["blocks"], study._blocks(), strict=True):
            self.assertEqual(seed, block["seed"])
            block["order"] = order
        self.assertEqual(study.verify(data), self.data["summary"])
        self.assertEqual(data["summary"]["runs"], 46)

    def test_reject_malformed_or_incomplete_comparisons(self):
        for key, value in (("device", "cuda:0"), ("counts", [1]), ("seconds", -1.),
                           ("validation", 843.), ("losses", [0.] * 12)):
            data = deepcopy(self.data)
            data["blocks"][0]["runs"]["interval"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.verify(data)
        data = deepcopy(self.data)
        data["blocks"][0]["runs"]["probe"]["decision"]["candidates"] = 1
        with self.assertRaises(ValueError):
            study.verify(data)
        data = deepcopy(self.data)
        data["controls"].pop()
        with self.assertRaises(ValueError):
            study.verify(data)
        data = deepcopy(self.data)
        data["blocks"][-1]["runs"]["mps"]["check"]["max_optimizer_difference"] = 1.0
        with self.assertRaises(ValueError):
            study.verify(data)
