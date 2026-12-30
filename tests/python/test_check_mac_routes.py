"""Offline recomputation must reject changed rows even after resealing a report."""
from copy import deepcopy
import json
import unittest

from benchmarks import check_mac_routes as review


class MacReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(review.DEFAULT.read_bytes())

    def test_archive(self):
        result = review.verify(self.data)
        self.assertEqual(result["trials"], 54)
        self.assertEqual(len(result["cases"]), 4)
        self.assertTrue(all(r["best_direct"] in review.NAMES for r in result["cases"]))

    def test_reject_mutations(self):
        cases = [
            ("history", lambda r: r["plan"]["observations"].pop()),
            ("history", lambda r: r["plan"].update(predicted_s=17)),
            ("local-mps", lambda r: r["result"]["workers"][0]["indices"][1].pop()),
            ("remote-cpu", lambda r: r["result"]["quality"].update(max_state_difference=-1.)),
            ("probe", lambda r: r["selection"]["forecasts"][0]["step_seconds"].reverse()),
            ("probe", lambda r: r["selection"].update(completed=0)),
            ("reuse", lambda r: r["selection"].update(source="budget")),
            ("reuse", lambda r: r["selection"]["forecasts"].pop()),
            ("pair", lambda r: r["result"]["workers"][0].update(state="0"*64)),
            ("pair", lambda r: r["result"]["workers"][0].update(node=1)),
            ("zero", lambda r: r["selection"].update(selected=[1])),
            ("zero", lambda r: r["result"].update(validation=.5)),
        ]
        for action, mutate in cases:
            with self.subTest(action=action):
                data = deepcopy(self.data)
                entry = next(r for r in data["rows"] if r["variant"] == "base" and r["action"] == action)
                mutate(entry["receipt"])
                del data["sha256"]
                data["sha256"] = review._seal(data)
                with self.assertRaises(ValueError):
                    review.verify(data)

    def test_missing_and_out_of_order(self):
        with self.assertRaises(ValueError):
            review.summary(self.data["rows"][:-1], self.data["first_seed"])
        with self.assertRaises(ValueError):
            review.summary(list(reversed(self.data["rows"])), self.data["first_seed"])

