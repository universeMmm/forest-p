"""Offline checks for the archived three-host trials."""
import json
from pathlib import Path
import runpy
import unittest


check = runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/check_fleet.py"))
verify = check["verify"]


class FleetReportTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(check["DEFAULT"].read_bytes())
        self.rows = {(len(r["seeds"]), r["block"], r["action"]): r for r in self.data["rows"]}

    def test_replay(self):
        report = verify(self.data)
        self.assertEqual((report["trials"], report["jobs"]), (78, 154))
        for count, result in ((1, report["single"]), (3, report["sweep"])):
            self.assertEqual(len(result["cases"]), 2)
            for case in result["cases"]:
                manual = [r["wall_s"] for (n, block, action), r in self.rows.items()
                          if n == count and block == case["block"] and action not in
                          ("history", "zero", "probe", "reuse")]
                held = self.rows[count, case["block"], "history"]
                self.assertEqual(result["history_choice"], held["chosen"])
                self.assertAlmostEqual(case["gap_pct"]["history"], 100 * (held["wall_s"] / min(manual) - 1))

    def test_reject_changed_evidence(self):
        trio = self.rows[3, 0, "trio"]["jobs"][0]
        probe = self.rows[1, 2, "probe"]["selection"]
        changes = [
            (self.data["files"], "examples/forecast.py", "0" * 64),
            (self.rows[1, 0, "m5cpu"], "elapsed_s", .9),
            (self.rows[3, 3, "history"]["plan"], "predicted_s", 1000.),
            (self.rows[1, 2, "mixed"]["selection"], "ranks", [0, 4]),
            (probe["forecasts"][0], "projected_seconds", .01),
            (probe, "ranks", [4] if probe["ranks"] != [4] else [0]),
            (self.rows[3, 0, "parallel"]["spans"][0], 1, 0.),
            (trio["workers"][0]["indices"][2], 0, 1),
            (trio["workers"][1], "digest", "f" * 64),
            (trio["quality"], "optimizer_steps", 47),
            (trio["quality"], "max_loss_difference", float("nan")),
            (trio, "validation", trio["validation"] + 1),
        ]
        for item, key, value in changes:
            with self.subTest(key=key):
                original, item[key] = item[key], value
                with self.assertRaises(ValueError):
                    verify(self.data)
                item[key] = original

    def test_incomplete_matrix(self):
        self.data["rows"].pop()
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_command_cost_and_fallback(self):
        receipts = json.loads(check["COMMANDS"].read_bytes())
        result = check["verify_commands"](self.data, receipts)
        self.assertEqual(set(result["sweep"]["gap_pct"]), {"auto", "safe"})
        cautious = next(row for row in receipts["rows"] if row["variant"] == "safe")
        for row, key, bad in [(cautious, "chosen", "parallel"), (cautious, "command_s", 0),
                              (receipts["absence"][0], "unavailable", []),
                              (receipts["absence"][2], "prices_s", {"m5cpu": 1.25})]:
            saved = row[key]
            row[key] = bad
            with self.assertRaises(ValueError):
                check["verify_commands"](self.data, receipts)
            row[key] = saved


if __name__ == "__main__":
    unittest.main()
