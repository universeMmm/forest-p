"""Forecast and recheck synthetic Qwen jobs without training or reading a model."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, patch

from benchmarks import plan_qwen_jobs as planner
from benchmarks.qwen_cluster import _digest
from benchmarks.run_qwen_jobs import order
if __package__:
    from .test_audit_qwen_jobs import _case, _run
    from .test_compare_qwen_cluster import _rehash
else:
    from test_audit_qwen_jobs import _case, _run
    from test_compare_qwen_cluster import _rehash


def _sample(index, seeds=None):
    case = _case()
    case["order"] = order(index)
    case["seeds"] = seeds or [seed + 2 * index for seed in case["seeds"]]
    for name, strategy in case["strategies"].items():
        for row, seed in zip(strategy["runs"], case["seeds"]):
            row.update(seed=seed, file=f"{name}-{seed}.json")
            report = row["report"]
            # One epoch of 64 documents at batch size two.
            report["contract"].update(seed=seed, initial_adapter_sha256=_digest(seed), steps=32, max_length=64)
            report["history"] = [dict(step) for step in report["history"] * 16]
            report.update(optimizer_steps=32, valid_tokens=sum(s["valid_tokens"] for s in report["history"]))
            for worker in report["workers"]:
                worker["starts"] *= 16
                worker["samples"] *= 16
            _rehash(report)
    return case


def _data(count=2):
    return dict(accelerator="mps", cpu_threads=2, epochs=1, cases=[_sample(i) for i in range(count)],
                fixture_sha256={"train": _digest("train fixture"), "validation": _digest("validation fixture")})


class ReplayTests(unittest.TestCase):
    def test_reject_missing_or_corrupted_calibration(self):
        data = _data()
        _run(data["cases"][0], "split")["report"]["validation_loss"] += .1
        for value in (None, {}, {"cases": []}, data):
            with self.subTest(missing=value is not data), self.assertRaisesRegex(ValueError, "calibration"):
                planner.replay(value)

    def test_only_first_pair_informs_forecasts(self):
        data = _data(3)
        calibration = planner.replay(dict(data, cases=data["cases"][:1]))
        self.assertEqual(calibration["summary"], {})
        self.assertEqual(calibration["calibration_wall_s"], 28.)
        forecasts = calibration["forecasts"]
        self.assertEqual((forecasts["measured"]["placement"], forecasts["measured"]["predicted_s"]),
                         ("split", 3.))
        self.assertEqual((forecasts["isolated"]["placement"], forecasts["isolated"]["predicted_s"]),
                         ("reverse", 4.5))

        # The first holdout now strongly favors reverse. The second still favors split.
        data["cases"][1]["strategies"]["split"]["wall_s"] = 8.
        before = deepcopy(data)
        result = planner.replay(data)
        self.assertEqual(data, before)
        self.assertTrue(result["valid"])
        self.assertEqual(result["forecasts"], forecasts)
        first, second = result["holdouts"]
        self.assertEqual([first["seeds"], second["seeds"]], [[598, 599], [600, 601]])
        self.assertEqual(first["audit"]["fastest"], "reverse")
        self.assertEqual(first["measured"]["observed_s"], 8.)
        self.assertEqual(first["measured"]["prediction_error_s"], -5.)
        self.assertAlmostEqual(first["measured"]["saved_vs_single_percent"], -100 / 7)
        self.assertAlmostEqual(first["measured"]["saved_vs_joint_percent"], -100 / 3)
        self.assertEqual(first["isolated"]["gap_percent"], 0.)
        self.assertEqual(second["measured"]["gap_percent"], 0.)
        summary = result["summary"]["measured"]
        self.assertEqual((summary["median_gap_percent"], summary["worst_gap_percent"]), (50., 100.))
        self.assertEqual(summary["median_abs_error_s"], 2.5)

    def test_seed_reuse_across_calibration_or_holdouts_invalidates_summary(self):
        data = _data(2)
        for seed in (596, 599):
            with self.subTest(repeated=seed):
                result = planner.replay(dict(data, cases=[*data["cases"], _sample(2, [600, seed])]))
                self.assertFalse(result["valid"])
                self.assertEqual(result["summary"], {})
                first, repeated = result["holdouts"]
                self.assertIsNotNone(first["measured"])
                self.assertIn("Reused seed", repeated["audit"]["errors"])
                self.assertIsNone(repeated["audit"]["fastest"])
                self.assertIsNone(repeated["measured"])
                self.assertIsNone(repeated["isolated"])

    def test_consistent_environment_change_and_failed_run_remain_visible(self):
        data = _data(3)
        for entry in data["cases"][1]["strategies"].values():
            for row in entry["runs"]:
                for worker in row["report"]["workers"]:
                    worker["host_sha256"] = _digest("other host")
        _run(data["cases"][2], "joint").update(status=9)
        result = planner.replay(data)
        changed, failed = result["holdouts"]
        self.assertFalse(result["valid"])
        self.assertIn("Changed workload or environment", changed["audit"]["errors"])
        self.assertIn("status 9", " ".join(failed["audit"]["errors"]))
        self.assertEqual(result["summary"], {})
        for case in (changed, failed):
            self.assertIsNone(case["measured"])
            self.assertIsNone(case["isolated"])


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.data = _data()
        self.args = SimpleNamespace(execute_case=2, max_retries=0, corpus="corpus", run_dir="mocked")
        mocks = patch.multiple(planner, _identity=DEFAULT, prepare=DEFAULT, launch=DEFAULT, read_report=DEFAULT)
        self.io = mocks.start()
        self.addCleanup(mocks.stop)
        self.io["_identity"].return_value = "a"
        self.io["prepare"].return_value = self.data["fixture_sha256"]

    def test_unmatched_serial_mix_has_no_score_or_execution(self):
        strategies = self.data["cases"][0]["strategies"]
        for name in ("split", "reverse"):
            strategies[name]["wall_s"] = 20.
        # The first task is quickest alone, the second on the joint device.
        # No measured control uses this serial combination.
        first, second = strategies["joint"]["runs"]
        first["end_s"] = 3.5
        second.update(start_s=3.5, end_s=6.)
        review = planner.replay(self.data)
        self.assertTrue(review["valid"])
        self.assertEqual(review["forecasts"]["measured"]["predicted_s"], 5.)
        self.assertIsNone(review["forecasts"]["measured"]["placement"])
        self.assertIsNone(review["holdouts"][0]["measured"])
        self.assertNotIn("measured", review["summary"])
        self.assertIn("isolated", review["summary"])
        with self.assertRaisesRegex(ValueError, "No matching control"):
            planner.execute_case(self.data, review, self.args)
        self.io["prepare"].assert_not_called()
        self.io["launch"].assert_not_called()

    def test_only_validated_holdouts_on_matching_host_and_settings(self):
        review = planner.replay(self.data)
        for index, valid in ((1, True), (3, True), (2, False)):
            self.args.execute_case = index
            with self.subTest(index=index, valid=valid), self.assertRaisesRegex(ValueError, "held-out"):
                planner.execute_case(self.data, dict(review, valid=valid), self.args)
        self.args.execute_case = 2
        for change in (dict(cpu_threads=1), dict(epochs=2), dict(epochs=True), dict(accelerator="cuda:2")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                planner.execute_case(dict(self.data, **change), review, self.args)
        self.io["_identity"].return_value = "unrelated host"
        with self.assertRaisesRegex(ValueError, "host"):
            planner.execute_case(self.data, review, self.args)
        self.io["prepare"].assert_not_called()
        self.io["_identity"].return_value = "a"
        self.io["prepare"].return_value = dict(self.data["fixture_sha256"], train=_digest("changed"))
        with self.assertRaisesRegex(ValueError, "Fixture"):
            planner.execute_case(self.data, review, self.args)
        self.io["launch"].assert_not_called()

    def test_execution_refuses_settings_the_launcher_cannot_reproduce(self):
        original = planner.replay(self.data)
        for field, value in (("max_length", 32), ("batch_size", 4), ("lr", .001), ("lora_rank", 4),
                             ("alpha", 8), ("microbatch_size", 2)):
            review = deepcopy(original)
            settings = review["calibration"]["scenario"]
            target = settings["workers"][-1] if field == "microbatch_size" else settings["contract"]
            target[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "matching settings"):
                planner.execute_case(self.data, review, self.args)
        self.io["prepare"].assert_not_called()
        self.io["launch"].assert_not_called()

    def test_execute_measured_assignment_retries_only_the_failed_quality_check(self):
        case = self.data["cases"][1]
        case["strategies"]["split"]["wall_s"] = 8.
        review = planner.replay(self.data)
        self.args.max_retries = 1

        def launch(args, folder, seed, device, label, origin):
            return dict(seed=seed, device=device, start_s=0., end_s=3., status=0, file=f"{label}-{seed}.json")

        def read_report(folder, row):
            index = case["seeds"].index(row["seed"])
            report = deepcopy(_run(case, row["device"], index)["report"])
            if row["file"] == "planned-1-598.json":
                report["validation_loss"] += .1
            return report

        self.io["launch"].side_effect = launch
        self.io["read_report"].side_effect = read_report
        result = planner.execute_case(self.data, review, self.args)
        self.assertTrue(result["quality_ok"], result["tasks"])
        self.assertEqual((result["case_number"], result["seeds"], result["placement"]), (2, [598, 599], "split"))
        self.assertEqual((result["retries"], result["failed_attempts"]), (1, 1))
        self.assertCountEqual([call.args[2:5] for call in self.io["launch"].call_args_list],
                              [(598, "accelerator", "planned-1"), (598, "accelerator", "planned-2"),
                               (599, "cpu", "planned-1")])
        first = next(t for t in result["tasks"] if t["task"] == "first")
        self.assertEqual(first["attempts"][0]["failure"], "quality_failed")
        self.assertIn("validation_loss", " ".join(first["attempts"][0]["result"]["errors"]))
