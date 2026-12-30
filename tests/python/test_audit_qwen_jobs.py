"""Offline evidence checks for the five local Qwen placements."""
from copy import deepcopy
import math
import unittest

from benchmarks.audit_qwen_jobs import audit, check_repeat
from benchmarks.qwen_cluster import _digest
from benchmarks.run_qwen_jobs import PLACEMENTS, order
if __package__:
    from .test_compare_qwen_cluster import _rehash, _report
else:
    from test_compare_qwen_cluster import _rehash, _report


def _case(accelerator="mps"):
    seeds = [596, 597]
    strategies = {}
    for name, devices in PLACEMENTS.items():
        runs = []
        parallel = name in ("split", "reverse")
        for i, (device, seed) in enumerate(zip(devices, seeds)):
            joint = device == "joint"
            hardware = [accelerator, "cpu"] if joint else [accelerator if device == "accelerator" else "cpu"]
            report = _report("local-pair" if joint else "single", hardware, ["a"] * len(hardware), 2. + .01 * i)
            report["contract"].update(seed=seed, initial_adapter_sha256=_digest(seed))
            report["validation_loss"] += .2 * i  # Seed-specific objectives must remain separate.
            start = i * (.25 if parallel else 3.)
            runs.append(dict(device=device, seed=seed, status=0, file=f"{name}-{seed}.json",
                             start_s=start, end_s=start + 2.5, report=report))
        wall = {"split": 3., "reverse": 4., "joint": 6., "accelerator": 7., "cpu": 8.}[name]
        strategies[name] = dict(runs=runs, wall_s=wall)
    return dict(strategies=strategies, order=order(1), seeds=seeds)


def _run(case, name, i=0):
    return case["strategies"][name]["runs"][i]


class RepeatEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.case = _case()

    def repeat(self, device="accelerator", index=0):
        return dict(deepcopy(_run(self.case, device, index)), file="repeat.json")

    def test_each_launch_kind_and_seed_compares_only_new_to_prior(self):
        for i in (0, 1):
            _run(self.case, "split", i)["report"]["validation_before"] += .00009
            _run(self.case, "reverse", i)["report"]["validation_before"] -= .00009
        self.assertTrue(audit(self.case, "mps")["valid"])
        before = deepcopy(self.case)
        for device in ("accelerator", "cpu", "joint"):
            for i in (0, 1):
                result = check_repeat(self.case, i, self.repeat(device, i))
                self.assertTrue(result["quality_ok"], result["errors"])
                self.assertAlmostEqual(result["max_abs_difference"], .00009)
        self.assertEqual(self.case, before)

    def test_repeat_must_match_both_concurrent_references(self):
        for label in ("split", "reverse"):
            case = _case()
            old = _run(case, label)["report"]
            run = self.repeat("joint")
            for report, delta in [(old, .00015), (run["report"], -.00015)]:
                report["history"][1]["loss"] += delta
                _rehash(report)
            self.assertTrue(audit(case, "mps")["valid"])
            result = check_repeat(case, 0, run)
            self.assertFalse(result["quality_ok"])
            self.assertIn("trajectory step 2", " ".join(result["errors"]))
            self.assertAlmostEqual(result["max_abs_difference"], .0003)

    def test_bad_repeat_process_or_input_does_not_raise(self):
        for change in ({"seed": 597}, {"device": "reverse"}, {"device": "cpu"}, {"status": False},
                       {"status": 1}, {"error": "timeout"}, {"start_s": -.1}, {"start_s": math.nan},
                       {"end_s": math.inf}, {"end_s": .8}, {"report": None}, {"report": {}}):
            with self.subTest(change=change):
                result = check_repeat(self.case, 0, dict(self.repeat(), **change))
                self.assertFalse(result["quality_ok"])
                self.assertTrue(result["errors"])
        for index in (True, -1, 2, None):
            self.assertFalse(check_repeat(self.case, index, self.repeat())["quality_ok"])
        self.assertFalse(check_repeat(self.case, 0, None)["quality_ok"])
        self.assertFalse(check_repeat({}, 0, self.repeat())["quality_ok"])

    def test_repeat_contract_worker_and_loss_validation(self):
        for device in ("accelerator", "cpu", "joint"):
            for key, value in (("initial_adapter_sha256", _digest("new")), ("lr", .1),
                               ("host_sha256", _digest("other")), ("torch", "changed"), ("cpu_threads", 3)):
                run = self.repeat(device)
                report = run["report"]
                target = report["contract"] if key in report["contract"] else report["workers"][-1]
                target[key] = value
                with self.subTest(device=device, field=key):
                    result = check_repeat(self.case, 0, run)
                    self.assertFalse(result["quality_ok"])
                    self.assertIsNone(result["max_abs_difference"])
            run = self.repeat(device)
            run["report"]["validation_loss"] += .05
            result = check_repeat(self.case, 0, run)
            self.assertFalse(result["quality_ok"])
            self.assertAlmostEqual(result["max_abs_difference"], .05)


class JobAuditTests(unittest.TestCase):
    def invalid(self, case, message, accelerator="mps"):
        result = audit(case, accelerator)
        self.assertFalse(result["valid"])
        self.assertIsNone(result["fastest"])
        self.assertIn(message, " ".join(result["errors"]))
        return result

    def test_fastest_parent_wall_rotation_and_per_seed_differences(self):
        for device in ("mps", "cuda:0", "cuda:2"):
            case = _case(device)
            _run(case, "reverse", 1)["report"]["validation_before"] += .00012
            before = deepcopy(case)
            result = audit(case, device)
            self.assertEqual(case, before)
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["fastest"], "split")
            self.assertEqual(result["wall_s"]["split"], 3.)
            self.assertEqual(result["overlap_s"]["split"], 2.25)
            self.assertEqual(result["overlap_s"]["joint"], 0.)
            self.assertEqual([row["seed"] for row in result["differences"]], case["seeds"])
            self.assertAlmostEqual(result["max_abs_difference"], .00012)
            self.assertEqual(result["scenario"]["workers"][0]["device"], device)
            self.assertNotIn("initial_adapter_sha256", result["scenario"]["contract"])

    def test_process_windows_must_demonstrate_placement(self):
        for name, start, message in (("cpu", 2., "serial"), ("joint", 0., "serial"),
                                     ("split", 2.5, "did not overlap"), ("reverse", 4., "did not overlap")):
            case = _case()
            case["strategies"][name]["wall_s"] = 8.
            _run(case, name, 1).update(start_s=start, end_s=start + 2.5)
            with self.subTest(name=name):
                self.invalid(case, message)
        case = _case()
        _run(case, "accelerator").update(start_s=4., end_s=6.5)
        _run(case, "accelerator", 1).update(start_s=0., end_s=3.)
        self.invalid(case, "out of seed order")

    def test_invalid_outer_clock_or_report_not_inside_process(self):
        for field, value in (("wall_s", math.inf), ("wall_s", 0.), ("end_s", 3.1), ("end_s", math.nan),
                             ("start_s", -.1), ("start_s", False), ("end_s", 1.5)):
            case = _case()
            item = case["strategies"]["split"] if field == "wall_s" else _run(case, "split")
            item[field] = value
            with self.subTest(field=field, value=value):
                self.invalid(case, "split")

    def test_detect_repeat_disagreement_hidden_by_separate_triples(self):
        for name, extra, index in (("accelerator", "split", 0), ("cpu", "split", 1),
                                   ("accelerator", "reverse", 1), ("cpu", "reverse", 0)):
            case = _case()
            for label, delta in [(name, .00015), (extra, -.00015)]:
                report = _run(case, label, index)["report"]
                report["history"][1]["loss"] += delta
                _rehash(report)
            with self.subTest(name=name, extra=extra):
                result = self.invalid(case, "trajectory step 2")
                self.assertAlmostEqual(result["max_abs_difference"], .0003)

    def test_process_failure_does_not_hide_quality_failure(self):
        case = _case()
        case["strategies"]["joint"]["errors"] = ["interrupted"]
        _run(case, "joint").update(status=9, report=None)
        _run(case, "reverse", 1)["report"]["validation_loss"] += .001
        result = self.invalid(case, "status 9")
        self.assertIn("interrupted", " ".join(result["errors"]))
        self.assertIn("missing Qwen report", " ".join(result["errors"]))
        self.assertIn("validation_loss", " ".join(result["errors"]))
        self.assertAlmostEqual(result["max_abs_difference"], .001)

    def test_invalid_order_seeds_files_and_topology(self):
        case = _case()
        self.invalid(dict(case, order=["cpu"] * 5), "permutation")
        self.invalid(dict(case, seeds=[1, 1]), "distinct")
        self.invalid(dict(case, seeds=[False, 597]), "distinct")
        self.invalid(dict(case, strategies={}), "all five")
        self.invalid(case, "local-pair", accelerator="cuda:0")
        self.invalid(case, "accelerator", accelerator="cpu")
        for field, value, error in [("file", "cpu-596.json", "reused"), ("seed", 597, "seed mismatch"),
                                    ("device", "cpu", "device mismatch"), ("status", False, "status")]:
            changed = deepcopy(case)
            _run(changed, "split")[field] = value
            self.invalid(changed, error)
        for name in PLACEMENTS:
            _run(case, name)["report"]["contract"]["seed"] = 123
        self.invalid(case, "differs from Qwen reports")

    def test_concurrent_reports_must_match_model_worker_and_history(self):
        for field, value, error in [("train_sha256", _digest("other"), "contract mismatch"),
                                    ("initial_adapter_sha256", _digest("other"), "contract mismatch"),
                                    ("host_sha256", _digest("other"), "host_sha256"),
                                    ("microbatch_size", 2, "microbatch_size"),
                                    ("trajectory_sha256", _digest("wrong"), "trajectory digest")]:
            case = _case()
            report = _run(case, "reverse")["report"]
            target = report["contract"] if field in report["contract"] else report["workers"][0]
            target[field] = value
            with self.subTest(field=field):
                self.invalid(case, error)

    def test_cross_seed_invariants_and_local_software_build(self):
        case = _case()
        for name in PLACEMENTS:
            report = _run(case, name, 1)["report"]
            report["contract"]["lr"] = .0002
            for worker in report["workers"]:
                worker["cpu_threads"] += 1
        result = self.invalid(case, "scenario mismatch in contract")
        self.assertIn("scenario mismatch in workers", " ".join(result["errors"]))
        case = _case()
        for entry in case["strategies"].values():
            for run in entry["runs"]:
                for worker in run["report"]["workers"]:
                    if worker["device"] == "cpu":
                        worker["torch"] = "other"
        self.invalid(case, "inconsistent local torch")

    def test_missing_or_malformed_and_non_benchmark_reports(self):
        for value in (None, 1, {}, {"workers": [None]}, {"recovery": True}, {"adapter_export": True}):
            case = _case()
            _run(case, "split")["report"] = value
            self.invalid(case, "split")
        case = _case()
        _run(case, "joint")["report"]["workers"][0] = None
        self.invalid(case, "joint")
        case = _case()
        for entry in case["strategies"].values():
            for run in entry["runs"]:
                run["report"] = None
        result = self.invalid(case, "missing Qwen report")
        self.assertIsNone(result["max_abs_difference"])


if __name__ == "__main__":
    unittest.main()
