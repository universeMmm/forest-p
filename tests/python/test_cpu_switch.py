"""Synthetic joint-cache competition cases, without training, GPU access or load generation."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import run_cpu_switch as study
from benchmarks.check_cpu_switch import replay
from benchmarks.qwen_cluster import _digest
from forest_p._device_selection import AutoDevices, _score
if __package__:
    from .test_check_cpu_load import _archive
    from .test_check_profile_reuse import _raw
else:
    from test_check_cpu_load import _archive
    from test_check_profile_reuse import _raw


class SwitchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name) / "out"
        self.calls = []
        self.rates = (.069,)
        self.rejected = ()
        self.blocked = "busy"
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(study, "_context", return_value=_digest("host")))
        stack.enter_context(patch.object(study, "_case", side_effect=self.launch))
        stack.enter_context(patch.object(study._cpu_load, "observe", return_value={"status": "clear"}))
        stack.enter_context(patch.object(study.os, "cpu_count", return_value=10))
        stack.enter_context(patch.object(study.time, "time", return_value=10000.))
        stack.enter_context(redirect_stdout(StringIO()))

    def launch(self, folder, seed, steps, order, pressure, methods, summary, *, on_result):
        self.calls.append((folder.name, seed, steps, order, pressure))
        if seed in study.COLLECT:
            i = study.COLLECT.index(seed)
            case = _archive(summary["accelerator"], self.rejected[i:i + 1])["cases"][0]
            self.assertEqual(order, ("collect",))
            self.assertIn("--check-cpu-load", methods["collect"])
            self.assertIn("--calibrate", methods["collect"])
            decision = case["runs"]["collect"]["device_selection"]
            profiles = _raw(self.rates[i])
            decision.update(_score(AutoDevices(lambda: None, 128, "tiny", repeats=5), profiles))
            self.assertIsNone(summary["cache_sha256"])
            if decision["cache_written"]:
                path = folder / "cache" / "entry.json"
                path.parent.mkdir()
                entry = dict(cpu_load="clear-v1", time=10000., profiles=profiles)
                path.write_text(json.dumps(entry))
                summary["cache_sha256"] = study._file_hash(path)
        else:
            source = _archive(summary["accelerator"], blocked=self.blocked)
            case = source["cases"][{53810: -2, 53811: -3, 53812: -4}[seed]]
            self.assertEqual(pressure, case["pressure"])
            self.assertEqual(list(order), case["order"])
            for arm in ("cache", "checked"):
                flags = methods[arm]
                self.assertEqual(flags[flags.index("--probe-budget-seconds") + 1], 0)
                self.assertEqual("--check-cpu-load" in flags, arm == "checked")
        work = folder / str(seed)
        work.mkdir()
        (work / "input.pt").write_text(str(seed))
        case.update(seed=seed)
        case["fixture"].update(train=_digest(["input", seed]), initial_weights=_digest(["init", seed]))
        summary["cases"].append(case)
        for arm in order:
            on_result(case, arm, case["runs"][arm])

    def measure(self, **kwargs):
        return study.measure(self.folder, "mps", 6, **kwargs)

    def test_cap_with_no_eligible_joint_choice_counts_every_launch(self):
        self.rates = (.074, .074, .074)
        data = self.measure()
        self.assertEqual([c[0] for c in self.calls], ["trial-53801", "trial-53802", "trial-53803"])
        self.assertTrue(all(c[2:] == (128, ("collect",), False) for c in self.calls))
        with patch.object(study._cpu_load, "observe", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(result["status"], "no_switch")
        self.assertTrue(result["complete"])
        self.assertIsNone(result["chosen"])
        self.assertIsNone(result["posthoc_profile_agreement"])
        self.assertEqual(result["training_runs"], 3)
        self.assertEqual(result["calibration_s"], 18.)
        self.assertEqual(result["total_s"], result["collection_s"])
        self.assertEqual(result["total_s"], sum(a["wall_s"] for a in result["attempts"]))
        self.assertEqual([a["loss"] for a in result["attempts"]], [2.5] * 3)
        self.assertIsNone(result["max_validation_difference"])
        self.assertEqual(result["busy_switches"], 0)
        self.assertEqual(result["comparisons"], [])
        with self.assertRaises(ValueError):
            self.measure(resume=True)
        data["cases"].pop()
        del data["collection_digest"]
        data["collection_digest"] = _digest(data)
        with self.assertRaisesRegex(ValueError, "Premature"):
            replay(data)

    def test_first_eligible_attempt_and_earliest_eligible_budget(self):
        self.rejected = (("busy", "clear"), ("clear", "uncertain"))
        self.rates = (.068, .069, .072)
        result = replay(self.measure(collect_only=True))
        self.assertEqual(result["status"], "ready")
        self.assertFalse(result["complete"])
        self.assertEqual(result["chosen"], {"seed": 53803, "steps": 768})
        self.assertEqual([a["clear"] for a in result["attempts"]], [False, False, True])
        self.assertEqual([a["steps"] for a in result["attempts"]], [None, None, 768])
        self.assertEqual(result["busy_switches"], 0)
        self.assertEqual(result["calibration_attempts"], 3)

    def test_all_three_joint_votes_without_light_load_do_not_qualify(self):
        self.rates = (.068, .069, .072)
        self.rejected = (("busy", "clear"), ("clear", "uncertain"), ("clear", "busy"))
        data = self.measure()
        result = replay(data)
        self.assertEqual(result["status"], "no_switch")
        self.assertIsNone(data["cache_sha256"])
        self.assertTrue(all(a["projections"][-1]["selected_ranks"] == [0, 1] for a in result["attempts"]))
        self.assertTrue(all(a["steps"] is None for a in result["attempts"]))
        self.assertEqual(result["training_runs"], 3)
        self.assertFalse(result["clear_joint_reuse"])

    def test_first_budget_wins_and_no_extra_trials(self):
        self.rates = (.068,)
        data = self.measure(collect_only=True)
        self.assertEqual(replay(data)["chosen"], {"seed": 53801, "steps": 320})
        self.assertEqual(replay(data)["posthoc_profile_agreement"]["reason"], "insufficient_profiles")
        self.assertEqual(len(self.calls), 1)
        data["chosen"]["steps"] = data["cases"][0]["candidate"]["steps"] = 512
        del data["collection_digest"]
        data["collection_digest"] = _digest(data)
        with self.assertRaisesRegex(ValueError, "projections"):
            replay(data)

    def test_an_earlier_joint_profile_forbids_later_collection(self):
        self.rates = (.074, .069)
        data = self.measure(collect_only=True)
        self.assertEqual(data["chosen"], {"seed": 53802, "steps": 512})
        first, second = data["cases"]
        first.update(runs=second["runs"], candidate=second["candidate"])
        del data["collection_digest"]
        data["collection_digest"] = _digest(data)
        with self.assertRaisesRegex(ValueError, "stop"):
            replay(data)

    def test_resume_uses_same_receipt_reverse_order_and_independent_verification(self):
        self.rates = (.074, .069)
        data = self.measure(collect_only=True)
        self.assertEqual(data["status"], "ready")
        receipt = (self.folder / "collection.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.measure()
        outcome = self.measure(resume=True)
        self.assertEqual(receipt, (self.folder / "collection.json").read_bytes())
        self.assertEqual(self.calls[2:], [
            ("trial-53802", 53810, 512, ("single", "joint", "cache", "checked"), True),
            ("trial-53802", 53811, 512, ("checked", "cache", "joint", "single"), True),
            ("trial-53802", 53812, 512, ("single", "joint", "cache", "checked"), False)])
        result = replay(outcome)
        self.assertEqual(result["training_runs"], 14)
        self.assertEqual(result["busy_switches"], 2)
        self.assertEqual(result["posthoc_profile_agreement"]["reason"], "profile_disagreement")
        self.assertEqual(result["posthoc_profile_agreement"]["trial_winners"], [[0], [0, 1]])
        self.assertTrue(result["clear_joint_reuse"])
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual(result["by_load"]["busy"], result["summary"]["pressure"])
        self.assertEqual(result["by_load"]["clear"], result["summary"]["quiet"])
        self.assertEqual(result["total_s"], sum(r["wall_s"] for c in outcome["cases"] for r in c["runs"].values()))
        command = [sys.executable, "-B", "-S", str(Path(study.__file__).with_name("check_cpu_switch.py")),
                   "--input", str(self.folder / "summary.json")]
        verified = subprocess.run(command, cwd=self.folder, check=True, text=True, capture_output=True)
        self.assertEqual(json.loads(verified.stdout), result)
        with self.assertRaises(ValueError):
            self.measure(resume=True)

    def test_load_classifier_uses_the_internal_observation(self):
        self.blocked = "uncertain"
        data = self.measure()
        result = replay(data)
        self.assertEqual(result["busy_switches"], 0)
        self.assertIn("uncertain", result["by_load"])
        for c in result["comparisons"][:2]:
            self.assertTrue(c["switched"])
            self.assertEqual(c["runs"]["checked"]["load"]["before"], "busy")
            self.assertEqual(c["observed"], "uncertain")
        # Keep the actual competition snapshots but supply an internally
        # clear reading. The protocol must accept an unchanged decision.
        busy, quiet = data["cases"][1], data["cases"][-1]
        checked = busy["runs"]["checked"]
        for key in ("device_selection", "source", "devices", "microbatches", "cpu_threads_by_rank",
                    "samples_by_worker", "tokens_by_worker"):
            checked[key] = quiet["runs"]["checked"][key]
        comparison = replay(data)["comparisons"][0]
        self.assertEqual(comparison["observed"], "clear")
        self.assertFalse(comparison["switched"])

    def test_changed_or_expired_inputs_are_rejected_before_launch(self):
        self.measure(collect_only=True)
        root = self.folder / "trial-53801"
        for path in (root / "cache/entry.json", root / "53801/input.pt", self.folder / "collection.json"):
            with self.subTest(path=path):
                raw = path.read_bytes()
                path.write_text("{}")
                with self.assertRaises(ValueError):
                    self.measure(resume=True)
                path.write_bytes(raw)
        with patch.object(study.time, "time", return_value=13601.), self.assertRaisesRegex(ValueError, "expired"):
            self.measure(resume=True)
        with patch.object(study, "_context", return_value=_digest("changed")), self.assertRaises(ValueError):
            self.measure(resume=True)
        self.assertEqual(len(self.calls), 1)

    def test_rejects_reprobe_drift_order_and_bad_quality(self):
        data = self.measure()
        for path, value in [
            (("status",), "comparing"),
            (("complete",), False),
            (("collection_digest",), _digest("changed")),
            (("cases", 0, "runs", "collect", "wall_s"), 99.),
            (("cases", 1, "runs", "cache", "device_selection", "plan", "completed_candidates"), 1),
            (("cases", 1, "runs", "cache", "cache_sha256"), _digest("changed")),
            (("cases", 2, "runs", "single", "profile_sha256"), _digest("changed")),
            (("cases", 2, "runs", "checked", "device_selection", "selected_ranks"), [0, 1]),
            (("cases", 2, "runs", "checked", "competition_end", "expired"), True),
            (("cases", 2, "order"), list(study.ARMS)),
            (("cases", 3, "pressure"), True),
            (("cases", 3, "runs", "single", "validation", "loss"), .1),
            (("cases", 3, "runs", "joint", "samples"), 1),
        ]:
            with self.subTest(path=path):
                altered = deepcopy(data)
                target = altered
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(altered)
