"""Guarded calibration study with simulated launches, scripted load and temporary real SQLite."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_load_agreement as study
from benchmarks.check_load_agreement import replay
from benchmarks.check_profile_reuse import CONFIG
from benchmarks.qwen_cluster import _digest
from forest_p import _cpu_load, _device_selection as selection, _selection_history as history
if __package__:
    from .test_selection_load import LOCAL, Scope, report
else:
    from test_selection_load import LOCAL, Scope, report


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class LoadAgreementTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory())) / "private"
        self.clock = 0.
        self.rates = [.068, .069, .068, .069]
        self.states, self.launches, self.probes = {}, [], []
        self.failed = set()
        self.drift = False
        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        stack.enter_context(patch.object(selection, "require_torch", return_value=stub))
        stack.enter_context(patch.object(selection, "detect_environment", return_value={}))
        stack.enter_context(patch.object(selection.time, "perf_counter", self.now))
        stack.enter_context(patch("forest_p._experiment_context.context_key", return_value="synthetic"))
        stack.enter_context(patch.object(_cpu_load, "observe", side_effect=self.observe))
        stack.enter_context(patch.object(study, "run", side_effect=self.launch))
        stack.enter_context(redirect_stdout(StringIO()))

    def now(self):
        self.clock += .00001
        return self.clock

    def observe(self):
        self.clock += .12
        return report(self.samples.pop(0))

    def choose(self, args, name, steps, seed):
        directory = args[args.index("--history-dir") + 1]
        cache = args[args.index("--selection-cache") + 1]
        self.assertIn("--check-cpu-load", args)
        self.assertEqual("--require-calibration-agreement" in args, name == "strict")
        self.assertEqual("--calibrate" in args, name == "collect")
        if name == "collect":
            self.assertEqual(directory, self.folder / "history")
            self.assertEqual(cache, self.folder / str(seed) / "cache")
            self.assertFalse(list(cache.iterdir()))
        else:
            self.assertEqual(args[args.index("--probe-budget-seconds") + 1], 0)
            self.assertEqual(directory, self.folder / str(seed) / name / "history")
            self.assertEqual(cache, directory.parent / "cache")
        self.samples = list(self.states.get((seed, name), ("clear", "clear", "clear")))
        policy = replace(study._policy(name, steps), cache_dir=cache, history_dir=directory)
        scope = Scope()

        def probe(candidate, phase):
            self.assertEqual(name, "collect")
            ranks = candidate.selection["selected_ranks"]
            self.probes.append((seed, ranks))
            rate = self.rates[study.COLLECT.index(seed)] if len(ranks) == 2 else .08 if ranks == [0] else .2
            times = [rate] * 6
            runtime = sum(times) + (2.5 if len(ranks) == 2 else .05)
            for i in range(len(ranks)):
                scope.set(f"{phase}/workers/elapsed/{i}", json.dumps(times))
                scope.set(f"{phase}/workers/runtime/{i}", str(runtime))
            self.clock += runtime

        chosen = selection.select(LOCAL, policy, scope, probe, lambda keys: self.assertTrue(scope.check(keys)), ())
        return policy, chosen.selection

    def finish(self, policy, decision, seed, sizes, duration):
        load = decision["cpu_load"]
        if "history_key" in decision:
            host = self.observe()
            load["after_training"] = dict(status=host["status"], hosts=[host])
        if "history_key" not in decision or load["after_training"]["status"] != "clear":
            return selection.skipped_history(decision)
        batch = dict(allocations=sizes, times_s=[.1] * len(sizes))
        with ExitStack() as stack:
            if seed in self.failed:
                stack.enter_context(patch.object(history, "record", return_value=False))
            return selection.record_result(policy, decision, 1., first_batch=batch, finished=1. + duration)

    def launch(self, args):
        seed, steps = (args[args.index(key) + 1] for key in ("--seed", "--steps"))
        if "--make-fixture" in args:
            return
        dest = args[args.index("--output") + 1]
        name = dest.stem
        self.launches.append((seed, steps, name))
        decision, selection_s = None, 0.
        if name in ("single", "joint"):
            self.assertNotIn("--device-policy", args)
            ranks = [0] if name == "single" else [0, 1]
        else:
            policy, decision = self.choose(args, name, steps, seed)
            ranks, selection_s = decision["selected_ranks"], decision["calibration_seconds"]
        devices = [LOCAL.ranks[i].device for i in ranks]
        sizes = [64] if len(devices) == 1 else [48, 16]
        elapsed = (.08 if len(devices) == 1 else .069) * steps
        duration = elapsed * (2. if self.drift else 1.) + .4
        fixture = dict(train=_digest(seed), initial_weights=_digest([seed]), valid=_digest("validation"),
                       corpus=_digest("corpus"))
        workers = [dict(device=d, samples=n * steps, tokens=n * steps * 128)
                   for n, d in zip(sizes, devices, strict=True)]
        result = dict(seed=seed, steps=steps, batch=64, precision="float32", cpu_threads=4, devices=devices,
                      sequence_lengths=[128] * steps, tokens=64 * 128 * steps, samples=64 * steps,
                      workers=workers, training_seconds=elapsed, tokens_per_second=64 * 128 * steps / elapsed,
                      validation=dict(loss=2.5, tokens=2048, cpu_threads=4, device="cpu", operators="native"),
                      optimizer=dict(name="AdamW", lr=.0003, fused=False, foreach=False, steps=steps),
                      workload_config=CONFIG, source_sha256=_digest("source"), fixture_identity=fixture,
                      microbatches=[16, 8][:len(devices)], cpu_threads_by_rank=[4] * len(devices),
                      final_weights_sha256=_digest(["final", seed]), device_selection=decision)
        if decision:
            result["history_write"] = self.finish(policy, decision, seed, sizes, duration)
        dest.write_text(json.dumps(result))
        return duration + selection_s + 1.

    def measure(self):
        return study.measure(self.folder, "mps")

    def test_joint_and_earliest_budget_replay_offline(self):
        data = self.measure()
        before = deepcopy(data)
        with patch.object(_cpu_load, "observe", side_effect=AssertionError), \
                patch.object(history, "_connect", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(data, before)
        self.assertTrue(result["complete"])
        self.assertEqual(result["training_runs"], 10)
        self.assertEqual(result["choice"]["steps"], 512)
        self.assertEqual(result["strict_joint_runs"], 2)
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual(result["eligible_calibrations"], 2)
        self.assertEqual(result["retained_seeds"], [54001, 54002])
        self.assertEqual(self.probes, [(s, list(g)) for s in study.COLLECT[:2] for g in study.GROUPS])
        self.assertEqual(self.launches[2:], [(s, 512, m) for s, order in study.CASES for m in order])
        self.assertEqual(result["total_s"], sum(r["wall_s"] for case in data["cases"] for r in case["runs"].values()))
        self.assertEqual(result["collection_s"], sum(r["wall_s"] for r in result["attempts"]))
        self.assertEqual(result["calibration_s"], sum(r["selection_s"] for r in result["attempts"]))
        self.assertEqual(result["summary"]["strict"]["missed_best_fixed"], 0)
        path = self.folder / "summary.json"
        self.assertNotIn(str(self.folder), path.read_text())
        script = Path(study.__file__).with_name("check_load_agreement.py")
        process = subprocess.run([sys.executable, "-B", "-S", script, "--input", path], cwd=self.folder,
                                 text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(process.stdout), result)
        with self.assertRaises(FileExistsError):
            self.measure()

    def test_surviving_measurements_only_and_real_load_fallback(self):
        self.states = {(54001, "collect"): ("busy",), (54003, "collect"): ("clear", "uncertain"),
                       (54010, "strict"): ("busy",), (54011, "cache"): ("unavailable",)}
        self.rates = [.068, .072, .068, .072]
        result = replay(self.measure())
        self.assertEqual(result["retained_seeds"], [54002, 54004])
        self.assertEqual(result["training_runs"], 12)
        self.assertEqual(result["choice"]["steps"], 768)
        self.assertEqual(result["attempts"][0]["history_write"]["reason"], "cpu_start_busy")
        self.assertEqual(result["attempts"][2]["history_write"]["reason"], "cpu_after_probe_uncertain")
        self.assertEqual(result["strict_joint_runs"], 1)
        self.assertEqual(result["comparisons"][0]["runs"]["strict"]["source"], "load")
        self.assertEqual(result["comparisons"][1]["runs"]["cache"]["source"], "load")

    def test_agreement_on_a_single_device_is_distinct_from_a_budget_fallback(self):
        self.states = {(54001, "collect"): ("uncertain",), (54002, "collect"): ("busy",)}
        self.rates = [.068, .069, .075, .074]
        result = replay(self.measure())
        self.assertEqual(result["retained_seeds"], [54003, 54004])
        self.assertEqual(result["choice"]["steps"], 320)
        self.assertFalse(result["choice"]["joint_accepted"])
        self.assertEqual(result["strict_joint_runs"], 0)
        for case in result["comparisons"]:
            row = case["runs"]["strict"]
            self.assertEqual(row["devices"], ["mps"])
            self.assertEqual((row["source"], row["reason"]), ("profiles", "accepted"))

    def test_post_training_rejection_cannot_replace_an_earlier_committed_cache(self):
        self.states = {(s, "collect"): ("clear", "clear", "busy") for s in study.COLLECT[1:]}
        data = self.measure()
        result = replay(data)
        self.assertEqual(result["training_runs"], 12)
        self.assertEqual(result["retained_seeds"], [54001])
        self.assertEqual(result["eligible_calibrations"], 0)
        self.assertEqual(result["choice"]["steps"], 320)
        self.assertTrue(all(r["cache_written"] for r in result["attempts"]))
        self.assertEqual(data["baseline"]["cache"], data["cases"][0]["runs"]["collect"]["cache"])
        for c in result["comparisons"]:
            self.assertEqual(c["runs"]["cache"]["source"], "cache")
            self.assertEqual(c["runs"]["strict"]["source"], "budget")
            self.assertEqual(c["runs"]["strict"]["reason"], "insufficient_profiles")

    def test_empty_evidence_runs_all_controls_with_no_unplanned_probes(self):
        self.states = {(s, "collect"): ("uncertain",) for s in study.COLLECT[1:]}
        self.failed = {54001}
        data = self.measure()
        result = replay(data)
        self.assertEqual(result["recorded_calibrations"], 0)
        self.assertEqual(result["strict_joint_runs"], 0)
        self.assertEqual(len(self.probes), 12)
        self.assertIsNone(data["baseline"]["cache"])
        self.assertIsNone(data["baseline"]["history_sha256"])
        self.assertEqual(result["attempts"][0]["history_write"]["status"], "failed")
        for c in result["comparisons"]:
            for name in ("cache", "strict"):
                self.assertEqual(c["runs"][name]["source"], "budget")

    def test_two_committed_but_stale_predictions_cannot_choose_a_joint_budget(self):
        self.drift = True
        data = self.measure()
        result = replay(data)
        self.assertEqual(result["training_runs"], 10)
        self.assertEqual(result["recorded_calibrations"], 2)
        self.assertEqual(result["eligible_calibrations"], 0)
        self.assertEqual(result["choice"]["steps"], 320)
        self.assertFalse(result["choice"]["joint_accepted"])
        for case in data["cases"][2:]:
            for method in ("cache", "strict"):
                actual = case["runs"][method]["device_selection"]
                self.assertEqual(actual["source"], "budget")
                self.assertEqual(actual["history"]["reason"], "prediction_drift")
                self.assertTrue(actual["history"]["discard_cache"])
        data["cases"][2]["runs"]["cache"]["device_selection"]["history"].pop("discard_cache")
        with self.assertRaisesRegex(ValueError, "Unexpected cache decision"):
            replay(data)

    def test_reject_changed_quality_order_history_and_cache(self):
        data = self.measure()
        collect = ("cases", 0, "runs", "collect")
        strict = ("cases", 2, "runs", "strict")
        for path, value in [
            (("complete",), False), (("choice", "steps"), 768), (("baseline", "seeds"), [54001]),
            (("cases", 3, "order"), list(study.ARMS)), (("cases", 3, "fixture", "train"), _digest(54001)),
            (collect + ("history_count",), 2), (collect + ("history_write", "full_calibration"), False),
            (collect + ("history_write", "reason"), "cpu_after_training_busy"),
            (collect + ("stored", "calibration_sha256"), _digest("other")),
            (collect + ("cache", "profiles_sha256"), _digest("other")),
            (collect + ("device_selection", "cpu_load", "after_training", "status"), "uncertain"),
            (collect + ("device_selection", "cpu_load", "after_probe", "hosts"), []),
            (strict + ("source",), "cache"), (strict + ("tokens",), 1), (strict + ("validation", "loss"), .2),
            (strict + ("baseline", "history_sha256"), _digest("different")),
            (strict + ("device_selection", "plan", "completed_candidates"), 1),
            (strict + ("device_selection", "plan", "profile_reuse", "cache_status"), "unverified"),
        ]:
            with self.subTest(path=path):
                altered = deepcopy(data)
                cursor = altered
                for key in path[:-1]:
                    cursor = cursor[key]
                cursor[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(altered)
