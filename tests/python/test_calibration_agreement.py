"""Exercise the selection protocol against real temporary history, using synthetic launches."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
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

from benchmarks import run_calibration_agreement as study
from benchmarks.check_calibration_agreement import replay
from benchmarks.check_profile_reuse import CONFIG
from benchmarks.qwen_cluster import _digest
from forest_p import _device_selection as selection, _selection_history as history
if __package__:
    from .test_selection_load import LOCAL, Scope, report
else:
    from test_selection_load import LOCAL, Scope, report


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class AgreementTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory())) / "study"
        self.clock = 0.
        self.rates = {53901: .068, 53902: .069}
        self.probes, self.launches = [], []
        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        stack.enter_context(patch.object(selection, "require_torch", return_value=stub))
        stack.enter_context(patch.object(selection, "detect_environment", return_value={}))
        stack.enter_context(patch.object(selection.time, "perf_counter", self.now))
        stack.enter_context(patch("forest_p._experiment_context.context_key", return_value="synthetic"))
        stack.enter_context(patch.object(study._cpu_load, "observe", return_value=report("busy")))
        stack.enter_context(patch.object(study, "run", side_effect=self.launch))
        stack.enter_context(redirect_stdout(StringIO()))

    def now(self):
        self.clock += .00001
        return self.clock

    def choose(self, args, name, steps, seed):
        directory = args[args.index("--history-dir") + 1]
        cache = args[args.index("--selection-cache") + 1] if "--selection-cache" in args else None
        self.assertNotIn("--check-cpu-load", args)
        self.assertNotIn("--reuse-calibrations", args)
        self.assertEqual("--require-calibration-agreement" in args, name == "strict")
        collect = name == "collect"
        self.assertEqual("--calibrate" in args, collect)
        if collect:
            self.assertFalse(cache.exists())
            self.assertEqual(directory, self.folder / "history")
        else:
            self.assertEqual(args[args.index("--probe-budget-seconds") + 1], 0)
            base = self.folder if seed < 53920 else self.folder.parent / "earlier"
            self.assertEqual(directory, base / str(seed) / name / "history")
            self.assertEqual(cache is None, name == "budget")
            if cache is not None:
                self.assertEqual(cache, directory.parent / "cache")
        policy = selection.AutoDevices(lambda: None, steps, "private-workload", root_node=0, repeats=5,
                                       history_dir=directory, cache_dir=cache, inline_single=True,
                                       probe_budget_seconds=None if collect else 0.,
                                       require_calibration_agreement=name == "strict",
                                       max_probe_fraction=None if collect else .25)
        scope = Scope()

        def probe(candidate, phase):
            self.assertTrue(collect)
            ranks = candidate.selection["selected_ranks"]
            self.probes.append((seed, ranks))
            rate = self.rates[seed] if len(ranks) == 2 else .08 if ranks == [0] else .2
            times = [rate] * 6
            runtime = sum(times) + (2.5 if len(ranks) == 2 else .05)
            for i in range(len(ranks)):
                scope.set(f"{phase}/workers/elapsed/{i}", json.dumps(times))
                scope.set(f"{phase}/workers/runtime/{i}", str(runtime))
            self.clock += runtime

        choice = selection.select(LOCAL, policy, scope, probe, lambda keys: self.assertTrue(scope.check(keys)), ())
        return policy, choice.selection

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
            if name == "single":
                self.assertEqual(args[args.index("--mode") + 1], "native")
                self.assertEqual(args[args.index("--microbatches") + 1], 16)
            ranks = [0] if name == "single" else [0, 1]
        else:
            policy, decision = self.choose(args, name, steps, seed)
            ranks, selection_s = decision["selected_ranks"], decision["calibration_seconds"]
        devices = [LOCAL.ranks[i].device for i in ranks]
        sizes = [64] if len(devices) == 1 else [48, 16]
        elapsed = (.08 if len(devices) == 1 else .069) * steps
        if decision:
            first = dict(allocations=sizes, times_s=[.1] * len(devices))
            selection.record_result(policy, decision, 1., first_batch=first, finished=1. + elapsed + .4)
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
        dest.write_text(json.dumps(result))
        return elapsed + selection_s + 1.

    def test_independent_trials_and_frozen_inputs_replay_offline(self):
        data = study.measure(self.folder, "mps")
        self.assertEqual(self.launches, [(seed, steps, name) for seed, steps, order in study.CASES for name in order])
        self.assertEqual(self.probes, [(seed, list(group)) for seed in (53901, 53902) for group in study.GROUPS])
        self.assertEqual(study._file_hash(self.folder / "history" / history._FILE), data["baseline"]["history_sha256"])
        with self.assertRaises(FileExistsError):
            study.measure(self.folder, "mps")
        path = self.folder / "summary.json"
        for private in ("private-workload", str(self.folder), "timestamp", "sqlite3"):
            self.assertNotIn(private, path.read_text())
        before = deepcopy(data)
        with patch.object(study._cpu_load, "observe", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(data, before)
        self.assertTrue(result["complete"])
        self.assertEqual(result["training_runs"], 12)
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual([r["load"]["before"] for r in result["attempts"]], ["busy", "busy"])
        self.assertAlmostEqual(result["total_s"], sum(r["wall_s"] for c in data["cases"] for r in c["runs"].values()))
        self.assertAlmostEqual(result["calibration_s"], sum(r["selection_s"] for r in result["attempts"]))
        self.assertAlmostEqual(result["collection_s"], sum(r["wall_s"] for r in result["attempts"]))
        split, agreed = result["comparisons"]
        self.assertEqual((split["steps"], split["reason"]), (320, "profile_disagreement"))
        self.assertEqual(split["runs"]["strict"]["source"], "budget")
        self.assertEqual((agreed["steps"], agreed["reason"]), (512, "accepted"))
        self.assertEqual(agreed["runs"]["strict"]["source"], "profiles")
        self.assertEqual(agreed["runs"]["strict"]["devices"], ["mps", "cpu"])
        self.assertEqual(result["by_vote"]["agreement"]["count"], 1)
        self.assertEqual(result["by_vote"]["disagreement"]["count"], 1)
        gaps = [case["runs"]["strict"]["gap_percent"] for case in result["comparisons"]]
        summary = result["summary"]["strict"]
        self.assertAlmostEqual(summary["median_gap_percent"], sum(gaps) / 2)
        self.assertEqual(summary["worst_gap_percent"], max(gaps))
        self.assertEqual(summary["missed_best_fixed"], 1)
        script = Path(study.__file__).with_name("check_calibration_agreement.py")
        verified = subprocess.run([sys.executable, "-B", "-S", script, "--input", path], cwd=self.folder,
                                  text=True, check=True, capture_output=True)
        self.assertEqual(json.loads(verified.stdout), result)

    def test_second_cache_may_vote_joint_while_strict_returns_single(self):
        self.rates = {53901: .075, 53902: .068}
        result = replay(study.measure(self.folder, "mps"))
        self.assertEqual(result["by_vote"]["agreement"], dict(count=0, summary=None))
        for case in result["comparisons"]:
            self.assertEqual(case["reason"], "profile_disagreement")
            self.assertEqual(case["runs"]["cache"]["devices"], ["mps", "cpu"])
            self.assertEqual(case["runs"]["strict"]["devices"], ["mps"])
            self.assertEqual(case["runs"]["budget"]["source"], "budget")

    def test_missing_history_cannot_be_replaced_with_another_calibration(self):
        with patch.object(history, "record", return_value=False), self.assertRaises(OSError):
            study.measure(self.folder, "mps")
        self.assertEqual(self.launches, [(53901, 128, "collect")])
        self.assertFalse(json.loads((self.folder / "summary.json").read_bytes())["complete"])

    def test_earlier_cache_compares_new_inputs_without_changing_or_recounting_calibrations(self):
        self.rates = {53901: .068, 53902: .078}
        first = study.measure(self.folder, "mps")
        target = self.folder.parent / "earlier"
        snapshots = {p: p.read_bytes() for p in self.folder.rglob("*") if p.is_file()}
        data = study.measure(target, "mps", earlier_cache_from=self.folder)
        self.assertTrue(all(p.read_bytes() == contents for p, contents in snapshots.items()))
        self.assertEqual(data["primary_sha256"], _digest(first))
        result = replay(data)
        self.assertEqual(result["training_runs"], 22)
        self.assertEqual(result["collection_s"], replay(first)["collection_s"])
        self.assertEqual(len(self.probes), 6)
        self.assertEqual([c["cache_seed"] for c in result["comparisons"]], [53902, 53902, 53901, 53901])
        self.assertEqual([c["seed"] for c in result["comparisons"]], [53910, 53911, 53920, 53921])
        last = result["comparisons"][-1]
        self.assertEqual(last["runs"]["cache"]["devices"], ["mps", "cpu"])
        self.assertEqual(last["runs"]["strict"]["devices"], ["mps"])
        self.assertEqual(last["trial_winners"], [[0, 1], [0]])
        for relabel in ("primary_sha256", "earlier_baseline"):
            wrong = deepcopy(data)
            wrong[relabel] = data["baseline"]
            with self.assertRaises(ValueError):
                replay(wrong)
        data["cases"][-1]["runs"]["cache"]["baseline"] = data["baseline"]
        with self.assertRaises(ValueError):
            replay(data)

    def test_changed_earlier_cache_prevents_additional_launches(self):
        study.measure(self.folder, "mps")
        path, = (self.folder / "C1").glob("*.json")
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "first calibration snapshot"):
            study.measure(self.folder.parent / "extra", "mps", earlier_cache_from=self.folder)
        self.assertEqual(len(self.launches), 12)

    def test_reject_tampering_incomplete_or_noncomparable_arms(self):
        data = study.measure(self.folder, "mps")
        strict = ("cases", 2, "runs", "strict")
        plan = strict + ("device_selection", "plan")
        for path, value in [
            (("complete",), False), (("cases", 3, "steps"), 320), (("cases", 3, "order"), list(study.ARMS)),
            (("cases", 2, "fixture", "train"), _digest(53901)), (("cases", 2, "optimizer", "steps"), 128),
            (("cases", 0, "runs", "collect", "stored", "predicted_s"), .3),
            (("cases", 1, "runs", "collect", "stored", "calibration_sha256"), _digest("wrong")),
            (("cases", 1, "runs", "collect", "cache", "profiles_sha256"), _digest("wrong")),
            (("cases", 2, "runs", "cache", "baseline", "cache_sha256"), _digest("different")),
            (("cases", 2, "runs", "budget", "baseline", "cache_key"), _digest("different")),
            (("cases", 3, "runs", "strict", "stored", "first_batch"), {"allocations": [64], "times_s": [.1]}),
            (strict + ("baseline", "history_sha256"), _digest("foreign")),
            (strict + ("source",), "cache"), (strict + ("stored", "elapsed_s"), 999.),
            (strict + ("tokens",), 1), (strict + ("validation", "loss"), .2),
            (strict + ("before", "status"), "clear"), (plan + ("completed_candidates",), 1),
            (plan + ("budget_seconds",), None), (plan + ("profile_reuse", "cache_status"), "unverified"),
            (plan + ("profile_reuse", "reason"), "accepted"),
        ]:
            with self.subTest(path=path):
                altered = deepcopy(data)
                cursor = altered
                for key in path[:-1]:
                    cursor = cursor[key]
                cursor[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(altered)
