"""Exercise the collector and offline checker with synthetic clocks and real isolated histories."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_probe_budget as study
from benchmarks.check_probe_budget import replay
from benchmarks import run_probe_history as prior
from benchmarks import run_step_cycle as cycles
from benchmarks import run_probe_boundary as boundary
from benchmarks.check_probe_boundary import replay as replay_boundary
from benchmarks.check_probe_history import replay as replay_prior
from benchmarks.check_profile_reuse import CONFIG
from benchmarks.qwen_cluster import _digest
from forest_p import _device_selection as selection, _selection_history as history
if __package__:
    from .test_selection_load import LOCAL, Scope
else:
    from test_selection_load import LOCAL, Scope


class _StudyClock:
    collector = study

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory())) / "study"
        self.clock = 0.
        self.delays = {54101: (3.2, 3.3, 3.5), 54102: (1., 1.2, 1.4)}
        stub = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        stack.enter_context(patch.object(selection, "require_torch", return_value=stub))
        stack.enter_context(patch.object(selection, "detect_environment", return_value={}))
        stack.enter_context(patch.object(selection.time, "perf_counter", self.now))
        self.context = stack.enter_context(patch("forest_p._experiment_context.context_key", return_value="synthetic"))
        stack.enter_context(patch.object(self.collector, "run", side_effect=self.launch))
        stack.enter_context(redirect_stdout(StringIO()))

    def now(self):
        self.clock += .00001
        return self.clock

    @staticmethod
    def cycle(args):
        if "--length-cycle" in args:
            return tuple(map(int, args[args.index("--length-cycle") + 1].split(",")))
        return ()

    def select(self, args, seed, steps):
        cycle = self.cycle(args)
        policy = selection.AutoDevices(
            lambda: None, steps, f"tiny:{cycle}" if cycle else "tiny", root_node=0, inline_single=True,
            repeats=args[args.index("--probe-repeats") + 1] if "--probe-repeats" in args else 5,
            accelerator_primary="--accelerator-primary" in args,
            probe_window_steps=args[args.index("--probe-window-steps") + 1] if "--probe-window-steps" in args else 1,
            step_cycle=() if "--prefix-probes" in args else cycle,
            history_dir=args[args.index("--history-dir") + 1], cache_dir=args[args.index("--selection-cache") + 1],
            probe_budget_seconds=float(args[args.index("--probe-budget-seconds") + 1]),
            guard_probe_budget="--guard-probe-budget" in args,
            fixed_ranks=(args[args.index("--fixed-ranks") + 1],) if "--fixed-ranks" in args else None,
            probe_forecast_tolerance_seconds=(float(args[args.index("--probe-forecast-tolerance-seconds") + 1])
                                              if "--probe-forecast-tolerance-seconds" in args else 0.),
            max_probe_fraction=None if "--calibrate" in args else .25)
        scope = Scope()
        delays = iter(self.delays[seed])

        def probe(candidate, phase):
            ranks = candidate.selection["selected_ranks"]
            cost = .03 if len(ranks) == 2 else .07 if ranks == [0] else .1
            indices = (0, 1, 2, 7, 8, 9) if policy.step_cycle else range(policy.repeats + 1)
            times = [cost * (cycle[i] / 128 if cycle else 1) for i in indices]
            width = policy.probe_window_steps
            times = [times[0], *(sum(times[i:i + width]) for i in range(1, len(times), width))]
            for rank in range(len(ranks)):
                scope.set(f"{phase}/workers/elapsed/{rank}", json.dumps(times))
                scope.set(f"{phase}/workers/runtime/{rank}", str(sum(times) + .02))
            self.clock += next(delays)

        result = selection.select(LOCAL, policy, scope, probe, lambda keys: self.assertTrue(scope.check(keys)), ())
        return policy, result.selection

    def launch(self, args):
        if "--make-fixture" in args:
            return
        self.assertIn("--trace-phases", args)
        seed, steps, dest = (args[args.index(arg) + 1] for arg in ("--seed", "--steps", "--output"))
        decision = None
        if "--device-policy" in args:
            policy, decision = self.select(args, seed, steps)
            devices = [LOCAL.ranks[i].device for i in decision["selected_ranks"]]
        elif "--devices" in args:
            devices = [args[args.index("--devices") + 1]]
        else:
            devices = ["mps", "cpu"]
        sizes = [48, 16] if len(devices) == 2 else [64]
        if "--schedule" in args and args[args.index("--schedule") + 1] == "fixed":
            sizes = [32, 32]
        cycle = self.cycle(args) or (128,)
        lengths = [cycle[i % len(cycle)] for i in range(steps)]
        microbatches = [16 if d == "mps" else 8 for d in devices]
        workers, cursor = [], 0
        for device, count, cap in zip(devices, sizes, microbatches, strict=True):
            ranges = [[i, min(i + cap, cursor + count)] for i in range(cursor, cursor + count, cap)]
            workers.append(dict(device=device, samples=count * steps, tokens=count * sum(lengths),
                                microbatch_ranges=[ranges] * steps))
            cursor += count
        fixture = dict(train=_digest(seed), initial_weights=_digest([seed]), valid=_digest("validation"),
                       corpus=_digest("corpus"))
        if "--length-cycle" in args:
            fixture["lengths"] = sha256(json.dumps(lengths).encode()).hexdigest()
        duration = 7. if len(devices) == 2 else 11. if devices == ["cpu"] else 9.
        start = self.clock + 1.
        end = start + duration
        result = dict(seed=seed, steps=steps, batch=64, precision="float32", cpu_threads=4, devices=devices,
                      sequence_lengths=lengths, tokens=64 * sum(lengths), samples=64 * steps,
                      workers=workers, training_seconds=duration, tokens_per_second=64 * sum(lengths) / duration,
                      validation=dict(loss=2.5, tokens=2048, cpu_threads=4, device="cpu", operators="native"),
                      optimizer=dict(name="AdamW", lr=.0003, fused=False, foreach=False, steps=steps),
                      workload_config=CONFIG, source_sha256=_digest("source"), fixture_identity=fixture,
                      microbatches=microbatches, cpu_threads_by_rank=[4] * len(devices),
                      final_weights_sha256=_digest(["final", seed]), device_selection=decision,
                      forest_p_operators_enabled_in_training="--native-operators" not in args,
                      phase_clock=dict(training_start=start, training_end=end, validation_start=end + .1,
                                       validation_end=end + .2, publication_start=end + .3))
        if decision:
            batch = dict(allocations=sizes, times_s=[.1] * len(sizes))
            result["history_write"] = selection.record_result(policy, decision, start, first_batch=batch,
                                                               finished=end + .25)
        dest.write_text(json.dumps(result))
        self.clock = end + .6
        return duration + 1.6 + (decision or {}).get("calibration_seconds", 0.)


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class ProbeBudgetStudyTests(_StudyClock, unittest.TestCase):
    def test_early_stop_and_full_comparison_replay_without_storage(self):
        data = study.measure(self.folder, "mps")
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(data, before)
        self.assertEqual(result["training_runs"], 16)
        first, second = result["comparisons"]
        self.assertEqual(first["best_fixed"], "joint")
        self.assertEqual(first["runs"]["legacy"]["completed_candidates"], 2)
        self.assertEqual(first["runs"]["legacy"]["reason"], "seconds_budget_exhausted")
        self.assertEqual(first["runs"]["guard"]["completed_candidates"], 1)
        self.assertEqual(first["runs"]["guard"]["reason"], "estimated_probe_over_budget")
        self.assertGreater(first["guard_saved_s"], 3.)
        self.assertFalse(first["runs"]["guard"]["cache_written"])
        self.assertTrue(second["runs"]["guard"]["cache_written"])
        self.assertEqual(second["runs"]["guard"]["devices"], ["mps", "cpu"])
        self.assertEqual(second["runs"]["zero"]["completed_candidates"], 0)
        self.assertEqual(result["max_validation_difference"], 0.)

    def test_overrun_after_admission_does_not_cancel_current_trial(self):
        self.delays = {54101: (6.5,), 54102: (1., 1., 5.)}
        result = replay(study.measure(self.folder, "mps"))
        first, last = [c["runs"]["guard"] for c in result["comparisons"]]
        self.assertEqual(first["reason"], "seconds_budget_exhausted")
        self.assertGreater(first["overrun_s"], .5)
        self.assertGreater(last["overrun_s"], 1.)
        self.assertTrue(last["cache_written"])

    def test_deadline_before_any_worker_starts(self):
        prepare = selection.require_torch

        def slow_prepare():
            self.clock += 7.
            return prepare()

        self.delays = {54101: (), 54102: ()}
        with patch.object(selection, "require_torch", slow_prepare):
            result = replay(study.measure(self.folder, "mps"))
        for case in result["comparisons"]:
            for name in ("legacy", "guard"):
                row = case["runs"][name]
                self.assertEqual(row["reason"], "seconds_budget_exhausted")
                self.assertEqual(row["completed_candidates"], 0)
                self.assertFalse(row["cache_written"])

    def test_reject_forged_decisions_history_phases_and_controls(self):
        data = study.measure(self.folder, "mps")
        a, b = (case["runs"] for case in data["cases"])
        plan = a["guard"]["device_selection"]["plan"]
        for target, key, value in (
            (data, "complete", False),
            (data["cases"][1], "order", data["cases"][0]["order"]),
            (a["torch-mps"], "forest_p_operators_enabled_in_training", True),
            (a["torch-cpu"], "devices", ["mps"]),
            (a["cpu"], "samples_by_worker", [1]),
            (b["joint"], "loss", 2.7),
            (a["legacy"]["phases_s"], "validation", -1.),
            (a["single"]["phases_s"], "before_publication", 1.),
            (a["zero"], "cache_count", 1),
            (a["guard"]["history_write"], "full_calibration", True),
            (a["guard"], "history_count", 0),
            (a["legacy"]["stored"], "calibration_sha256", _digest("forged")),
            (plan["budget_guard"]["checks"][1], "estimated_seconds", 1.),
            (plan["probe_timing"][0], "wall_seconds", 1.),
            (plan["probe_timing"][0], "modeled_seconds", 4.),
            (a["legacy"]["device_selection"]["plan"], "overrun_seconds", 0.),
            (b["guard"]["cache"], "profiles_sha256", _digest("changed")),
            (b["guard"]["device_selection"], "selected_ranks", [0]),
        ):
            with self.subTest(field=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                replay(data)


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class ProbeHistoryStudyTests(_StudyClock, unittest.TestCase):
    collector = prior

    def setUp(self):
        super().setUp()
        self.delays = {54200: (4., 4., 4.), 54201: (3.,), 54202: (1., 1., 1.)}

    def test_frozen_history_and_independent_cold_cache_and_zero_controls(self):
        data = self.collector.measure(self.folder, "mps")
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay_prior(data)
        self.assertEqual(before, data)
        self.assertEqual(result["training_runs"], 15)
        self.assertEqual(result["acquisition"]["completed_candidates"], 3)
        self.assertEqual(result["comparisons"][0]["runs"]["cold"]["completed_candidates"], 1)
        self.assertEqual(result["comparisons"][1]["runs"]["cold"]["completed_candidates"], 3)
        for case in result["comparisons"]:
            runs = case["runs"]
            self.assertEqual(runs["history"]["reason"], "historical_probe_over_budget")
            self.assertEqual(runs["history"]["completed_candidates"], 0)
            self.assertEqual(runs["history"]["probe_history"]["source_steps"], [64])
            self.assertEqual(runs["cache"]["source"], "cache")
            self.assertEqual(runs["zero"]["reason"], "seconds_budget_exceeded")
            self.assertFalse(runs["history"]["history_write"]["full_calibration"])
        self.assertLess(result["net_saved_after_extra_job_s"], result["net_saved_after_selection_s"])

    def test_prior_can_admit_without_guaranteeing_completion(self):
        self.delays[54200] = (2., 2., 2.)
        result = replay_prior(self.collector.measure(self.folder, "mps"))
        early, full = [c["runs"]["history"] for c in result["comparisons"]]
        self.assertEqual(early["probe_history"]["decision"], "run")
        self.assertEqual(early["reason"], "estimated_probe_over_budget")
        self.assertEqual(full["source"], "measured")
        self.assertTrue(full["history_write"]["full_calibration"])

    def test_budget_evidence_cannot_be_replaced_by_cache_or_fallback_timings(self):
        data = self.collector.measure(self.folder, "mps")
        initial, short, long = (case["runs"] for case in data["cases"])
        plan = short["history"]["device_selection"]["plan"]
        for target, key, value in (
            (data, "collect_budget_seconds", 6.),
            (data["baseline"], "history_sha256", _digest("other")),
            (initial["collect"], "selection_s", 2.),
            (initial["collect"]["stored"], "calibration_sha256", None),
            (short["history"]["snapshot"], "cache_sha256", data["baseline"]["cache_sha256"]),
            (short["history"], "history_count", 1),
            (short["history"], "source", "cache"),
            (short["cold"], "snapshot", short["zero"]["snapshot"]),
            (plan, "completed_candidates", 1),
            (plan["probe_history"], "estimated_seconds", 6.),
            (plan["probe_history"], "source_steps", [128]),
            (plan["probe_history"], "decision", "run"),
            (long["cache"], "cache_count", 0),
            (long["cache"]["cache"], "profiles_sha256", _digest("forged")),
            (long["zero"]["device_selection"], "cache_written", True),
            (long["joint"]["phases_s"], "training", 1.),
        ):
            with self.subTest(field=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                replay_prior(data)

    def test_opposite_order_requires_new_history_and_matching_inputs(self):
        from benchmarks.check_probe_history import PAIR
        first = self.collector.measure(self.folder, "mps")
        self.delays[54200] = (3.1, 4., 4.)
        second = self.collector.measure(self.folder.parent / "reverse", "mps", reverse=True)
        study_pair = dict(protocol=PAIR, rounds=[first, second])
        result = replay_prior(study_pair)
        self.assertEqual(result["training_runs"], 30)
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual(result["net_saved_after_extra_job_s"],
                         sum(r["net_saved_after_extra_job_s"] for r in result["rounds"]))
        for pair in ([first], [first, first], [second, first]):
            with self.assertRaises(ValueError):
                replay_prior(dict(protocol=PAIR, rounds=pair))
        with patch.dict(second["cases"][1]["fixture"], train=_digest("different")), self.assertRaises(ValueError):
            replay_prior(study_pair)
        with patch.dict(second["baseline"], first["baseline"]), self.assertRaises(ValueError):
            replay_prior(study_pair)


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class StepCycleStudyTests(_StudyClock, unittest.TestCase):
    collector = cycles

    def setUp(self):
        super().setUp()
        self.delays = {seed: (3., 4., 5.) for seed in (54300, 54310, 54301, 54302)}

    def test_collector_separates_cycles_and_freezes_each_calibration(self):
        data = self.collector.measure(self.folder, "mps")
        self.assertTrue(data["complete"])
        self.assertEqual(data["protocol"], "tiny-step-cycle-v1")
        first, second, forward, reverse = data["cases"]
        self.assertEqual([(c["seed"], c["steps"]) for c in data["cases"]],
                         [(54300, 28), (54310, 28), (54301, 112), (54302, 112)])
        self.assertEqual(sum(len(c["runs"]) for c in data["cases"]), 18)
        self.assertEqual(forward["cycle"], [16] * 7 + [128] * 7)
        self.assertEqual(reverse["cycle"], forward["cycle"][::-1])
        self.assertEqual(forward["order"], ["single", "cpu", "joint", "prefix", "cycle", "cache", "guard", "zero"])
        self.assertEqual(reverse["order"], forward["order"][::-1])
        self.assertNotEqual(data["baselines"][0]["cache_key"], data["baselines"][1]["cache_key"])
        for case in data["cases"]:
            for row in case["runs"].values():
                sizes = [48, 16] if len(row["devices"]) == 2 else [64]
                self.assertEqual(row["samples_per_step"], [sizes] * case["steps"])
                self.assertEqual(row["tokens_by_worker"], [n * 72 * case["steps"] for n in sizes])
                self.assertEqual(row["tokens"], 64 * 72 * case["steps"])
        for collect, case, base in zip((first, second), (forward, reverse), data["baselines"], strict=True):
            self.assertEqual(collect["cycle"], case["cycle"])
            key = collect["runs"]["collect"]["device_selection"]["history_key"]
            runs = case["runs"]
            self.assertNotEqual(runs["prefix"]["device_selection"]["history_key"], key)
            self.assertEqual(runs["cycle"]["device_selection"]["history_key"], key)
            self.assertEqual(runs["cycle"]["device_selection"]["plan"]["step_cycle"]["indices"], [0, 1, 2, 7, 8, 9])
            for name in ("cache", "guard", "zero"):
                row = runs[name]
                self.assertEqual(row["device_selection"]["history_key"], key)
                self.assertEqual(row["history_count"], 2)
                self.assertEqual(row["snapshot"]["history_sha256"], base["history_sha256"])
                self.assertEqual(row["snapshot"]["cache_sha256"], base["cache_sha256"] if name == "cache" else None)
            self.assertEqual(runs["cache"]["source"], "cache")
            self.assertEqual(runs["guard"]["device_selection"]["reason"], "historical_probe_over_budget")
            self.assertEqual(runs["zero"]["device_selection"]["reason"], "seconds_budget_exceeded")

    def test_worker_tokens_follow_the_observed_partition_at_each_length(self):
        workers = [dict(samples=64, tokens=16 * 16 + 48 * 128, microbatch_ranges=[[[0, 16]], [[0, 48]]]),
                   dict(samples=64, tokens=48 * 16 + 16 * 128, microbatch_ranges=[[[16, 64]], [[48, 64]]])]
        self.assertEqual(cycles._allocations(workers, [16, 128]), [[16, 48], [48, 16]])
        with self.assertRaises(ValueError):
            cycles._allocations(workers, [128, 16])
        with patch.dict(workers[1], microbatch_ranges=[[[15, 64]], [[48, 64]]]), self.assertRaises(ValueError):
            cycles._allocations(workers, [16, 128])

    def test_replay_compares_18_jobs_without_reopening_histories(self):
        from benchmarks.check_step_cycle import replay as replay_cycles
        self.collector.measure(self.folder, "mps")
        data = json.loads((self.folder / "summary.json").read_bytes())
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay_cycles(data)
        self.assertEqual(data, before)
        self.assertTrue(result["complete"])
        self.assertEqual(result["training_runs"], 18)
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual([c["seed"] for c in result["comparisons"]], [54301, 54302])
        for case in result["comparisons"]:
            self.assertEqual(case["steps"], 112)
            self.assertEqual(case["best_fixed"], "joint")
            runs = case["runs"]
            self.assertEqual(runs["guard"]["reason"], "historical_probe_over_budget")
            self.assertLess(runs["cache"]["wall_s"], runs["cycle"]["wall_s"])
            first, last = case["cycle"][0], case["cycle"][-1]
            self.assertEqual(runs["prefix"]["sampled_lengths"], [first] * 6)
            self.assertEqual(runs["cycle"]["sampled_lengths"], [first] * 3 + [last] * 3)
            # The first accelerator has .02 s setup and .07 s per 128 tokens.
            self.assertAlmostEqual(runs["prefix"]["projections_s"][0], .02 + 112 * .07 * first / 128)
            self.assertAlmostEqual(runs["cycle"]["projections_s"][0], .02 + 56 * .07 * (1 + 16 / 128))
            self.assertAlmostEqual(runs["cycle"]["training_error_percent"]["single"],
                                   100 * (56 * .07 * (1 + 16 / 128) / runs["single"]["training_s"] - 1))
        self.assertEqual(result["projection_errors"]["cycle"]["samples"], 6)

    def test_replay_rejects_forged_schedule_tokens_timings_and_provenance(self):
        from benchmarks.check_step_cycle import replay as replay_cycles
        data = self.collector.measure(self.folder, "mps")
        _, _, forward, reverse = data["cases"]
        runs = forward["runs"]
        plan = runs["cycle"]["device_selection"]["plan"]
        timing = plan["probe_timing"][0]
        # Keep both per-step batch sizes and worker sample totals unchanged.
        matrix = deepcopy(runs["joint"]["samples_per_step"])
        matrix[0], matrix[7] = [47, 17], [49, 15]
        for target, key, value in (
            (data, "protocol", "other"),
            (forward, "cycle", reverse["cycle"]),
            (forward["fixture"], "lengths", reverse["fixture"]["lengths"]),
            (runs["joint"], "samples_per_step", matrix),
            (runs["cpu"], "tokens", runs["cpu"]["tokens"] + 1),
            (plan["step_cycle"], "indices", [0, 1, 2, 3, 4, 5]),
            (timing, "step_seconds", timing["step_seconds"][::-1]),
            (timing, "wall_seconds", .1),
            (runs["guard"]["device_selection"]["plan"]["probe_history"], "estimated_seconds", 1.),
            (runs["cache"], "snapshot", reverse["runs"]["cache"]["snapshot"]),
            (runs["cache"], "source", "measured"),
        ):
            with self.subTest(field=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                replay_cycles(data)


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class BoundaryStudyTests(_StudyClock, unittest.TestCase):
    collector = boundary

    def launch(self, args, *, env=None):
        if "--output" in args:
            name = args[args.index("--output") + 1].stem
            self.assertEqual(env is not None, name in boundary.PREPARED)
            if env:
                self.assertEqual(env["PYTHONPYCACHEPREFIX"], str(self.folder / "bytecode"))
        self.context.return_value = "prepared" if env else "baseline"
        return super().launch(args)

    def generate(self):
        self.delays = {54401: (3.7, 2.9, 3.), 54402: (3.7, 3.6, 4.3)}
        with patch("forest_p.prepare_imports.prepare", return_value=dict(files=10, bytes=500, seconds=1.)) as prepare, \
                patch.object(sys, "pycache_prefix", None), patch.dict(os.environ):
            os.environ.pop("PYTHONPYCACHEPREFIX", None)
            data = boundary.measure(self.folder, "mps")
        prepare.assert_called_once_with(self.folder / "bytecode")
        return data

    def test_uncertain_forecast_recovers_one_fit_and_exposes_one_overrun(self):
        data = self.generate()
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay_boundary(data)
        self.assertEqual(data, before)
        self.assertEqual(result["training_runs"], 20)
        first, second = [c["runs"] for c in result["comparisons"]]
        for runs in (first, second):
            self.assertEqual(runs["guard"]["completed_candidates"], 1)
            self.assertFalse(runs["guard"]["cache_written"])
            self.assertEqual(runs["tolerant"]["completed_candidates"], 3)
            self.assertTrue(runs["tolerant"]["cache_written"])
            self.assertEqual(runs["prepared_zero"]["completed_candidates"], 0)
            self.assertTrue(runs["full"]["replay"]["tolerant"]["all_admitted"])
        self.assertTrue(first["full"]["replay"]["guard"]["premature_stop"])
        self.assertFalse(second["full"]["replay"]["guard"]["premature_stop"])
        self.assertIsNone(second["full"]["replay"]["guard"]["overrun_s"])
        self.assertGreater(second["full"]["replay"]["tolerant"]["overrun_s"], 1.)
        self.assertEqual(first["tolerant"]["overrun_s"], 0.)
        for cost in result["savings"].values():
            self.assertAlmostEqual(cost["net_both_s"], sum(cost["wall_saved_s"]) - 1.)
            self.assertAlmostEqual(cost["net_first_s"], cost["wall_saved_s"][0] - 1.)

    def test_replay_only_changes_diagnostics(self):
        data = self.generate()
        result = replay_boundary(data, budget=5., tolerance=0.)
        for case in result["comparisons"]:
            self.assertEqual(case["runs"]["tolerant"]["completed_candidates"], 3)
            trace = case["runs"]["full"]["replay"]
            self.assertEqual(trace["guard"], trace["tolerant"])
            self.assertFalse(trace["guard"]["all_admitted"])
        for options in (dict(budget=0.), dict(tolerance=-1.), dict(tolerance=11.), dict(budget=True)):
            with self.assertRaises(ValueError):
                replay_boundary(data, **options)

    def test_boundary_evidence_rejects_tampering(self):
        data = self.generate()
        runs = data["cases"][0]["runs"]
        decision = runs["tolerant"]["device_selection"]
        for target, key, value in (
                (data, "complete", False), (data, "budget_seconds", 12.),
                (data["preparation"], "files", True), (data["preparation"], "seconds", -1.),
                (decision["plan"], "probe_forecast_tolerance_seconds", 0.),
                (decision["plan"]["budget_guard"]["checks"][1], "decision", "estimated_over_budget"),
                (runs["guard"], "cache_count", 1), (runs["guard"], "source", "measured"),
                (runs, "prepared", runs["full"]), (runs, "prepared_zero", runs["zero"]),
                (runs["tolerant"], "loss", 10.)):
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                replay_boundary(data)

    def test_matching_prepared_controls_and_repeated_zero(self):
        from benchmarks import run_prepared_controls as controls

        data = self.generate()
        prefix = self.folder / "bytecode"
        prefix.mkdir(mode=0o700)
        for i in range(10):
            (prefix / f"test{i}.pyc").write_bytes(bytes(50))

        def launch(args, *, env):
            self.assertEqual(env["PYTHONPYCACHEPREFIX"], str(prefix))
            self.context.return_value = "prepared"
            return _StudyClock.launch(self, args)

        with patch.object(controls, "run", side_effect=launch):
            combined = controls.measure(self.folder)
        self.assertEqual(data["cases"], combined["cases"])
        report = replay_boundary(combined)
        self.assertEqual(report["training_runs"], 28)
        self.assertEqual(set(report["prepared_summary"]),
                         {"single", "cpu", "joint", "prepared", "prepared_guard", "prepared_zero", "repeated_zero"})
        for group in report["prepared_controls"]:
            self.assertEqual(group["runs"][group["best_fixed"]]["gap_percent"], 0.)
        from benchmarks import time_import_preparation as timing

        def prepare_command(args):
            directory = Path(args[-1])
            directory.mkdir()
            (directory / "fixture.pyc").write_bytes(b"demo")
            self.clock += 3. if "-m" in args else 2.
            return json.dumps(dict(files=1, bytes=4, seconds=1.))

        with patch.object(timing.subprocess, "check_output", side_effect=prepare_command), \
                patch.object(sys, "pycache_prefix", None), patch.dict(os.environ):
            os.environ.pop("PYTHONPYCACHEPREFIX", None)
            archive = timing.measure(self.folder / "combined.json", self.folder / "timing")
        costs = replay_boundary(archive)["command_costs"]
        self.assertAlmostEqual(costs["module"]["median_s"], 3.00001)
        self.assertAlmostEqual(costs["script"]["median_s"], 2.00001)
        self.assertAlmostEqual(costs["script"]["savings"]["full"]["net_both_s"],
                               sum(report["savings"]["full"]["wall_saved_s"]) - 2.00001)
        with patch.dict(archive["commands"][0], {"wall_s": .5}), self.assertRaises(ValueError):
            replay_boundary(archive)
        with patch.dict(archive["commands"][1], {"method": "module"}), self.assertRaises(ValueError):
            replay_boundary(archive)
        first = combined["controls"]["cases"][0]
        with patch.dict(first, {"fixture": combined["cases"][1]["fixture"]}), self.assertRaises(ValueError):
            replay_boundary(combined)
        with patch.dict(first["runs"], {"prepared_zero": data["cases"][0]["runs"]["zero"]}), self.assertRaises(ValueError):
            replay_boundary(combined)
        (prefix / "test0.pyc").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "bytecode"):
            controls.measure(self.folder)
