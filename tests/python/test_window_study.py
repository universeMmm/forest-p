"""Generate a small, deterministic timing study with real policy and SQLite reads."""
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks import run_probe_windows as study
from benchmarks.check_probe_windows import _budget_replay, replay
from forest_p import _selection_history as history
if __package__:
    from .test_probe_budget_study import _StudyClock
else:
    from test_probe_budget_study import _StudyClock


@unittest.skipUnless(find_spec("sqlite3"), "Temporary histories require sqlite3")
class ProbeWindowStudyTests(_StudyClock, unittest.TestCase):
    collector = study

    def launch(self, args, *, env):
        self.assertEqual(env["PYTHONPYCACHEPREFIX"], str(self.folder / "imports"))
        if "--make-fixture" in args:
            return
        start = self.clock
        super().launch(args)
        dest = args[args.index("--output") + 1]
        result = json.loads(dest.read_bytes())
        worker = result["phase_clock"]
        worker["worker_start"] = worker["training_start"] - .25
        n = result["steps"]
        counts = [w["samples"] // n for w in result["workers"]]
        mode = args[args.index("--mode") + 1]
        result["schedule"] = "native" if mode == "native" else "fixed" if "--schedule" in args else "dynamic"
        result["history"] = [dict(step=i + 1, allocations=counts, rank0_trainer_step_seconds=.9 *
                                  result["training_seconds"] / n) for i in range(n)]
        dest.write_text(json.dumps(result))
        parent = dict(script_start=start + .1, imports_end=start + .3, launch_start=start + .4,
                      launcher_end=worker["publication_start"] + .1)
        Path(str(dest) + ".startup.json").write_text(json.dumps(parent))
        if "--trace-probe-steps" not in args:
            return
        trace = args[args.index("--trace-probe-steps") + 1]
        trace.mkdir()
        plan = result["device_selection"]["plan"]
        for trial in plan.get("probe_timing", []):
            ranks = trial["ranks"]
            devices = [["mps", "cpu"][i] for i in ranks]
            events = [dict(index=i, allocations=[48, 16] if len(ranks) == 2 else [64],
                           rank0_trainer_step_seconds=t * .98, route_challengers=len(ranks) > 1 and i == 9)
                      for i, t in enumerate(trial["step_seconds"])]
            if plan.get("probe_window_steps") == 3:
                # A single update may legitimately exceed the mean of the three.
                events[1]["rank0_trainer_step_seconds"] *= 1.25
                events[2]["rank0_trainer_step_seconds"] *= .75
            record = dict(ranks=ranks, devices=devices, repeats=len(events) - 1, steps=events,
                          probe_window_steps=plan.get("probe_window_steps", 1))
            (trace / ("-".join(map(str, ranks)) + ".json")).write_text(json.dumps(record))

    def generate(self):
        self.delays = {seed: (2., 2.5, 2.75) for seed, _, _ in study.CASES}

        def prepare(args):
            self.assertEqual(args[1:4], ["-B", "-m", "forest_p_prepare"])
            dest = Path(args[-1])
            dest.mkdir()
            (dest / "item.pyc").write_bytes(b"test")
            self.clock += 2.
            return b'{"files":1,"bytes":4,"seconds":1.5}'

        with patch.object(study.subprocess, "check_output", side_effect=prepare), \
                patch.object(sys, "pycache_prefix", None), patch.dict(os.environ):
            os.environ.pop("PYTHONPYCACHEPREFIX", None)
            data = study.measure(self.folder, "mps")
        self.assertEqual(data, json.loads((self.folder / "summary.json").read_bytes()))
        return data

    def test_replay_accounts_for_equal_work_grouping_and_one_time_calibration(self):
        data = self.generate()
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(before, data)
        self.assertEqual(result["training_runs"], 46)
        self.assertEqual(result["max_validation_difference"], 0.)
        self.assertEqual(set(result["prior_budget_replay"]), set(study.SETTINGS))
        # The synthetic trainer is over 1.5x the forecast on both short
        # launches. The second miss must invalidate this evidence.
        for decision in result["prior_budget_replay"].values():
            self.assertEqual(decision["eligible_profiles"], 0)
            self.assertIsNone(decision["probe_cost_s"])
        # Exercise only the admission calculation with matching feedback.
        calibrated = deepcopy(data)
        for case in calibrated["cases"][:2]:
            for name in study.SETTINGS:
                record = case["runs"][name]["stored"]
                record["elapsed_s"] = record["predicted_s"]
        for decision in _budget_replay(calibrated).values():
            self.assertEqual(decision["eligible_profiles"], 2)
            self.assertGreater(decision["probe_cost_s"], 0.)
        for short, long in zip(result["short"], result["long"], strict=True):
            self.assertEqual(short["seed"], long["prior_seed"])
            for case in (short, long):
                runs = case["runs"]
                self.assertEqual(runs["baseline"]["completed_candidates"], 3)
                self.assertEqual(runs["primary"]["completed_candidates"], 2)
                self.assertEqual(runs["extended"]["trials"]["joint"]["window_count"], 15)
                self.assertEqual(runs["window"]["trials"]["joint"]["window_count"], 5)
                self.assertEqual(runs["extended"]["smoothed_replay"]["selected_ranks"], [0, 1])
                self.assertAlmostEqual(runs["window"]["trials"]["joint"]["mean_timing_difference_s"], .0006)
                self.assertEqual(runs["static"]["formal"]["cpu_batch_changes"], 0)
                comparison = runs["window"]["against_zero"]
                self.assertAlmostEqual(comparison["projected_after_selection_s"],
                                       comparison["projected_before_selection_s"] - comparison["extra_selection_s"])
                self.assertAlmostEqual(comparison["saved_s"], case["differences"]["zero_to_window"]["saved_s"])
            for name, values in long["payback"].items():
                self.assertEqual(long["runs"][name]["source"], "cache")
                self.assertEqual(long["runs"][name]["trials"], {})
                self.assertAlmostEqual(values["paired_saved_s"], values["after_extra_job_s"] +
                                       short["runs"]["zero"]["wall_s"])

    def test_malformed_trial_overlap_missing_steps_and_mixed_caches(self):
        data = self.generate()
        case = data["cases"][2]
        runs = case["runs"]
        window = runs["window"]
        trace = window["trial_traces"][1]
        for target, key, wrong in (
                (trace, "probe_window_steps", 1), (trace, "ranks", [1]),
                (trace, "steps", trace["steps"][:-1]),
                (trace["steps"][2], "index", True), (trace["steps"][3], "allocations", [32, 36]),
                (trace["steps"][4], "route_challengers", 1),
                (trace["steps"][5], "rank0_trainer_step_seconds", .5),
                (window["device_selection"]["plan"], "candidate_count", 3),
                (runs["joint"]["formal"], "cpu_samples", [0] * 768),
                (runs["static"]["formal"], "cpu_samples", [33, 31] * 384),
                (runs["static"]["formal"], "challenger_steps", [8]),
                (window["trial_traces"][0]["steps"][3], "route_challengers", True),
                (runs["zero"]["formal"], "trainer_seconds", [1.] * 768),
                (runs["zero"]["formal"], "challenger_steps", [2, 1]),
                (runs["cache_window"], "snapshot", runs["cache_primary"]["snapshot"]),
                (data["cases"][0]["runs"]["window"]["baseline"], "history_sha256", "a" * 64),
                (runs["cache_primary"], "trial_traces", [trace]),
                (data, "complete", False), (case, "order", case["order"][::-1])):
            with self.subTest(field=key), patch.dict(target, {key: wrong}), self.assertRaises(ValueError):
                replay(data)
