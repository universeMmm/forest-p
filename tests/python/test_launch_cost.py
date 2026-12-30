"""Exercise startup accounting, the prepared launcher and the paired reuse protocol."""
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks import run_launch_cost as study
from benchmarks.check_launch_cost import replay
from benchmarks.pack_launch_cost import pack
from forest_p import _selection_history as history

if __package__:
    from .test_probe_budget_study import _StudyClock
else:
    from test_probe_budget_study import _StudyClock


@unittest.skipUnless(find_spec("sqlite3"), "Temporary history requires sqlite3")
class LaunchStudyTests(_StudyClock, unittest.TestCase):
    collector = study

    def launch(self, args, *, env):
        self.assertEqual(env["PYTHONPYCACHEPREFIX"], str(self.folder / "imports-1"))
        if "--make-fixture" in args:
            return
        self.assertIn("--trace-startup", args)
        outer = self.clock
        super().launch(args)
        path = args[args.index("--output") + 1]
        result = json.loads(path.read_bytes())
        clocks = result["phase_clock"]
        clocks["worker_start"] = clocks["training_start"] - .25
        steps = result["steps"]
        result["history"] = [
            dict(step=i + 1, allocations=[w["samples"] // steps for w in result["workers"]],
                 rank0_trainer_step_seconds=.95 * result["training_seconds"] / steps)
            for i in range(steps)
        ]
        path.write_text(json.dumps(result))
        parent = dict(script_start=outer + .1, imports_end=outer + .3, launch_start=outer + .4,
                      launcher_end=clocks["publication_start"] + .1)
        Path(str(path) + ".startup.json").write_text(json.dumps(parent))

    def generate(self):
        self.delays = {seed: (2., 2.5, 2.75) for seed, _, _ in study.CASES}

        def prepare(args, env):
            self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertEqual(args[-2], "--output")
            dest = Path(args[-1])
            dest.mkdir()
            (dest / "item.pyc").write_bytes(b"test")
            self.clock += 4. if "forest_p.prepare_imports" in args else 2.
            return b'{"files":1,"bytes":4,"seconds":1.5}'

        with patch.object(study.subprocess, "check_output", side_effect=prepare) as invoked, \
                patch.object(sys, "pycache_prefix", None), patch.dict(os.environ):
            os.environ.pop("PYTHONPYCACHEPREFIX", None)
            data = study.measure(self.folder, "mps")
        commands = [c.args[0] for c in invoked.call_args_list]
        self.assertEqual(len(commands), 6)
        self.assertEqual(commands[1][1:4], ["-B", "-m", "forest_p_prepare"])
        self.assertIn("forest-p-prepare-imports", commands[2][0])
        self.assertEqual(data, json.loads((self.folder / "summary.json").read_bytes()))
        return data

    def test_independent_launches_replay_from_numeric_phases_only(self):
        data = self.generate()
        before = deepcopy(data)
        with patch.object(history, "_connect", side_effect=AssertionError):
            result = replay(data)
        self.assertEqual(data, before)
        self.assertEqual(result["training_runs"], 28)
        self.assertAlmostEqual(result["preparation_charged_s"], 2.00001)
        for short, long in zip(result["short"], result["long"], strict=True):
            self.assertEqual(short["runs"]["manual"]["source"], "manual")
            self.assertEqual(short["runs"]["zero"]["completed_candidates"], 0)
            self.assertEqual(long["runs"]["fresh"]["completed_candidates"], 3)
            self.assertEqual(long["runs"]["cache"]["source"], "cache")
            self.assertEqual(long["runs"]["cache"]["completed_candidates"], 0)
            for row in [*short["runs"].values(), *long["runs"].values()]:
                self.assertAlmostEqual(row["startup_s"]["initialization"], .25)
                self.assertAlmostEqual(row["startup_s"]["dispatch"], .35, places=3)
                self.assertAlmostEqual(sum(row["startup_s"].values()), row["wall_s"])
            costs = long["payback"]
            self.assertEqual(costs["prior_seed"], short["seed"])
            self.assertAlmostEqual(costs["paired_vs_zero_s"], costs["reuse_vs_zero_s"]
                                   + short["runs"]["zero"]["wall_s"] - short["runs"]["collect"]["wall_s"])
            self.assertAlmostEqual(costs["fresh_vs_zero_after_exclusive_prep_s"],
                                   costs["fresh_vs_zero_s"] - result["preparation_charged_s"])
            for case, methods in ((short, ["collect"]), (long, ["fresh", "cache"])):
                for name in methods:
                    with self.subTest(method=name):
                        split = case["against_zero"][name]
                        net = case["runs"]["zero"]["wall_s"] - case["runs"][name]["wall_s"]
                        self.assertAlmostEqual(split["net_saved_s"], net)
                        self.assertAlmostEqual(net, split["training_saved_s"] + split["other_phases_saved_s"]
                                               - split["extra_selection_s"])
                        self.assertGreaterEqual(split["predicted_before_selection_s"], 0.)

    def test_packed_diagnostics_validate_coverage_and_bound_step_times(self):
        data = self.generate()
        path = self.folder / str(data["cases"][0]["seed"]) / "joint.json"
        original = path.read_bytes()
        for key, value in (("allocations", [64, 0]), ("step", 0)):
            altered = json.loads(original)
            altered["history"][0][key] = value
            path.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                pack(self.folder)
            self.assertFalse((self.folder / "archive.json").exists())
        path.write_bytes(original)
        control = path.with_name("torch.json")
        raw = json.loads(control.read_bytes())
        raw["workers"][0]["microbatch_ranges"][0][0] = [1, 17]
        control.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            pack(self.folder)
        raw["workers"][0]["microbatch_ranges"][0][0] = [0, 16]
        control.write_text(json.dumps(raw))
        timing = path.with_name("torch.json.startup.json")
        original = timing.read_bytes()
        clock = json.loads(original)
        clock["imports_end"] += .01
        timing.write_text(json.dumps(clock))
        with self.assertRaisesRegex(ValueError, "launch timings"):
            pack(self.folder)
        timing.write_bytes(original)
        packed = pack(self.folder)
        self.assertEqual(packed, json.loads((self.folder / "archive.json").read_bytes()))
        result = replay(packed)
        self.assertEqual(len(result["step_diagnostics"]), 4)
        last = result["step_diagnostics"][-1]
        self.assertEqual(set(last["joint"]["forecasts"]), {"fresh", "cache"})
        self.assertAlmostEqual(last["zero"]["later_median_s"], .95 * 9. / 1024)
        sample = packed["trainer_steps"][-1]["joint"]
        for key, wrong in (("seconds", [10.] * 1024), ("seconds", sample["seconds"][:-1]),
                           ("cpu_samples", [0] * 1024), ("cpu_samples", [True] * 1024)):
            with patch.dict(sample, {key: wrong}), self.assertRaises(ValueError):
                replay(packed)

    def test_rejects_mixed_cache_spoofed_phases_or_wrong_training(self):
        data = self.generate()
        short, _, first, second = data["cases"]
        runs = first["runs"]
        for target, key, wrong in (
                (data, "complete", False), (data, "prepared_index", 2),
                (data["preparation"][1], "method", "legacy"),
                (data["preparation"][3]["receipt"], "seconds", 5.),
                (data["preparation"][0]["receipt"], "files", True),
                (data["preparation"][1]["receipt"], "bytes", 1),
                (short["runs"]["manual"]["device_selection"], "selected_ranks", [1]),
                (short["runs"]["manual"], "cache_count", 1),
                (runs["cache"], "snapshot", second["runs"]["cache"]["snapshot"]),
                (runs["cache"]["startup_s"], "selection", 3.),
                (runs["single"]["startup_s"], "dispatch", -.1),
                (runs["cache"]["startup_s"], "exit", 3.),
                (runs["torch"], "forest_p_operators_enabled_in_training", True),
                (runs["fresh"], "history_count", 2), (runs["joint"], "samples", 1),
                (first, "seed", 1), (first, "order", first["order"][::-1])):
            with self.subTest(key=key), patch.dict(target, {key: wrong}), self.assertRaises(ValueError):
                replay(data)

    def test_rejects_timing_that_excludes_selection_or_worker_startup(self):
        worker = dict(worker_start=2., training_start=3., training_end=4., validation_start=5.,
                      validation_end=6., publication_start=7.)
        parent = dict(script_start=.1, imports_end=.2, launch_start=.5, launcher_end=7.1)
        with self.assertRaises(ValueError):
            study._startup(0., 8., parent, worker, 1.6)
        with self.assertRaises(ValueError):
            study._startup(0., 7., parent, worker, 1.5)
        with self.assertRaises(ValueError):
            study._startup(0., 9., dict(parent, imports_end=float("nan")), worker, 1.)
