"""Verify original pressure, per-task quality, costs, dispatch and control isolation."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_scheduling import _choice, _reference_estimates, replay
from benchmarks import run_qwen_scheduling as study


class SchedulingReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[2] / "benchmarks"
        cls.data, cls.limit = [json.loads((folder / name).read_bytes()) for name in
                               ("qwen-scheduling-m5.json", "qwen-scheduling-limit-m5.json")]

    def test_offline_reconstructs_both_studies_without_training_or_sqlite(self):
        class NoExtras:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("sqlite3", "torch", "psutil", "transformers", "peft"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoExtras(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError):
            for name in list(sys.modules):
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            first, second = replay(self.data), replay(self.limit)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual((first["training_runs"], first["comparisons"], first["scheduled_jobs"]), (43, 48, 19))
        self.assertEqual((second["training_runs"], second["comparisons"], second["scheduled_jobs"]), (14, 12, 8))
        self.assertLessEqual(max(s["max_difference"] for s in (first, second)), .0002)

    def test_eligible_comparators_and_collection_costs(self):
        for raw in (self.data, self.limit):
            out = replay(raw)
            summary = out["overall"]
            self.assertEqual(summary["requests"], summary["manual"] + summary["planned"])
            self.assertEqual(summary["planned"], sum(summary["automatic_choices"].values()))
            self.assertAlmostEqual(out["collection_seconds"], sum(r["wall_s"] for r in raw["records"]
                                                                  if r["kind"].startswith("collect_")))
            for arm, value in summary["seconds"].items():
                self.assertAlmostEqual(value, sum(r["wall_s"] for r in raw["records"] if r["kind"] == arm))
            for group in out["groups"]:
                runs = group["runs"]
                if group["limit"]:
                    self.assertNotEqual(runs["auto"]["placement"], "parallel")
                best = min(v["seconds"] for k, v in runs.items()
                           if k != "auto" and (k != "parallel" or not group["limit"]))
                self.assertAlmostEqual(group["gap_percent"], 100*(runs["auto"]["seconds"]/best - 1))

    def test_matched_protocol_requires_six_workers_and_excludes_the_limit_study(self):
        argv = ["--model-dir", "unused", "--output", "unused"]
        with patch.object(study, "measure") as measure:
            for flags, name in (([], "v1"), (["--limit-study"], "limit-v1"), (["--matched-study"], "matched-v1")):
                study.main(argv + flags)
                self.assertEqual(study._protocol(measure.call_args.args[0]), "qwen-scheduling-" + name)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                study.main(argv + ["--limit-study", "--matched-study"])
            self.assertEqual(measure.call_count, 3)
        with patch.object(study, "prepare", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "six"):
            study.main(argv + ["--matched-study", "--workers", "5"])

    def test_matched_order_and_legacy_relabeling(self):
        protocol = "qwen-scheduling-matched-v1"
        groups = study.PROTOCOLS[protocol]
        self.assertEqual([seed for seeds, *_ in groups for seed in seeds], list(range(53301, 53316)))
        self.assertTrue(all(pressure and limit is None for _, pressure, limit, _ in groups))
        self.assertEqual([g[3] for g in groups], [
            ("collect_series",), ("collect_fresh",), ("collect_series",), ("collect_cpu",),
            ("collect_parallel",), ("collect_parallel",),
            ("auto", "fresh", "parallel", "series"), ("series", "parallel", "fresh", "auto")])
        for workers, reason in ((5, "background load"), (6, "Incomplete submissions")):
            with self.assertRaisesRegex(ValueError, reason):
                replay(dict(self.data, protocol=protocol, workers=workers))

    def test_estimates_require_available_history_and_reject_control_leakage(self):
        from forest_p._experiment_history import _member
        from forest_p.experiments import ExperimentHistory
        from benchmarks.run_qwen_history import options

        settings = self.data["settings"]
        key, accel = self.data["context"], settings["accelerator"]
        fixed, spec = study.groups(accel), study.specification(settings)
        rows = []

        def add(signature, seconds):
            rows.insert(0, dict(signature=signature, seconds=seconds, quality_ok=True, retries=0))

        def plan():
            engine = ExperimentHistory(".", "offline", "offline", cpu_resources=("cpu",), separate_cpu_load=True)
            load = dict(status="busy", logical_cpus=10, busy_fractions=[.7]*3, seconds=.12)

            def read(key, load, *, capture):
                capture.update(now=100., latest=99., identities=[(i, 99.) for i in range(len(rows))])
                return "hit", rows

            with patch.object(ExperimentHistory, "_key", return_value=key), \
                    patch.object(ExperimentHistory, "_load", return_value=load), \
                    patch.object(ExperimentHistory, "_recent", side_effect=read):
                return engine.plan(options(accel), series=spec, inspect_batches=[fixed["parallel"]])

        for task, group in [*fixed["fresh"].items(), *fixed["cpu"].items()]:
            add([_member(key, task, group)], 7.)
        pair = sorted(_member(key, task, group) for task, group in fixed["parallel"].items())
        add(pair, 18.)
        add(spec._signature(key), 17.)
        self.assertEqual(_reference_estimates(plan()), {"fresh": 14.})
        add(pair, 18.)
        add(spec._signature(key), 17.)
        proposed = plan()
        self.assertEqual(proposed["selected"], "single")
        self.assertEqual(_reference_estimates(proposed), {"fresh": 14., "series": 17., "parallel": 18.})
        row = dict(kind="auto", limit=None, plan=proposed, plan_s=.13, fallback=None, rejected_s=0.)
        self.assertEqual(_choice(row, key, settings, {"busy": rows}, set())[0], "single")
        # A valid plan that borrowed one control observation fails the replay.
        with self.assertRaisesRegex(ValueError, "plan"):
            _choice(row, key, settings, {"busy": rows[1:]}, set())

    def test_reject_altered_decisions_timings_and_worker_reports(self):
        task = ("execution", "tasks", 0, "attempts", 0)
        for path, value in (
            ((0, "execution", "series", "startup_seconds"), 0.),
            ((1, "execution", "series", "cleanup_seconds"), -1.),
            ((0, "execution", "history", "status"), "invalid"),
            ((0, *task, "result", "peak_rss_bytes"), 0),
            ((0, *task, "result", "run", "report", "validation_loss"), 9.),
            ((0, *task, "result", "run", "end_s"), 0.),
            ((0, *task, "result", "run", "file"), "other.json"),
            ((2, "plan", "history", "series", "samples"), 99),
            ((2, "plan", "history", "snapshot"), "0"*64),
            ((2, "plan", "history", "cpu_load", "busy_fractions"), []),
            ((2, "plan_s"), 0.), ((2, "rejected_s"), 90.), ((2, "fallback"), "other"),
            ((3, "wall_s"), .001), ((3, "kind"), "collect_fresh"), ((4, "launched"), False),
            ((4, "execution", "tasks", 0, "resources"), ["mps"]),
            ((14, "pressure", "end", "expired"), True), ((21, "limit"), None),
        ):
            data = deepcopy(self.data)
            row = data["records"]
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(data)
