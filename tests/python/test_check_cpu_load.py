"""Synthetic CPU competition receipts. No sampling, hashing workload or training."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.check_cpu_load import _progress, main, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.run_cpu_load import CASES, COLLECT
if __package__:
    from .test_check_profile_reuse import _study
else:
    from test_check_profile_reuse import _study


def _sample(state):
    if state == "unavailable":
        return dict(status=state, logical_cpus=0, busy_fractions=[], seconds=.0)
    fraction = {"clear": .2, "busy": .7, "uncertain": .45}[state]
    return dict(status=state, logical_cpus=10, busy_fractions=[fraction] * 3, seconds=.12)


def _load(state):
    return dict(status=state, hosts=[_sample(state)])


def _case(template, seed, pressure, order):
    case = deepcopy(template)
    case.update(seed=seed, pressure=pressure, order=list(order), runs={})
    case["fixture"].update(initial_weights=_digest(["init", seed]), train=_digest(["input", seed]))
    return case


def _archive(accelerator="mps", rejected=(), blocked="busy"):
    source = _study(accelerator)
    data = dict(source, cases=[], workers=6, cache_sha256=_digest("cache"))
    for i, (state, after) in enumerate((*rejected, ("clear", "clear"))):
        template = source["cases"][1]
        case = _case(template, COLLECT[i], False, ("collect",))
        row = case["runs"]["collect"] = deepcopy(template["runs"]["collect"])
        row.update(before=_sample(state), after=_sample(after), competition_start=None, competition_end=None)
        decision = row["device_selection"]
        del decision["history"], decision["history_key"]
        decision.update(cpu_load=_load(state), cache_written=state == after == "clear")
        if state == "clear":
            decision["cpu_load"]["after_probe"] = _load(after)
        data["cases"].append(case)

    template = source["cases"][2]
    for seed, pressure, order in CASES:
        case = _case(template, seed, pressure, order)
        for name in order:
            direct = name == "checked" and pressure
            path = ("single" if direct else "cache") if name == "checked" else name
            row = case["runs"][name] = deepcopy(template["runs"][path])
            state = "busy" if pressure else "clear"
            row.update(before=_sample(state), after=_sample(state), competition_start=None, competition_end=None)
            if name in ("cache", "checked"):
                decision = row["device_selection"] = deepcopy(template["runs"]["cache"]["device_selection"])
                decision["plan"].update(budget_seconds=0., skip_reason="seconds_budget_exceeded")
                if name == "checked":
                    decision.update(cpu_load=_load(blocked if pressure else "clear"), calibration_seconds=.2)
                    row["selection_s"] = .2
                    row["wall_s"] += .2
                if direct:
                    for field in ("projected_saving_seconds", "min_gain"):
                        del decision[field]
                    decision.update(source="load", action="direct", selected_ranks=[0], candidates=[],
                                    baseline_rank=None, reason="cpu_" + blocked)
                    row["source"] = "load"
            if pressure:
                if name in ("joint", "cache"):
                    row["wall_s"] += 10. + seed % 2
                elapsed = row["wall_s"] + .001
                row["competition_start"] = dict(workers=6, elapsed_s=.2, cpu_s=.75,
                                                completed=[10] * 6, expired=False)
                row["competition_end"] = dict(workers=6, elapsed_s=.2 + elapsed, cpu_s=.75 + 5 * elapsed,
                                              completed=[100] * 6, expired=False)
        data["cases"].append(case)
    return data


class CheckCpuLoadTests(unittest.TestCase):
    def test_packaged_tiny_decoder_study_replays_without_sampling(self):
        source = Path(__file__).resolve().parents[2] / "benchmarks" / "cpu-load-m5.json"
        data = json.loads(source.read_bytes())
        with patch("forest_p._cpu_load.observe", side_effect=AssertionError):
            result = replay(data)
        groups = result["cases"][result["calibration_attempts"]:]
        self.assertEqual([c["seed"] for c in groups], [case[0] for case in CASES])
        self.assertLessEqual(result["max_validation_difference"], data["tolerance"])
        for case in groups:
            runs = case["runs"]
            best = min(runs[k]["wall_s"] for k in ("single", "joint"))
            self.assertAlmostEqual(runs["checked"]["gap_percent"], 100 * (runs["checked"]["wall_s"] / best - 1))
            self.assertEqual(runs["cache"]["source"], "cache")
            self.assertEqual(runs["checked"]["source"], "cache" if runs["checked"]["load"]["checked"] == "clear"
                             else "load")
        data["cases"][-1]["runs"]["cache"]["device_selection"]["candidates"][0]["step_seconds"][0] += .01
        with self.assertRaises(ValueError):
            replay(data)

    def test_progress_allows_sampling_inside_the_measurement(self):
        start = dict(workers=1, elapsed_s=.001, cpu_s=0., completed=[1], expired=False)
        end = dict(workers=1, elapsed_s=1.001, cpu_s=.8, completed=[20], expired=False)
        progress = _progress(start, end, 1., 1)
        self.assertEqual(progress["completed"], [19])
        self.assertAlmostEqual(progress["elapsed_s"], 1.)
        self.assertAlmostEqual(progress["cpu_s"], .8)
        self.assertAlmostEqual(progress["average_cores"], .8)
        for bad in (None, {}, dict(end, expired=True), dict(end, elapsed_s=.95), dict(end, cpu_s=1.5)):
            with self.subTest(sample=bad), self.assertRaises(ValueError):
                _progress(start, bad, 1., 1)

    def test_replays_first_clear_cache_at_new_budget_and_reports_costs(self):
        for accelerator in ("mps", "cuda:0"):
            data = _archive(accelerator, rejected=(("busy", "clear"), ("clear", "uncertain")))
            before = deepcopy(data)
            result = replay(data)
            self.assertEqual(data, before)
            self.assertEqual(result["calibration_attempts"], 3)
            self.assertEqual(result["calibration_s"], 18.)
            self.assertEqual(result["collection_s"], sum(c["runs"]["collect"]["wall_s"] for c in data["cases"][:3]))
            collect, quiet, loaded = result["cases"][2:5]
            self.assertEqual(collect["runs"]["collect"]["devices"], [accelerator])
            self.assertEqual(quiet["runs"]["checked"]["devices"], [accelerator, "cpu"])
            self.assertEqual(quiet["runs"]["checked"]["source"], "cache")
            self.assertEqual(loaded["runs"]["checked"]["devices"], [accelerator])
            self.assertEqual(loaded["runs"]["checked"]["source"], "load")
            self.assertEqual(loaded["runs"]["cache"]["devices"], [accelerator, "cpu"])
            load = loaded["runs"]["checked"]["load"]
            self.assertEqual(load["completed"], [90] * 6)
            self.assertAlmostEqual(load["average_cores"], 5.)
            self.assertEqual(result["max_validation_difference"], 0.)

    def test_pressure_and_quiet_statistics_are_separate(self):
        result = replay(_archive())
        summary = result["summary"]
        savings = []
        for case in result["cases"][2:4]:
            self.assertEqual(case["best_fixed"], "single")
            runs = case["runs"]
            savings.append(100 * (1 - runs["checked"]["wall_s"] / runs["cache"]["wall_s"]))
        checked = summary["pressure"]["checked"]
        self.assertAlmostEqual(checked["median_saved_vs_cache_percent"], sum(savings) / 2)
        self.assertAlmostEqual(checked["worst_saved_vs_cache_percent"], min(savings))
        self.assertGreater(min(savings), 0.)
        self.assertLess(summary["quiet"]["checked"]["median_saved_vs_cache_percent"], 0.)

    def test_ambiguous_or_missing_internal_sample_blocks_reuse(self):
        for status in ("uncertain", "unavailable"):
            with self.subTest(status=status):
                result = replay(_archive(blocked=status))
                row = result["cases"][2]["runs"]["checked"]
                self.assertEqual(row["source"], "load")
                self.assertEqual(row["load"]["checked"], status)
                self.assertEqual(row["load"]["before"], "busy")

    def reject(self, changes):
        original = _archive()
        for path, value in changes:
            with self.subTest(path=path):
                data = deepcopy(original)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(data)

    def test_rejects_incomplete_studies_changed_inputs_or_quality(self):
        self.reject([
            (["complete"], False), (["cases"], []), (["workers"], True), (["cache_sha256"], "bad"),
            (["cases", 1, "seed"], 52511), (["cases", 2, "pressure"], False), (["cases", 3, "order"], []),
            (["cases", 1, "source_sha256"], _digest("other")), (["cases", 1, "optimizer", "steps"], 128),
            (["cases", 1, "fixture", "train"], _digest(["input", 52501])),
            (["cases", 4, "runs", "single", "tokens"], 1), (["cases", 2, "runs", "checked", "loss"], .2),
        ])
        data = _archive()
        for method, delta in (("joint", -.00015), ("cache", .00015)):
            row = data["cases"][1]["runs"][method]
            row["loss"] = row["validation"]["loss"] = 2.5 + delta
            row["loss_delta"] = abs(row["loss"] - 2.5)
        with self.assertRaisesRegex(ValueError, "Pairwise"):
            replay(data)

    def test_must_stop_on_first_clear_calibration(self):
        data = _archive(rejected=(("busy", "clear"),))
        data["cases"][0] = _archive()["cases"][0]
        with self.assertRaisesRegex(ValueError, "stop"):
            replay(data)
        data = _archive()
        decision = data["cases"][0]["runs"]["collect"]["device_selection"]
        decision["cpu_load"]["after_probe"] = _load("busy")
        decision["cache_written"] = False
        with self.assertRaisesRegex(ValueError, "stop"):
            replay(data)

    def test_rejects_missing_overrun_or_inactive_competition(self):
        row = ["cases", 2, "runs", "cache"]
        end = row + ["competition_end"]
        self.reject([
            (["cases", 1, "runs", "joint", "competition_start"], {}), (end, None),
            (end + ["workers"], 5), (end + ["elapsed_s"], 180.1), (end + ["expired"], True),
            (end + ["cpu_s"], 0.), (end + ["cpu_s"], 500.), (end + ["elapsed_s"], 1.),
            (end + ["completed"], [100] * 5), (end + ["completed"], [100] * 5 + [10]),
            (row + ["competition_start", "completed"], [10] * 5 + [True]),
            (row + ["competition_start", "elapsed_s"], .01),
        ])

    def test_rejects_invalid_load_reports_changed_cache_or_new_probes(self):
        cache = ["cases", 1, "runs", "cache", "device_selection"]
        checked = ["cases", 2, "runs", "checked", "device_selection"]
        self.reject([
            (["cases", 1, "runs", "single", "before", "logical_cpus"], 9),
            (["cases", 1, "runs", "joint", "after", "busy_fractions"], [.8, .7, .7]),
            (cache + ["cache_written"], True), (cache + ["plan", "completed_candidates"], 1),
            (cache + ["candidates", 0, "step_seconds", 1], .9), (cache + ["plan", "budget_seconds"], None),
            (checked + ["source"], "cache"), (checked + ["cpu_load", "status"], "clear"),
            (checked + ["cpu_load", "hosts", 0, "busy_fractions"], [0., .1, .1]),
            (checked + ["cpu_load", "hosts", 0, "seconds"], .3), (checked + ["selected_ranks"], [0, 1]),
        ])

    def test_strict_cli_input(self):
        encoded = json.dumps(_archive())
        with patch.object(Path, "read_bytes", return_value=encoded.encode()), redirect_stdout(StringIO()) as out:
            main(["--input", "synthetic.json"])
        self.assertIn("pressure", json.loads(out.getvalue())["summary"])
        for entry in ('"complete": true', '"x": NaN', '"x": 1e999'):
            invalid = "{" + entry + "," + encoded[1:]
            with patch.object(Path, "read_bytes", return_value=invalid.encode()), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    main([])
