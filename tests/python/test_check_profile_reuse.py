"""Synthetic TinyDecoder selection study. No device detection or training."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.check_profile_reuse import main, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.run_profile_reuse import CASES
from forest_p._device_selection import AutoDevices, _rescore_profiles, _score


def _raw(pair_rate):
    return [dict(ranks=ranks, step_seconds=[rate] * 6, setup_seconds=setup)
            for ranks, rate, setup in (([0], .08, .05), ([1], .2, .05), ([0, 1], pair_rate, 2.5))]


def _study(accelerator="mps"):
    # Both calibration runs choose the accelerator at 128 steps. Moving to
    # 320 steps splits their votes. At 512 steps they agree on using both.
    trials = [(128, dict(candidates=_raw(rate), seconds=6.)) for rate in (.068, .069)]
    roster = [dict(rank=i, node=0, device=d) for i, d in enumerate((accelerator, "cpu"))]
    data = dict(complete=True, accelerator=accelerator, precision="float32", cpu_threads=4,
                tolerance=.0002, batch=64, cases=[])
    for index, (seed, steps, order) in enumerate(CASES):
        policy = AutoDevices(lambda: None, steps, "synthetic", repeats=5)
        fixture = dict(valid=_digest("valid"), corpus=_digest("corpus"), train=_digest(seed),
                       initial_weights=_digest(["weights", seed]))
        case = dict(seed=seed, steps=steps, fixture=fixture, source_sha256=_digest("source"),
                    workload_config=dict(name="tiny", layers=4, width=256, heads=4, ffn=1024, length=128),
                    optimizer=dict(name="AdamW", lr=.0003, steps=steps, fused=False, foreach=False),
                    order=list(order), runs={})
        data["cases"].append(case)
        for name in order:
            measured = name in ("collect", "cold")
            zero = name in ("budget", "reuse")
            plan = dict(expected_runs=1, effective_runs=1, cost_source="step_count", probe_steps=18,
                        budget_seconds=0. if zero else None, probe_cost_seconds=None, saving_per_run_seconds=None,
                        skip_reason="seconds_budget_exceeded" if zero else None, candidate_count=3,
                        completed_candidates=3 if measured else 0, pruned_candidates=0, overrun_seconds=0.)
            selection, source = None, None
            if name in ("collect", "cold", "cache"):
                raw = (_raw(.077) if name == "cold" else trials[1 if name == "cache" else index][1]["candidates"])
                selection = _score(policy, raw)
                source = "measured" if measured else "cache"
            if name == "reuse":
                selection, plan["profile_reuse"] = _rescore_profiles(policy, None, trials, [])
                source = "profiles"
            if zero and not selection:
                selection = dict(selected_ranks=[0], baseline_rank=None, candidates=[], steps=steps, probe_steps=18,
                                 reason="seconds_budget_exceeded")
                source = "budget"
            selection_s = 6. if measured else .01 if selection else 0.
            if name == "collect" or zero:
                observations = []
                if index in (1, 4) or index == 3 and name == "budget":
                    observations.append(dict(ranks=[0], runs=2 if index == 4 else 1, failures=0,
                                             median_seconds=.08 * steps + .4, mad_seconds=0.,
                                             first_batch=dict(allocations=[64], times_s=[.1])))
                reason = "insufficient_evidence" if index in (1, 3, 4) else "no_history"
                selection.update(history_key=_digest("key"), history=dict(
                    recommended_ranks=None, invalidate=False, reason=reason, observations=observations))
            if selection:
                selection.update(roster=roster, plan=plan, source=source, calibration_seconds=selection_s,
                                 action="probe" if measured else "direct" if source == "budget" else "reuse",
                                 cache_written=index == 1)
            ranks = selection["selected_ranks"] if selection else [0, 1] if name == "joint" else [0]
            devices = [roster[i]["device"] for i in ranks]
            samples = [steps * 48, steps * 16] if len(devices) == 2 else [steps * 64]
            training = (.069 if len(devices) == 2 else .08) * steps
            tokens = steps * 64 * 128
            caps = {accelerator: 16 if accelerator == "mps" else 32, "cpu": 8}
            case["runs"][name] = dict(
                wall_s=training + selection_s + 1., training_s=training, selection_s=selection_s,
                device_selection=selection, source=source, devices=devices, final_weights_sha256=_digest(seed + 1),
                cpu_threads_by_rank=[4] * len(devices), microbatches=[caps[d] for d in devices],
                samples=steps * 64, samples_by_worker=samples,
                tokens=tokens, tokens_by_worker=[n * 128 for n in samples],
                tokens_per_second=tokens / training, loss=2.5, loss_delta=0.,
                validation=dict(loss=2.5, device="cpu", tokens=2048, operators="native", cpu_threads=4))
    return data


class ProfileReplayTests(unittest.TestCase):
    def test_bundled_m5_report_replays_with_current_policy(self):
        archive = Path(__file__).resolve().parents[2] / "benchmarks/profiles-m5.json"
        result = replay(json.loads(archive.read_bytes()))
        self.assertEqual(sum(len(c["runs"]) for c in result["cases"]), 20)
        for case in result["cases"][2:4]:
            self.assertEqual(case["best_fixed"], "joint")
            self.assertEqual(case["runs"]["reuse"]["devices"], ["mps", "cpu"])
            self.assertEqual(case["runs"]["reuse"]["source"], "profiles")
            self.assertEqual(case["runs"]["budget"]["source"], "budget")
        self.assertLessEqual(result["max_validation_difference"], 2.e-4)

    def test_reprojection_changes_by_budget_and_falls_back_on_disagreement(self):
        for accelerator in ("mps", "cuda:0"):
            data = _study(accelerator)
            before = deepcopy(data)
            result = replay(data)
            self.assertEqual(data, before)
            self.assertEqual(sum(len(c["runs"]) for c in result["cases"]), 20)
            self.assertEqual((result["calibration_s"], result["all_calibration_s"]), (12., 24.))
            long, other, short, intermediate = result["cases"][2:]
            self.assertEqual(long["runs"]["reuse"]["devices"], [accelerator, "cpu"])
            self.assertEqual(short["runs"]["reuse"]["devices"], [accelerator])
            self.assertEqual(short["runs"]["reuse"]["source"], "profiles")
            self.assertEqual(intermediate["runs"]["reuse"]["source"], "budget")
            self.assertEqual(intermediate["runs"]["reuse"]["profile_reason"], "profile_disagreement")
            self.assertEqual(long["best_fixed"], "joint")
            self.assertEqual(other["runs"]["cache"]["source"], "cache")
            self.assertEqual(long["runs"]["budget"]["devices"], [accelerator])
            self.assertEqual(result["max_validation_difference"], 0.)

    def test_end_to_end_summary_uses_both_seeds_and_own_fastest_control(self):
        data = _study()
        data["cases"][2]["runs"]["joint"]["wall_s"] = 50.
        result = replay(data)
        first, second = result["cases"][2:4]
        self.assertEqual(first["best_fixed"], "single")
        self.assertEqual(second["best_fixed"], "joint")
        a = 100 * (first["runs"]["reuse"]["wall_s"] / first["runs"]["single"]["wall_s"] - 1)
        b = 100 * (second["runs"]["reuse"]["wall_s"] / second["runs"]["joint"]["wall_s"] - 1)
        self.assertLess(a, 0.)
        self.assertAlmostEqual(result["summary_512"]["reuse"]["median_gap_percent"], (a + b) / 2)
        self.assertAlmostEqual(result["summary_512"]["reuse"]["worst_gap_percent"], max(a, b))

    def test_validation_compares_every_pair_even_if_each_matches_first(self):
        data = _study()
        for name, delta in (("joint", -.00015), ("budget", .00015)):
            row = data["cases"][2]["runs"][name]
            row["loss"] = row["validation"]["loss"] = 2.5 + delta
            row["loss_delta"] = abs(2.5 - row["loss"])
        with self.assertRaisesRegex(ValueError, "Pairwise"):
            replay(data)

    def reject(self, changes):
        for path, value in changes:
            with self.subTest(path=path):
                data = _study()
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(data)

    def test_reject_invalid_case_order_input_and_workload(self):
        self.reject([
            (["complete"], False), (["tolerance"], .1), (["cases", 3, "order"], list(CASES[2][2])),
            (["cases", 2, "seed"], 52401), (["cases", 1, "source_sha256"], _digest("other")),
            (["cases", 3, "fixture", "train"], _digest(52403)), (["cases", 4, "fixture", "valid"], _digest(0)),
            (["cases", 4, "optimizer", "fused"], 0), (["cases", 3, "workload_config", "layers"], 2),
            (["cases", 4, "runs"], {}), (["cases", 5], None),
        ])

    def test_reject_timing_worker_or_validation_tampering(self):
        joint = ["cases", 2, "runs", "joint"]
        self.reject([(joint + [k], v) for k, v in (
            ("wall_s", 1.), ("training_s", True), ("selection_s", .01), ("tokens_per_second", 1.),
            ("samples_by_worker", [1, 2]), ("tokens_by_worker", [1, 2]), ("tokens", 0),
            ("microbatches", [16, 16]), ("cpu_threads_by_rank", [4, 3]), ("devices", ["cpu", "mps"]),
            ("loss", float("nan")), ("loss_delta", .01), ("final_weights_sha256", "bad"),
        )] + [(joint + ["validation", "tokens"], 2047), (joint + ["validation", "device"], "mps")])

    def test_reject_wrong_cache_calibration_or_history_leakage(self):
        data = _study()
        runs = data["cases"][2]["runs"]
        # A valid 512-step score from the first profile is still the wrong cache.
        prior = data["cases"][0]["runs"]["collect"]["device_selection"]["candidates"]
        raw = [{k: p[k] for k in ("ranks", "step_seconds", "setup_seconds")} for p in prior]
        runs["cache"]["device_selection"].update(_score(AutoDevices(lambda: None, 512, "test"), raw))
        with self.assertRaisesRegex(ValueError, "cache"):
            replay(data)
        reuse = ["cases", 2, "runs", "reuse", "device_selection"]
        self.reject([
            (reuse + ["selected_ranks"], [0]), (reuse + ["source"], "cache"),
            (reuse + ["plan", "profile_reuse", "source_steps"], [128, 512]),
            (reuse + ["plan", "completed_candidates"], 1),
            (reuse + ["candidates", 0, "trial_projected_seconds"], [0., 0.]),
            (["cases", 3, "runs", "reuse", "device_selection", "history"],
             data["cases"][3]["runs"]["budget"]["device_selection"]["history"]),
            (["cases", 1, "runs", "collect", "device_selection", "cache_written"], False),
            (["cases", 2, "runs", "cold", "device_selection", "history_key"], _digest(1)),
            (["cases", 4, "runs", "reuse", "device_selection", "history", "observations", 0, "median_seconds"],
             128 * .08 + .5),
            (["cases", 2, "runs", "budget", "device_selection", "plan", "budget_seconds"], None),
            (["cases", 0, "runs", "collect", "device_selection", "candidates", 0, "step_seconds"], [.1]),
        ])

    def test_cli_rejects_duplicate_keys_and_nonfinite_numbers(self):
        encoded = json.dumps(_study())
        with patch.object(Path, "read_bytes", return_value=encoded.encode()), redirect_stdout(StringIO()) as out:
            main(["--input", "study.json"])
        self.assertIn("summary_512", json.loads(out.getvalue()))
        for extra in ('"complete":true', '"extra":NaN', '"extra":1e400'):
            invalid = "{" + extra + "," + encoded[1:]
            with patch.object(Path, "read_bytes", return_value=invalid.encode()), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    main([])
