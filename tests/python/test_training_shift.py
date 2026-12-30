"""Verify stage accounting, replayed device choices and supervised load boundaries."""
from contextlib import contextmanager
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import _training_load, check_training_shift as audit


class LoadTests(unittest.TestCase):
    @patch("benchmarks._training_load.os.cpu_count", return_value=10)
    def test_load_requires_two_validation_barriers(self, cpus):
        _training_load.validate_interval(5, 8, 16, 4, 17)
        for params in [(0, 8, 16, 4, 17), (7, 8, 16, 4, 17), (True, 8, 16, 4, 17), (2, 8, 16, None, 17),
                       (2, 8, 16, 4, 16), (2, 6, 16, 4, 17), (2, 4, 9, 4, 17), (2, 0, 16, 4, 17), (2, 8, 8, 4, 17)]:
            with self.assertRaises(ValueError):
                _training_load.validate_interval(*params)
        cpus.return_value = 4
        with self.assertRaises(ValueError):
            _training_load.validate_interval(3, 8, 16, 4, 17)

    @staticmethod
    @contextmanager
    def child(workers, *, expired=False):
        start = dict(completed=[1] * workers, expired=False)
        end = dict(completed=[3] * workers, expired=expired)
        data = (json.dumps(start) + "\n" + json.dumps(end) + "\n").encode()
        with io.BytesIO() as write, io.BytesIO(data) as read:
            yield SimpleNamespace(stdin=write, stdout=read, returncode=0)

    def test_early_stop_never_leaves_an_active_child(self):
        with patch.object(_training_load, "_child", side_effect=self.child) as create:
            manager = _training_load.Competition(2, 8, 16)
            manager.boundary(4, False)
            manager.boundary(8, True)
            create.assert_not_called()
            manager.boundary(8, False)
            proc = manager.proc
            self.assertFalse(proc.stdin.closed)
            manager.boundary(12, True)
            self.assertTrue(proc.stdin.closed)
            self.assertEqual(manager.report["last_step"], 12)
            manager.close()
            self.assertIsNone(manager.proc)

    def test_expired_and_interrupted_intervals(self):
        with patch.object(_training_load, "_child", side_effect=lambda w: self.child(w, expired=True)):
            manager = _training_load.Competition(1, 8, 16)
            manager.boundary(8, False)
            with self.assertRaisesRegex(RuntimeError, "cover"):
                manager.boundary(16, False)
            self.assertIsNone(manager.proc)
            manager.boundary(8, False)
            proc = manager.proc
            manager.close()
            self.assertTrue(proc.stdin.closed)

    def test_inspect_uses_real_allocations_and_excludes_validation(self):
        raw = dict(model="TinyDecoder", batch=4, devices=["mps", "cpu"], steps=3, samples=12, tokens=24,
                   optimizer=dict(steps=3), validation=dict(loss=1.), training_seconds=6.,
                   sequence_lengths=[2] * 3, workload_config=dict(length=2),
                   history=[dict(step=i, allocations=[4 - i, i], next_allocations=[3, 1],
                                 times_s=[.04, .05]) for i in range(1, 4)],
                   quality_target=dict(max_steps=3, target_loss=1., validate_every=2, reached=True,
                       training_with_validation_seconds=9., validation_seconds=3.,
                       first_hit_step=3, first_hit_seconds=8., first_hit_tokens=24,
                       trajectory=[dict(step=2, loss=2., tokens=16, elapsed_seconds=5., seconds=2.),
                                   dict(step=3, loss=1., tokens=24, elapsed_seconds=8., seconds=1.)]),
                   device_selection=dict(steps=3, plan={}, source="measured", selected_ranks=[0, 1],
                       roster=[dict(rank=0, device="mps"), dict(rank=1, device="cpu")],
                       candidates=[dict(ranks=[0, 1], step_seconds=[2., 1., 1., 3.],
                                        median_step_seconds=1., projected_seconds=9., setup_seconds=5.,
                                        root_cost_seconds=0.)]))
        r = audit.inspect_report(raw)
        self.assertEqual(r["training_prediction_s"], 4.)
        self.assertEqual(r["final_wait_s"], 1.)
        self.assertEqual([v["cpu_samples"] for v in r["intervals"]], [3, 3])
        self.assertEqual([v["changes"] for v in r["intervals"]], [1, 1])
        self.assertEqual([v["cpu_slowest_steps"] for v in r["intervals"]], [2, 1])
        self.assertEqual([v["training_s"] for v in r["intervals"]], [3., 2.])
        self.assertEqual([v["predicted_s"] for v in r["intervals"]], [3., 1.])
        self.assertEqual(r["intervals"][1]["error_percent"], -50.)
        raw["device_selection"]["candidates"][0]["median_step_seconds"] = 5.
        with self.assertRaisesRegex(ValueError, "median"):
            audit.inspect_report(raw)
        candidate = raw["device_selection"]["candidates"][0]
        candidate["median_step_seconds"] = 1.
        candidate["projected_seconds"] = 100.
        with self.assertRaisesRegex(ValueError, "projection"):
            audit.inspect_report(raw)
        candidate["projected_seconds"] = 9.
        with audit._offline_package(audit._PACKAGE):
            from forest_p._probe_schedule import make_schedule, project

        def periodic(cycle):
            schedule = make_schedule(cycle, 3, 3)
            cost, _, parts = project(schedule, candidate["step_seconds"])
            raw["device_selection"]["plan"]["step_cycle"] = schedule
            candidate.pop("median_step_seconds", None)
            candidate.update(step_classes=parts, projected_seconds=5. + cost)
            return audit.inspect_report(raw)
        r = periodic((2, 2))
        self.assertEqual(r["prediction_status"], "fresh_cycle")
        self.assertEqual([x["predicted_s"] for x in r["intervals"]], [3., 1.])
        raw["sequence_lengths"][0] = 1
        raw["quality_target"]["trajectory"][0]["tokens"] = 12
        raw["quality_target"]["trajectory"][1]["tokens"] = 20
        raw["tokens"] = raw["quality_target"]["first_hit_tokens"] = 20
        r = periodic((1, 2, 2))
        self.assertEqual(r["prediction_status"], "fresh_cycle")
        self.assertEqual([x["predicted_s"] for x in r["intervals"]], [3., 1.])
        raw["device_selection"] = None
        r = audit.inspect_report(raw)
        self.assertEqual(r["prediction_status"], "no_fresh_profile")
        self.assertNotIn("training_prediction_s", r)


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(audit.__file__).with_name("training-shift-m5.json").read_bytes())

    def reject(self, edit):
        data = deepcopy(self.data)
        edit(data["cases"])
        with self.assertRaises(ValueError):
            audit.replay(data)

    def test_real_control_and_shift_comparisons(self):
        report = audit.replay(self.data)
        self.assertTrue(report["all_targets_reached"])
        self.assertLessEqual(report["max_validation_difference"], .0002)
        self.assertEqual((report["training_runs"], report["competition_runs"]), (16, 8))
        self.assertEqual(len(report["pairs"]), 8)
        for case in report["cases"]:
            for arm, row in case["runs"].items():
                parts = row["intervals"]
                self.assertEqual([v["last_step"] for v in parts], [192, 384, row["steps"]])
                self.assertAlmostEqual(row["training_s"], sum(v["training_s"] for v in parts) + row["final_wait_s"])
                self.assertEqual(row["competition"] is not None, case["group"] == "shift")
                self.assertEqual("training_prediction_s" in row, arm == "cold")
                if arm == "joint":
                    self.assertTrue(all(v["cpu_samples"] > 0 for v in parts))
                if arm == "single":
                    self.assertTrue(all(v["cpu_samples"] == 0 for v in parts))
            cost = case["costs"]
            self.assertAlmostEqual(cost["loop_saved_s"] - cost["extra_selection_s"] - cost["other_extra_s"],
                                   cost["wall_saved_s"])
            for field, key in (("end_to_end", "wall_s"), ("time_to_target", "first_hit_s")):
                best = min(case["runs"][m][key] for m in ("single", "joint"))
                self.assertAlmostEqual(case[field]["gaps_percent"]["cold"],
                                       100 * (case["runs"]["cold"][key] / best - 1))

    def test_reject_repeated_runs_wrong_orders_or_inputs(self):
        self.reject(lambda c: c[1].update(order=c[0]["order"]))
        self.reject(lambda c: c[1]["fixture"].update(train=c[2]["fixture"]["train"]))
        self.reject(lambda c: c[1]["runs"]["cold"].update(report_sha256=c[0]["runs"]["cold"]["report_sha256"]))
        self.reject(lambda c: c[0]["runs"].pop("zero"))

    def test_reject_fake_cpu_coverage(self):
        def alter(update):
            self.reject(lambda c: update(c[1]["runs"]["cold"]["competition"]))
        alter(lambda x: x.update(after_step=1))
        alter(lambda x: x["end"].update(expired=True))
        alter(lambda x: x["end"].update(completed=x["start"]["completed"]))
        alter(lambda x: x.update(finish_s=999.))
        alter(lambda x: x["end"].update(elapsed_s=119.))
        self.reject(lambda c: c[0]["runs"]["zero"].update(competition=c[1]["runs"]["zero"]["competition"]))
        self.reject(lambda c: c[1]["runs"]["cold"].update(competition=None))

    def test_reject_changed_timing_allocation_or_prediction(self):
        self.reject(lambda c: c[0]["runs"]["joint"]["compute_seconds"][0].pop())
        self.reject(lambda c: c[0]["runs"]["joint"]["compute_seconds"][0].__setitem__(0, 999.))
        self.reject(lambda c: c[0]["runs"]["single"]["formal"]["cpu_samples"].__setitem__(1, 1))
        self.reject(lambda c: c[0]["runs"]["cold"]["device_selection"]["candidates"][0].update(median_step_seconds=9.))
        self.reject(lambda c: c[1]["runs"]["cold"]["quality"]["trajectory"][0].update(loss=0.))

    def test_peer_compute_must_fit_between_validation_starts(self):
        def overrun(cases):
            row = cases[0]["runs"]["joint"]
            row["rank_seconds"][1][0] += 4.
            row["compute_seconds"][0][1] += 4.
        self.reject(overrun)

        def zero_with_work(cases):
            samples = cases[0]["runs"]["joint"]["formal"]["cpu_samples"]
            samples[:2] = [0, sum(samples[:2])]
        self.reject(zero_with_work)

    def test_previous_long_jobs_use_actual_training_length(self):
        rows = audit.previous(json.loads(Path(audit.__file__).with_name("expected-steps-m5.json").read_bytes()))
        self.assertEqual(len(rows), 10)
        x = next(v for v in rows if v["seed"] == 54931 and v["arm"] == "cold")
        self.assertEqual(x["planned_steps"], 1792)
        self.assertEqual(x["intervals"][-1]["last_step"], 1280)
        self.assertAlmostEqual(x["training_prediction_s"], 81.436, places=2)
        self.assertEqual(sum(v["changes"] for v in x["intervals"]), 31)
