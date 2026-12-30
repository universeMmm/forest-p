"""Exercise offline policy reconstruction independently of torch, psutil or a disk store."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_load import _plan, _sentinel, replay
from benchmarks.run_qwen_history import options
from forest_p import _experiment_history as history


ROOT = Path(__file__).resolve().parents[2]


def sample(status):
    value = {"clear": .20, "busy": .7, "uncertain": .4, "unavailable": None}[status]
    return dict(status=status, logical_cpus=10 if value else 0, busy_fractions=[value] * 3 if value else [],
                seconds=.12)


class ArchivedQwenLoadChecks(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "benchmarks" / "qwen-load-m5.json").read_bytes())

    def test_archived_plans_and_quality_replay_without_current_observations(self):
        with patch.object(history._cpu_load, "observe", side_effect=AssertionError):
            result = replay(self.data)
        self.assertEqual(result["training_runs"], sum(len(r["execution"]["tasks"]) for r in self.data["records"]))
        self.assertEqual(result["comparison_count"], sum(map(len, self.data["quality"].values())))
        self.assertEqual([row["pressure"] for row in result["groups"]], [True, True, False])
        for group in result["groups"]:
            runs = group["runs"]
            best = min(runs[k]["wall_s"] for k in ("serial", "pair"))
            self.assertAlmostEqual(group["gap_percent"], 100 * (runs["auto"]["wall_s"] / best - 1))
            if runs["auto"]["plan_status"] != "clear":
                self.assertNotIn("cpu", runs["auto"]["resources"])

    def test_subprocess_cannot_start_during_cpu_observation(self):
        record = self.data["records"][-1]
        tasks = record["execution"]["tasks"]
        launches = [task["attempts"][0]["result"]["run"] for task in tasks]
        shift = min(run["start_s"] for run in launches) - record["plan_s"] - .01
        self.assertGreater(shift, 0.)
        for run in launches:
            run["start_s"] -= shift
            run["end_s"] -= shift
        with self.assertRaisesRegex(ValueError, "clock windows"):
            replay(self.data)

    def test_pressure_evidence_and_trajectories_are_verified(self):
        row = next(r for r in self.data["records"] if r["pressure"] and r["kind"] == "auto")
        end = row["competition_end"]
        end["expired"] = True
        with self.assertRaisesRegex(ValueError, "expired competition"):
            replay(self.data)
        end["expired"] = False
        row["execution"]["tasks"][0]["attempts"][0]["result"]["run"]["report"]["validation_loss"] = 10.
        with self.assertRaisesRegex(ValueError, "validation target"):
            replay(self.data)


class QwenLoadChecks(unittest.TestCase):
    def setUp(self):
        self.context = "1" * 64
        self.store = history.ExperimentHistory("unused", "test", "test", cpu_resources=("cpu",))

        def row(seconds, **resources):
            ids = [history._member(self.context, task, [device]) for task, device in resources.items()]
            return dict(signature=sorted(ids), seconds=seconds, quality_ok=True, retries=0)

        self.rows = [row(8., first="cpu", second="mps"), row(6., first="cpu"),
                     row(7., second="mps"), row(5., first="mps")]

    def plan(self, state):
        def read(directory, key, age, *, capture):
            capture.update(now=100., latest=99., identities=[(i, 99.) for i in range(len(self.rows))])
            return "hit", self.rows

        with patch.object(history.ExperimentHistory, "_key", return_value=self.context), \
                patch.object(history._cpu_load, "observe", return_value=sample(state)), \
                patch.object(history.store, "recent", side_effect=read):
            return self.store.plan(options("mps"))

    def test_dynamic_decisions_replay_without_live_observations(self):
        for status in ("clear", "busy", "uncertain", "unavailable"):
            with self.subTest(status=status):
                plan = self.plan(status)
                decision = _plan(plan, self.context, self.rows, "mps", set())
                self.assertEqual(decision["devices"], ["cpu" if status == "clear" else "mps", "mps"])
                self.assertEqual(decision["predicted_s"], 8. if status == "clear" else 12.)

    def test_modified_plans_load_transitions_and_extra_evidence_are_rejected(self):
        plan = self.plan("clear")
        with self.assertRaises(ValueError):
            _plan(plan, self.context, self.rows + self.rows, "mps", set())
        plan["history"]["cpu_load"] = sample("busy")
        with self.assertRaises(ValueError):
            _plan(plan, self.context, self.rows, "mps", set())
        plan = self.plan("busy")
        plan["selected"] = "independent"
        with self.assertRaises(ValueError):
            _plan(plan, self.context, self.rows, "mps", set())

    def test_two_different_devices_need_not_run_concurrently(self):
        self.rows[0]["seconds"] = 25.
        self.rows[1]["seconds"] = 3.
        decision = _plan(self.plan("clear"), self.context, self.rows, "mps", set())
        self.assertEqual(decision["devices"], ["cpu", "mps"])
        self.assertFalse(decision["parallel"])
        self.assertEqual(decision["predicted_s"], 10.)

    def test_stale_decision_requires_a_real_load_rejection_without_callbacks(self):
        start = dict(completed=[1] * 6, elapsed_s=.2, cpu_s=1., workers=6, expired=False)
        end = dict(start, completed=[4] * 6, elapsed_s=.5, cpu_s=2.)
        row = dict(reason="load_changed", skipped=False, rejected=True, before=sample("busy"), after=sample("busy"),
                   error="CPU load changed to busy. Plan again.", callbacks=[], wall_s=.2,
                   competition_start=start, competition_end=end)
        baseline = dict(status="clear", devices=["cpu", "mps"])
        self.assertEqual(_sentinel(row, baseline, 6, set()), "rejected")
        for change in (dict(callbacks=[{}]), dict(error="wrong store"), dict(wall_s=.6),
                       dict(execution={}), dict(skipped=True)):
            with self.assertRaises(ValueError):
                _sentinel(dict(row, **change), baseline, 6, set())


if __name__ == "__main__":
    unittest.main()
