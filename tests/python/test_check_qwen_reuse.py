"""Independent checks for one shared history and two chronological replay arms."""
from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import patch

from benchmarks.check_qwen_reuse import _group, _score, _summary, _timing, replay
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_reuse import AUTO, COLD, ORDER
from benchmarks.summarize_qwen_trials import _load


def _run(seconds, placement, *, fallback=None, priced=("fresh", "series", "parallel")):
    return dict(seconds=seconds, placement=placement, selected=placement,
                sessions=[{}] * (1 if placement == "cpu" else 2),
                fallback=fallback, reference_estimates_seconds=dict.fromkeys(priced, 4.),
                timing_seconds=dict(training=seconds), status="recorded", drifted=False)


def _example(reuse, dedicated, extra=2.):
    return _group((1, 2), dict(fresh=_run(12., "fresh"), parallel=_run(8., "parallel"),
                               series=_run(10., "series"), reuse=reuse, dedicated=dedicated), extra)


class AccountingTests(unittest.TestCase):
    def test_order_balances_each_fixed_control_with_each_automatic_arm(self):
        scheduled = {seed for i, arm, pair in ORDER if arm.startswith("scheduled_") for seed in pair}
        self.assertEqual(len(scheduled), 16)
        self.assertEqual(COLD, "series")
        held = set()
        orders = []
        for index in range(1, 7):
            items = [(arm, seeds) for i, arm, seeds in ORDER if i == index]
            seeds, = {pair for arm, pair in items}
            held.update(seeds)
            orders.append([arm for arm, pair in items])
            self.assertCountEqual(orders[-1], (*AUTO, "fresh", "series", "parallel"))
        self.assertEqual(len(held), 12)
        self.assertTrue(held.isdisjoint(scheduled))
        for arm in AUTO:
            for control in {"fresh", "series", "parallel", *AUTO} - {arm}:
                self.assertEqual(sum(order.index(arm) < order.index(control) for order in orders), 3)

    def test_common_work_once_and_probe_only_for_dedicated(self):
        groups = [_example(_run(7., "parallel"), _run(8., "parallel")),
                  _example(_run(9., "parallel"), _run(6., "parallel"))]
        scheduled, extra = [_run(20., "fresh")], [_run(4., "cpu")]
        reuse, dedicated, fixed = [_summary(groups, scheduled, extra, arm) for arm in (*AUTO, COLD)]
        self.assertEqual([r["total_seconds"] for r in (reuse, dedicated, fixed)], [36., 38., 40.])
        self.assertEqual([r["total_runs"] for r in (reuse, dedicated, fixed)], [6, 7, 6])
        self.assertEqual([r["extra_seconds"] for r in (reuse, dedicated, fixed)], [0., 4., 0.])
        self.assertEqual(dedicated["held_runs"], 4)
        self.assertEqual(dedicated["seconds"], 14.)
        self.assertEqual(dedicated["with_extra_seconds"], 18.)
        self.assertEqual(dedicated["timing_seconds"], {"training": 14.})
        self.assertEqual(dedicated["saved_vs_cold_seconds"], 2.)
        self.assertAlmostEqual(dedicated["total_gap_percent"], 100 * (38/36 - 1))
        self.assertEqual(dedicated["median_gap_percent"], -12.5)
        self.assertEqual(dedicated["median_with_extra_percent"], 12.5)
        self.assertEqual(dedicated["worst_with_extra_percent"], 25.)
        self.assertEqual(groups[0]["scores"]["dedicated"]["gap_with_extra_percent"], 25.)
        self.assertEqual(reuse["median_gap_percent"], reuse["median_with_extra_percent"])
        self.assertNotIn("manual", fixed)

    def test_fallback_cost_is_included_without_scoring_the_choice(self):
        first = _run(12., COLD, fallback="no_estimate", priced=())
        first.update(status="cpu_load_changed", drifted=None)
        second = _run(6., "parallel")
        second.update(drifted=True)
        groups = [_example(first, second), _example(second, first)]
        result = _summary(groups, [], [_run(4., "cpu")], "reuse")
        self.assertEqual((result["planned"], result["manual"], result["adoption_percent"]), (1, 1, 50.))
        self.assertEqual((result["comparable"], result["compared_among_priced"], result["misselected"]), (1, 1, 0))
        self.assertEqual(result["fallbacks"], {"no_estimate": 1})
        self.assertEqual((result["unrecorded"], result["drifted"]), (1, 1))
        self.assertEqual((result["seconds"], result["worst_gap_percent"]), (18., 50.))
        self.assertIsNone(groups[0]["scores"]["reuse"]["misselected"])

    def test_distinguish_timing_variation_missing_prices_and_ranking_errors(self):
        costs = dict(fresh=12., series=10., parallel=8.)
        coverage = _score(_run(5., "series", priced=("fresh", "series")), costs, 0.)
        self.assertTrue(coverage["misselected"])
        self.assertFalse(coverage["misselected_among_priced"])
        self.assertEqual((coverage["placement_gap_percent"], coverage["timing_gap_percent"]), (25., -50.))
        one = _score(_run(12., "series", priced=("series",)), costs, 0.)
        self.assertIsNone(one["misselected_among_priced"])
        self.assertTrue(_score(_run(10., "series"), costs, 0.)["misselected_among_priced"])
        split = _score(_run(7., "split_serial"), costs, 0.)
        self.assertIsNone(split["misselected"])
        with self.assertRaisesRegex(ValueError, "verified estimate"):
            _score(_run(6., "parallel", priced=("series", "fresh")), costs, 0.)


class PhaseTests(unittest.TestCase):
    @staticmethod
    def case(placement):
        row = dict(execution=dict(tasks=[dict(task="first", end_seconds=10.), dict(task="second", end_seconds=9.)],
                                  history=dict(cpu_load=dict(before=dict(seconds=.125), after=dict(seconds=.125)))),
                   plan=dict(history=dict(cpu_load=dict(seconds=.25))))
        series = dict(startup_seconds=.5, cleanup_seconds=.5) if placement == "series" else None
        sessions = [dict(task=task, launch_s=None if series else .5, exit_and_dispatch_s=None if series else .5,
                         phases=dict(startup=.5, script_setup=0., loading=.5, training=train, validation=.5,
                                     finalization=.5, outside=1.)) for task, train in (("first", 6.), ("second", 5.))]
        run = dict(seconds=20., plan_s=.375, rejected_s=.125, placement=placement, sessions=sessions, series=series)
        _timing(row, run)
        return run

    def test_concurrent_phase_uses_last_finisher_and_counts_each_sample_once(self):
        run = self.case("parallel")
        self.assertEqual(run["timed_tasks"], ["first"])
        times = run["timing_seconds"]
        self.assertEqual((times["sampling"], times["planning"], times["rejection"]), (.5, .125, .125))
        self.assertEqual((times["training"], times["launch"], times["exit_and_dispatch"]), (6., .5, .5))
        self.assertEqual(sum(times.values()), run["seconds"])

    def test_sequential_phases_charge_the_process_lifetime_once_per_worker(self):
        for name, expected in (("series", .5), ("fresh", 1.)):
            with self.subTest(name=name):
                run = self.case(name)
                self.assertEqual(run["timed_tasks"], ["first", "second"])
                times = run["timing_seconds"]
                self.assertEqual((times["training"], times["launch"], times["exit_and_dispatch"]),
                                 (11., expected, expected))
                self.assertEqual(sum(times.values()), run["seconds"])


class ReuseArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _load(Path(__file__).resolve().parents[2] / "benchmarks/qwen-reuse-m5.json")

    def test_offline_replay_accounts_for_only_completed_measurements(self):
        class NoTraining:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"sqlite3", "torch", "transformers", "peft", "psutil"}:
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoTraining(), *sys.meta_path]), \
                patch("time.time", side_effect=AssertionError), patch("subprocess.run", side_effect=AssertionError):
            for name in tuple(sys.modules):
                if name == "forest_p" or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            result = replay(self.raw)
            self.assertNotIn("forest_p", sys.modules)
        records = self.raw["records"]
        self.assertEqual((result["training_runs"], result["scheduled_jobs"], result["comparisons"]), (77, 29, 120))
        self.assertLessEqual(result["max_difference"], .0002)
        self.assertEqual(result["resume"], dict(
            reason="interrupted_fixed_control", completed_submissions=38, repeated_label="38-fresh",
            discarded_worker_reports=1, gap_seconds=records[-1]["window_s"][0] - records[-2]["window_s"][1]))
        self.assertAlmostEqual(result["measured_seconds"], sum(row["wall_s"] for row in records))
        scheduled = sum(row["wall_s"] for row in records[:8])
        for arm, totals in result["overall"].items():
            with self.subTest(arm=arm):
                extra = records[8]["wall_s"] if arm == "dedicated" else 0.
                held = sum(row["wall_s"] for row in records if row["arm"] == arm)
                self.assertEqual(totals["total_runs"], 29 if arm == "dedicated" else 28)
                self.assertEqual(totals["total_seconds"], scheduled + extra + held)
                self.assertAlmostEqual(sum(totals["timing_seconds"].values()), held)

    def test_sensitivity_excludes_the_whole_resumed_group_and_charges_the_probe_once(self):
        result = replay(self.raw)
        records = self.raw["records"]
        scheduled = sum(row["wall_s"] for row in records[:8])
        controls = ("fresh", "series", "parallel")
        best = [min(r["wall_s"] for r in records if r["index"] == i and r["arm"] in controls)
                for i in range(1, 6)]
        self.assertCountEqual(result["sensitivity"], (*controls, *AUTO))
        for arm, totals in result["sensitivity"].items():
            with self.subTest(arm=arm):
                extra = records[8]["wall_s"] if arm == "dedicated" else 0.
                held = [r["wall_s"] for r in records if r["arm"] == arm and r["index"] < 6]
                self.assertEqual((totals["requests"], totals["held_runs"]), (5, 10))
                self.assertEqual(totals["extra_seconds"], extra)
                self.assertEqual(totals["total_seconds"], scheduled + extra + sum(held))
                gaps = [100 * ((t + extra / 5) / b - 1) for t, b in zip(held, best, strict=True)]
                self.assertAlmostEqual(totals["median_with_extra_percent"], median(gaps))
                self.assertAlmostEqual(totals["worst_with_extra_percent"], max(gaps))

    def test_each_decision_sees_only_its_own_history_after_the_fork(self):
        result = replay(self.raw)
        records = self.raw["records"]
        fork = records[7]["output_digest"]
        self.assertEqual(records[8]["input_digest"], fork)
        previous = dict(reuse=fork, dedicated=records[8]["output_digest"])
        self.assertEqual(len(result["groups"]), 6)
        for index, group in enumerate(result["groups"], 1):
            rows = [r for r in records if r["index"] == index]
            self.assertEqual(group["order"], [r["arm"] for r in rows])
            for row in rows:
                arm = row["arm"]
                run = group["runs"][arm]
                self.assertEqual((run["label"], run["seeds"], run["seconds"]),
                                 (row["label"], group["seeds"], row["wall_s"]))
                if arm not in AUTO:
                    self.assertEqual(row["input_digest"], records[0]["input_digest"])
                    continue
                self.assertEqual(row["input_digest"], previous[arm])
                previous[arm] = row["output_digest"]
                solo, = [item for item in run["coverage"] if item["assignments"] == {"first": ["cpu"]}]
                self.assertEqual(solo["samples"], 1 if arm == "dedicated" else 0)
                if arm == "reuse":
                    default = run["same_history_without_reuse"]
                    self.assertNotIn("parallel", default["reference_estimates_seconds"])
                    batch, = [item for item in run["coverage"] if item.get("whole_batch")]
                    self.assertEqual(batch["eligible"], "parallel" in run["reference_estimates_seconds"])
        self.assertEqual(result["overall"]["reuse"]["executed"], {"parallel": 5, "series": 1})
        self.assertEqual(result["overall"]["dedicated"]["executed"], {"parallel": 1, "series": 2, "fresh": 3})

    def test_resume_disclosure_is_required_and_bound_to_the_repeated_control(self):
        raw = deepcopy(self.raw)
        del raw["resume"]
        with self.assertRaises(ValueError):
            replay(raw)
        for key, value in (("reason", "new_run"), ("repeated_label", "36-reuse"), ("completed_submissions", 37),
                           ("discarded_worker_reports", 0), ("discarded_worker_reports", True),
                           ("gap_seconds", self.raw["resume"]["gap_seconds"] + 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(dict(self.raw, resume=dict(self.raw["resume"], **{key: value})))

    def test_resealed_plan_cannot_hide_the_source_of_the_parallel_estimate(self):
        raw = deepcopy(self.raw)
        plan = raw["records"][9]["plan"]
        history = plan["history"]
        batch, = [item for item in history["coverage"] if item.get("whole_batch")]
        del batch["whole_batch"], history["seal"]
        history["seal"] = _digest(plan)
        with self.assertRaisesRegex(ValueError, "Unexpected plan"):
            replay(raw)

    def test_reject_cross_arm_evidence_changed_plans_timing_and_quality(self):
        records = self.raw["records"]
        for path, value in (
            (("records", 9, "input_digest"), records[8]["output_digest"]),
            (("records", 11, "input_digest"), records[9]["output_digest"]),
            (("records", 17, "input_digest"), records[14]["output_digest"]),
            (("records", 15, "plan", "history", "forecast", "seconds"), .5),
            (("records", 37, "seeds", 0), 53618),
            (("records", 38, "wall_s"), .1),
            (("quality", "53628", 0, "quality_ok"), False),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                raw = deepcopy(self.raw)
                obj = raw
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                replay(raw)
