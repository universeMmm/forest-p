"""Exercise the fallback protocol without a model, CPU workers or device probes."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import benchmarks
from benchmarks import run_qwen_fallbacks as study, run_qwen_history


class AdaptiveDispatchTests(unittest.TestCase):
    def setUp(self):
        self.fixed = study.assignments("mps", [1, 2])

    def dispatch(self, store, selected, suggested):
        store.plan.return_value = dict(selected=selected, history=dict(fallback=dict(suggested=suggested)))
        record = dict(fallback=None, rejected_s=0.)
        callback = Mock()
        result = study.adaptive(store, record, "jobs", self.fixed, callback, iter([1., 3.]).__next__)
        store.plan.assert_called_once_with("jobs", inspect_batches=[self.fixed["pair"]],
                                          fallbacks={k: self.fixed[k] for k in ("primary", "pair")})
        self.assertEqual(record["plan_s"], 1.)
        return result, record, callback

    def test_measured_plan_first_then_approved_assignments_then_fixed_serial(self):
        for selected, suggestion, method, reason in (
            ("single", "pair", "execute", None),
            (None, "primary", "execute_fallback", "suggested_primary"),
            (None, "pair", "execute_fallback", "suggested_pair"),
            (None, None, "run", "no_estimate"),
        ):
            with self.subTest(selected=selected, suggestion=suggestion):
                store = Mock()
                result, record, callback = self.dispatch(store, selected, suggestion)
                self.assertIs(result, getattr(store, method).return_value)
                self.assertEqual([c[0] for c in store.method_calls], ["plan", method])
                self.assertEqual(record["fallback"], reason)
                self.assertEqual(record["rejected_s"], 0.)
                if method == "run":
                    store.run.assert_called_once_with(self.fixed["primary"], callback, explain=True)

    def test_rejected_before_launch_charges_time_and_submits_only_one_serial_pair(self):
        for selected, method in (("single", "execute"), (None, "execute_fallback")):
            for change in study.CHANGED:
                with self.subTest(method=method, change=change):
                    store = Mock()
                    getattr(store, method).side_effect = ValueError(change)
                    result, record, callback = self.dispatch(store, selected, "pair")
                    self.assertIs(result, store.run.return_value)
                    self.assertEqual([c[0] for c in store.method_calls], ["plan", method, "run"])
                    store.run.assert_called_once_with(self.fixed["primary"], callback, explain=True)
                    self.assertEqual((record["fallback"], record["rejected_s"]), (change, 2.))
                    callback.assert_not_called()

    def test_no_resubmission_after_callback_even_if_error_matches_a_prelaunch_change(self):
        def late_failure(plan, run):
            run("first", ("mps",), 1)
            raise ValueError("CPU load changed to busy. Plan again.")

        for selected, method in (("single", "execute"), (None, "execute_fallback")):
            store = Mock()
            getattr(store, method).side_effect = late_failure
            with self.assertRaisesRegex(ValueError, "CPU load changed"):
                self.dispatch(store, selected, "pair")
            self.assertEqual([c[0] for c in store.method_calls], ["plan", method])

    def test_unapproved_suggestion_and_unexpected_errors_stop_the_submission(self):
        store = Mock()
        with self.assertRaisesRegex(ValueError, "Unexpected fallback"):
            self.dispatch(store, None, "other")
        store.execute_fallback.assert_not_called()
        store.execute_fallback.side_effect = ValueError("Expired history")
        with self.assertRaisesRegex(ValueError, "Expired history"):
            self.dispatch(store, None, "pair")
        store.run.assert_not_called()


class FallbackStudyTests(unittest.TestCase):
    def test_balanced_positions_neighbours_and_reversed_order_within_each_condition(self):
        seeds, pressure, orders = zip(*study.GROUPS)
        self.assertEqual([n for pair in seeds for n in pair], list(range(52901, 52909)))
        self.assertEqual(pressure, (False, True, True, False))
        arms = {"adaptive", "conservative", "parallel", "control"}
        for row in (*orders, *zip(*orders, strict=True)):
            self.assertEqual(set(row), arms)
        self.assertEqual(orders[0], orders[3][::-1])
        self.assertEqual(orders[1], orders[2][::-1])
        self.assertCountEqual([p for row in orders for p in zip(row, row[1:])], permutations(arms, 2))

    def simulate(self, fail_at=None):
        self.saved = []
        self.jobs = []
        self.now = 0.
        self.active = False
        self.plans = []

        @contextmanager
        def pressure(workers):
            self.assertFalse(self.active)
            self.active = True
            self.now += 10.  # Starting and joining workers must stay outside wall_s.
            snapshots = iter(dict(workers=workers, elapsed_s=i * 3., cpu_s=i * 8.,
                                  completed=[i] * workers, expired=False) for i in (1, 2))
            try:
                yield SimpleNamespace(snapshot=snapshots.__next__)
            finally:
                self.now += 10.
                self.active = False

        def launch(args, folder, number, role, label, start, *, steps):
            pending = self.saved[-1]
            self.assertFalse(pending["complete"])
            self.assertEqual(pending["records"][-1]["launch_label"], label)
            self.assertIsNone(pending["records"][-1]["execution"])
            self.jobs.append((label, number, role, steps, self.active))
            self.now += 1.
            return dict(seed=number, start_s=self.now - start - 1., end_s=self.now - start)

        def history(directory, *args, **kwargs):
            self.assertEqual(kwargs, dict(cpu_resources=("cpu",), separate_cpu_load=True))

            def plan(jobs, inspect_batches, fallbacks=None):
                self.plans.append((directory.name, fallbacks is not None))
                self.now += .25
                return dict(selected=None, history=dict(fallback=dict(suggested="pair")))

            def submit(fixed, callback, explain):
                tasks = [dict(attempts=[dict(result=callback(task, group, 1))]) for task, group in fixed.items()]
                load = dict(before=dict(status="clear"), after=dict(status="clear"))
                return dict(tasks=tasks, history=dict(status="recorded", cpu_load=load),
                            quality_ok=len(self.jobs) != fail_at, failed_attempts=0, selected="assigned")

            pair = study.assignments("mps", [1, 2])["pair"]
            return SimpleNamespace(directory=directory, plan=plan, run=submit,
                                   execute_fallback=lambda plan, run: submit(pair, run, True))

        def compare(left, right):
            self.assertEqual(left["seed"], right["seed"])
            return dict(quality_ok=True)

        args = SimpleNamespace(workers=6, accelerator="mps", output=Path("output"),
                               cpu_threads=4, model_dir=None, corpus=None)
        with patch.multiple(study, ExperimentHistory=history, cpu_competition=pressure, launch=launch,
                            os=SimpleNamespace(cpu_count=lambda: 10), time=SimpleNamespace(perf_counter=lambda: self.now),
                            model_digest=lambda _: "digest", prepare=lambda *_: {}, read_report=lambda *_: {},
                            phase_seconds=lambda *_: None, eligible=lambda *_: True,
                            write_json_atomic=lambda path, data, **kw: self.saved.append(deepcopy(data))), \
                patch.object(run_qwen_history, "compare_runs", side_effect=compare), redirect_stdout(StringIO()):
            return study.measure(args)

    def test_comparison_uses_the_module_imported_by_the_study(self):
        # Archive replay tests can reimport this submodule under an isolated
        # sys.modules. Python 3.10 resolves dotted patches via the package.
        stale = SimpleNamespace(compare_runs=Mock(side_effect=AssertionError))
        with patch.object(benchmarks, "run_qwen_history", stale):
            self.assertTrue(self.simulate()["complete"])
        stale.compare_runs.assert_not_called()

    def test_full_queue_preserves_controls_pressure_windows_and_exact_launch_budgets(self):
        data = self.simulate()
        self.assertEqual(data, self.saved[-1])
        self.assertTrue(data["complete"])
        self.assertEqual(data["errors"], [])
        self.assertEqual(len(data["records"]), 16)
        self.assertCountEqual(self.plans, [("adaptive", True), ("conservative", False)] * 4)
        self.assertEqual([len(checks) for checks in data["quality"].values()], [12] * 4)
        expected = []
        for i, record in enumerate(data["records"]):
            seeds, pressure, order = study.GROUPS[i // 4]
            arm = order[i % 4]
            self.assertEqual(record["directory"], arm)
            self.assertEqual("pressure" in record, pressure)
            self.assertEqual(record["wall_s"], 2.25 if arm in ("adaptive", "conservative") else 2.)
            label = f"{i:02d}-" + ("auto" if arm in ("adaptive", "conservative") else arm)
            role = "cpu" if arm in ("parallel", "adaptive") else "accelerator"
            expected.extend([(label, seeds[0], role, 16, pressure), (label, seeds[1], "accelerator", 32, pressure)])
        self.assertEqual(self.jobs, expected)
        self.assertFalse(self.active)

    def test_quality_failure_releases_workers_and_persists_incomplete_queue_without_retries(self):
        with self.assertRaisesRegex(ValueError, "Failed training or quality target"):
            self.simulate(fail_at=10)
        self.assertFalse(self.active)
        self.assertEqual(len(self.jobs), 10)
        last = self.saved[-1]
        self.assertFalse(last["complete"])
        self.assertEqual(last["errors"], ["ValueError"])
        self.assertEqual(len(last["records"]), 5)
        self.assertEqual(set(last["records"][-1]["pressure"]), {"start", "end"})
