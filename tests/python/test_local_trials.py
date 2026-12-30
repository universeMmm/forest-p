"""Contract, CLI and accounting of single-device probes inside the launcher."""
from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import unittest

from benchmarks import compare_local_trials as comparison
from forest_p import _device_selection as devices
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank
from forest_p.training import TrainingJob
if __package__:
    from . import test_transformer_history_cli as cli
else:
    import test_transformer_history_cli as cli


class LocalCLI(unittest.TestCase):
    setUp = cli.TransformerHistoryCliTests.setUp
    invoke = cli.TransformerHistoryCliTests.invoke
    launch = cli.TransformerHistoryCliTests.launch

    def test_trial_changes_are_explicit(self):
        self.invoke("--cluster", "--inline-single")
        self.assertNotIn("local_single_trials", self.cli.AutoDevices.call_args.kwargs)
        self.invoke("--cluster", "--max-candidates", "2", "--local-single-trials",
                    "--probe-budget-seconds", "0")
        p = self.cli.AutoDevices.call_args.kwargs
        self.assertTrue(p["inline_single"] and p["local_single_trials"])
        self.assertEqual((p["max_candidates"], p["probe_budget_seconds"]), (2, 0.))

    def test_cluster_and_valid_limit_required(self):
        for flags in (("--local-single-trials",), ("--max-candidates", "2"),
                      ("--cluster", "--max-candidates", "1")):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*flags)
        self.cli.launch.assert_not_called()


class TrialContract(unittest.TestCase):
    def setUp(self):
        self.job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=192, batch_size=7)
        self.base = AutoDevices(self.job.probe, 192, "a", inline_single=True)
        self.local = replace(self.base, local_single_trials=True)
        self.pool = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "mps"),
                                             ClusterRank(1, 1, 0, "A", "cpu")))

    def test_standard_bound_job_and_single_host(self):
        for bad in (dict(inline_single=False), dict(probe=self.fail), dict(steps=200),
                    dict(probe=None, fixed_devices=("cpu",)), dict(local_single_trials=1)):
            with self.subTest(values=bad), self.assertRaisesRegex(ValueError, "local_single_trials"):
                replace(self.local, **bad)
        with self.assertRaisesRegex(ValueError, "single host"):
            devices.select(replace(self.pool, num_nodes=2), self.local, None, self.fail, self.fail, ())

    def test_default_keeps_combinations_and_separate_contract(self):
        self.assertNotIn("local_single_trials", self.base.contract())
        self.assertTrue(self.local.contract()["local_single_trials"])
        self.assertIn((0, 1), devices._shortlist(self.pool, self.base)[0])
        self.assertEqual(devices._shortlist(self.pool, self.local), ([(0,), (1,)], (0,), 1))
        primary = replace(self.local, accelerator_primary=True)
        self.assertEqual(devices._shortlist(self.pool, primary), ([(0,)], (0,), 2))
        only = devices.select(self.pool, primary, None, self.fail, self.fail, (), preview=True)
        self.assertEqual((only["source"], only["plan"]["probe_steps"]), ("only_device", 0))

    def test_budget_and_short_job_limits_still_apply(self):
        self.assertIsNone(devices._probe_plan(self.local, 2)["skip_reason"])
        for params, reason in ((dict(probe_budget_seconds=0), "seconds_budget_exceeded"),
                               (dict(expected_steps=8), "probe_budget_exceeded"),
                               (dict(expected_steps=128), "insufficient_amortization")):
            self.assertEqual(devices._probe_plan(replace(self.local, **params), 2)["skip_reason"], reason)


class LocalAccounting(unittest.TestCase):
    def test_probe_winner_is_derived_from_observed_clocks(self):
        probes = [dict(step_seconds=[.5, .25, .25, .5], ranks=[i], wall_seconds=2.5,
                       modeled_seconds=2., elapsed_before_seconds=i*3., execution="inline") for i in range(2)]
        probes[0]["step_seconds"][-2:] = [.5, .5]
        costs = [dict(ranks=[0], training_seconds=5., setup_seconds=.25, projected_seconds=5.25),
                 dict(ranks=[1], training_seconds=2.75, setup_seconds=.5, projected_seconds=3.25)]
        m = dict(probe_timing=probes, trial_plan={"local_single_trials": True},
                 selection_explanation=dict(candidates=costs, selected_ranks=[1], selection_seconds=6.))
        comparison._verify_trial(m, 10)
        for change in (lambda a: a["probe_timing"][0].update(execution="spawn"),
                       lambda a: a["probe_timing"][0].update(wall_seconds=1.),
                       lambda a: a["probe_timing"][0].update(elapsed_before_seconds=1.),
                       lambda a: a["selection_explanation"].update(selected_ranks=[0]),
                       lambda a: a["selection_explanation"].update(selection_seconds=4.),
                       lambda a: a["selection_explanation"]["candidates"][1].update(projected_seconds=3.)):
            altered = deepcopy(m)
            change(altered)
            with self.assertRaises(ValueError):
                comparison._verify_trial(altered, 10)

    def test_independent_controls_required_for_history(self):
        def controls(accel, cpu):
            return dict(zero=dict(stored=dict(elapsed_s=accel)), manual=dict(stored=dict(elapsed_s=cpu)))
        earlier = [controls(3., 1.), controls(3.5, 1.1), controls(3., 1.)]
        decision = dict(source="history", selected_ranks=[1], reason="historical_gain",
                        candidates=[dict(ranks=[0], projected_seconds=3.), dict(ranks=[1], projected_seconds=1.)])
        row = dict(metrics=dict(selection_explanation=decision), stored=dict(predicted_s=1.))
        comparison._check_history(row, earlier)
        with self.assertRaises(ValueError):
            comparison._check_history(row, [controls(1.02, 1.)]*3)
        decision.update(source="budget", selected_ranks=[0], candidates=[])
        comparison._check_history(row, [controls(1.02, 1.)]*3)
        with self.assertRaises(ValueError):
            comparison._check_history(row, earlier)

    def test_schedule_is_interleaved_and_balanced(self):
        cases = list(comparison._schedule())
        self.assertEqual(len({c[2] for c in cases}), 10)
        self.assertEqual([c[1] for c in cases], [192, 512] * 5)
        self.assertEqual(sum(len(c[3]) for c in cases), 56)
        for first, second in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(first[3], second[3][::-1])
