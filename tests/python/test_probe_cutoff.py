"""Check local challenge configuration and replay worker clocks without PyTorch."""

from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
import json
import math
import unittest

from forest_p import _challenge_cutoff as cutoff
from forest_p._cluster_membership import _check_selection
from forest_p._device_selection import AutoDevices
from forest_p.training import TrainingJob

if __package__:
    from . import test_transformer_history_cli as fixture
else:
    import test_transformer_history_cli as fixture


class ProbeCutoffTests(unittest.TestCase):
    def setUp(self):
        job = TrainingJob(self.fail, self.fail, self.fail, self.fail, steps=256, batch_size=7)
        self.policy = AutoDevices(job.probe, job.steps, "clock", local_single_trials=True, inline_single=True,
                                  local_trial_order="challenge", selection_target_seconds=10.)
        self.state = cutoff.context(dict(target={}), start=80.)

    def test_modes_are_opt_in_and_require_a_local_challenge(self):
        self.assertEqual(self.policy.challenge_cutoff, "off")
        self.assertNotIn("challenge_cutoff", self.policy.contract())
        for value in (None, True, False, 1, [], "", "auto", "Bound", "elapsed "):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "challenge_cutoff"):
                replace(self.policy, challenge_cutoff=value)
        for mode in ("elapsed", "bound"):
            for order in ("registered", "cpu_first"):
                with self.subTest(mode=mode, order=order), self.assertRaisesRegex(ValueError, "challenge_cutoff"):
                    replace(self.policy, challenge_cutoff=mode, local_trial_order=order)
            active = replace(self.policy, challenge_cutoff=mode)
            self.assertEqual(active.contract()["challenge_cutoff"], mode)
            with self.assertRaisesRegex(ValueError, "disagree"):
                _check_selection([dict(selection_v1=p.contract()) for p in (active, self.policy)])

    def test_deadline_and_target_take_priority_over_worker_and_projection(self):
        plan = dict(target=dict(startup_seconds=1.), local_budget=dict(candidates=[dict(worker_floor_seconds=1.5)]))
        state = cutoff.context(plan, start=80.)
        # At t=2, startup plus elapsed and shared root cost totals 3.5.
        # The independent worker and projection limits are 5.0 and 5.5.
        for cap, goal, expected in (
                (2., 3.5, "seconds_budget_exhausted"),
                (math.nextafter(2., math.inf), 3.5, "challenge_target_exhausted"),
                (None, 4.5, "challenge_worker_over_target"),
                (None, 5., "challenge_projection_over_target"),
                (None, 5.5 - 1.e-8, "challenge_projection_over_target"),
                (None, math.nextafter(5.5, 0.), "continue"),
                (None, 5.5, "continue")):
            with self.subTest(cap=cap, goal=goal):
                policy = replace(self.policy, challenge_cutoff="bound", probe_budget_seconds=cap,
                                 selection_target_seconds=goal, root_costs_seconds=(.5,))
                check = cutoff.assess(policy, state, [2.], 2.)
                self.assertEqual(check["decision"], expected)
                self.assertEqual(check["estimated_min_seconds"], 5.5)
                self.assertEqual(check["elapsed_seconds"], 2.)

    def test_worker_floor_accepts_exact_equality_without_projection_tolerance(self):
        state = dict(self.state, worker_floor=1.)
        for limit, reason in ((3., "continue"), (math.nextafter(3., 0.), "challenge_worker_over_target")):
            policy = replace(self.policy, challenge_cutoff="elapsed", selection_target_seconds=limit)
            check = cutoff.assess(policy, state, [2.], 2.)
            self.assertEqual(check["decision"], reason)
            self.assertEqual(check["training_floor_seconds"], 0.)
            self.assertEqual(check["estimated_min_seconds"], 3.)

    def decode(self, payload, *, first=.25, last=1.25, **options):
        policy = replace(self.policy, challenge_cutoff="elapsed", **options)
        return cutoff.decode(policy, self.state, payload, first, last)

    def test_record_requires_only_window_totals_and_check_times(self):
        record = dict(windows=[.25] * 4, times=[.5, .75, 1.])
        for payload in (None, [], {}, {"windows": []}, {"times": []}, dict(record, decision="continue"),
                        dict(record, windows=tuple(record["windows"])), dict(record, times=tuple(record["times"])),
                        dict(windows=[], times=[]), dict(windows=[.25], times=[]),
                        dict(record, windows=[.25] * 5), dict(record, times=[.5, .75]),
                        dict(record, times=[.5, .75, 1., 1.25])):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.decode(payload)
        # Grouped probes send one total per synchronized window.
        with self.assertRaises(ValueError):
            self.decode(dict(windows=[.1] * 7, times=[.4, .5, .6, .7, .8, .9]),
                        repeats=6, probe_window_steps=2)

    def test_nonpositive_nonfinite_or_non_numeric_worker_values_are_rejected(self):
        for value in (False, True, None, "0.25", 0., -.25, math.nan, -math.inf, math.inf, 1e20):
            with self.subTest(window=value), self.assertRaisesRegex(ValueError, "challenge windows"):
                self.decode(dict(windows=[.25, .25, .25, value], times=[.5, .75, 1.]))
            with self.subTest(timestamp=value), self.assertRaisesRegex(ValueError, "challenge clock"):
                self.decode(dict(windows=[.25] * 4, times=[.5, .75, value]))

    def test_every_elapsed_interval_must_fit_between_admission_and_return(self):
        for times in ([.24, .75, 1.], [.49, .75, 1.], [.5, .4, 1.], [.5, .5, 1.],
                      [.5, .74, 1.], [.5, .75, 1.26]):
            with self.subTest(times=times), self.assertRaisesRegex(ValueError, "challenge clock"):
                self.decode(dict(windows=[.25] * 4, times=times))
        record = dict(windows=[.25] * 4, times=[.5, .75, 1.])
        with self.assertRaisesRegex(ValueError, "final challenge window"):
            self.decode(record, last=1.25 - 2e-8)
        # Consecutive subtractions of large monotonic readings can differ
        # by a few nanoseconds. Permit that noise at either endpoint.
        durations, info = self.decode(record, first=.25 + 5e-9, last=1.25 - 5e-9)
        self.assertEqual(durations, record["windows"])
        self.assertIsNone(info["reason"])

    def test_replay_rejects_both_an_early_return_and_work_after_the_first_stop(self):
        for size in (1, 3, 4):
            payload = dict(windows=[.25] * size, times=[.5, .75, 1.][:size])
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "stopping boundary"):
                self.decode(payload, probe_budget_seconds=.75)
        valid = dict(windows=[.25, .25], times=[.5, .75])
        _, info = self.decode(valid, probe_budget_seconds=.75, last=.75)
        self.assertEqual(info["reason"], "seconds_budget_exhausted")
        self.assertEqual([row["decision"] for row in info["checks"]], ["continue", info["reason"]])


class ProbeCutoffCLI(unittest.TestCase):
    setUp = fixture.TransformerHistoryCliTests.setUp
    invoke = fixture.TransformerHistoryCliTests.invoke
    launch = fixture.TransformerHistoryCliTests.launch

    def test_invalid_scope_is_rejected_before_job_construction(self):
        for options in (("--challenge-cutoff", "elapsed"), ("--cluster", "--challenge-cutoff", "invalid"),
                        ("--cluster", "--local-single-trials", "--local-trial-order", "cpu_first",
                         "--selection-target-seconds", "2", "--challenge-cutoff", "bound")):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*options)
        self.cli.TrainingJob.assert_not_called()
        self.cli.launch.assert_not_called()

    def test_disabled_default_and_enabled_reports_are_distinct(self):
        base = ("--cluster", "--local-single-trials", "--local-trial-order", "challenge",
                "--selection-target-seconds", "2")
        baseline = json.loads(self.invoke(*base))
        self.assertNotIn("challenge_cutoff", self.cli.AutoDevices.call_args.kwargs)
        self.assertNotIn("partial_probe", baseline)
        self.assertNotIn("probe_cutoff", baseline)
        for mode in ("elapsed", "bound"):
            plan = dict(probe_cutoff=dict(mode=mode, completed_steps=1), partial_probe=dict(step_seconds=[.5]))
            self.selection = dict(source="budget", plan=plan)
            output = json.loads(self.invoke(*base, "--challenge-cutoff", mode))
            self.assertEqual(self.cli.AutoDevices.call_args.kwargs["challenge_cutoff"], mode)
            for key, value in plan.items():
                self.assertEqual(output[key], value)
