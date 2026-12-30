"""Local selection deadlines and device reserves with a deterministic clock."""

from dataclasses import replace
from importlib.util import find_spec
import math
import unittest
from unittest.mock import patch

from forest_p import _device_selection as devices
from forest_p import _selection_history as history
from forest_p._selection_explanation import completed

if __package__:
    from . import test_trial_order as fixture
else:
    import test_trial_order as fixture


SQLITE = unittest.skipUnless(find_spec("sqlite3"), "requires SQLite history")
RESERVES = (("mps", .20), ("cpu", .02))


class LocalBudgetTests(unittest.TestCase):
    def setUp(self):
        fixture.TrialOrderTests.setUp(self)
        self.policy = replace(self.policy, local_trial_order="cpu_first", cache_dir=None)

    choose = fixture.TrialOrderTests.choose

    def timed(self, expected, *, samples=(), **settings):
        """Start selection at t=10 and charge each requested CPU load observation."""
        select = devices.select
        phases = []
        offset = 10.

        def shifted(*args, **kwargs):
            clock = devices.time.perf_counter
            with patch.object(devices.time, "perf_counter", lambda: offset + clock()):
                return select(*args, **kwargs)

        def observe(pool, scope, wait, phase):
            nonlocal offset
            seconds, status = samples[len(phases)]
            phases.append(phase)
            offset += seconds
            return dict(status=status, hosts=[dict(status=status)])

        with patch.object(devices, "select", shifted), patch.object(devices, "observe_load", observe):
            result = self.choose(expected, check_cpu_load=bool(samples), **settings)
        self.assertEqual(phases, ["start"] + ["after_probe"] * (len(samples) - 1) if samples else [])
        return result

    def test_target_clock_requires_a_finite_elapsed_interval(self):
        self.assertIsNone(self.policy.target_start_time)
        with self.assertRaises(ValueError):
            replace(self.policy, target_start_time=0.)
        for invalid in (True, "0", math.nan, math.inf, -math.inf):
            with self.subTest(start=invalid), self.assertRaises(ValueError):
                replace(self.policy, selection_target_seconds=2., target_start_time=invalid)
        with self.assertRaises(ValueError):
            self.timed([], target_start_time=10.001, selection_target_seconds=2.)
        start = self.timed(["cpu"], target_start_time=10., selection_target_seconds=2.)
        self.assertEqual(start["plan"]["target"]["startup_seconds"], 0.)

    def test_startup_counts_once_towards_target_and_never_against_probe_budget(self):
        opts = dict(target_start_time=9.5, root_costs_seconds=(.1,))
        result = self.timed(["cpu"], probe_budget_seconds=.1, selection_target_seconds=2.2, **opts)
        self.assertEqual(result["source"], "target")
        target = result["plan"]["target"]
        self.assertAlmostEqual(target["startup_seconds"], .5)
        check, = target["checks"]
        self.assertAlmostEqual(check["elapsed_seconds"], .02)
        self.assertAlmostEqual(check["estimated_seconds"], .5 + .02 + 1.54 + .1)
        self.assertAlmostEqual(result["calibration_seconds"], .02)
        observed = completed(result["explanation"], 1.6, None, 512)["target"]
        self.assertAlmostEqual(observed["actual_seconds"], .5 + .02 + 1.6 + .1)
        self.assertFalse(observed["within_target"])
        late = self.timed(["cpu", "mps"], selection_target_seconds=2., **opts)
        self.assertEqual(late["source"], "measured")
        self.assertEqual(late["plan"]["target"]["checks"][0]["decision"], "continue")

    def test_local_budget_configuration(self):
        self.assertFalse(self.policy.local_budget_history)
        self.assertEqual(self.policy.local_probe_reserves, ())
        general = dict(local_single_trials=False, local_trial_order="registered")
        for opts in (dict(local_budget_history=True),
                     dict(local_budget_history=1, guard_probe_budget=True),
                     dict(local_budget_history=True, guard_probe_budget=True, **general),
                     dict(local_budget_history=True, selection_target_seconds=2., history_dir=None),
                     dict(local_probe_reserves=RESERVES),
                     dict(local_probe_reserves=RESERVES, guard_probe_budget=True, **general)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                replace(self.policy, **opts)
        reserve = replace(self.policy, guard_probe_budget=True, local_probe_reserves=RESERVES + (("cuda:3", 1.),))
        for items in (None, list(RESERVES), ("mps", .1), (("cpu",),), RESERVES * 2,
                      (("cuda", 1.),), (("cuda:-1", 1.),), (("cuda:01", .1),), (("gpu", .2),)):
            with self.subTest(items=items), self.assertRaises(ValueError):
                replace(reserve, local_probe_reserves=items)
        for bad in (True, 0., -1., "1", math.nan, math.inf):
            with self.subTest(seconds=bad), self.assertRaises(ValueError):
                replace(reserve, local_probe_reserves=(("mps", bad),))

    def test_reserve_entire_comparison_before_running_a_single_candidate(self):
        opts = dict(guard_probe_budget=True, local_probe_reserves=RESERVES, probe_budget_seconds=.21)
        for extra in ({}, dict(max_probe_fraction=None, selection_target_seconds=2.)):
            with self.subTest(extra=extra):
                row = self.choose(**opts, **extra)
                self.assertEqual((row["source"], row["selected_ranks"]), ("budget", [0]))
                self.assertEqual(row["reason"], "estimated_probe_over_budget")
                guard = row["plan"]["budget_guard"]
                self.assertEqual(guard["method"], "local_candidates")
                check, = guard["checks"]
                self.assertAlmostEqual(check["estimated_seconds"], .22)
                self.assertEqual(check["decision"], "estimated_over_budget")
        opts.update(probe_budget_seconds=.22)
        exact = self.choose(["cpu", "mps"], **opts)
        self.assertEqual(exact["source"], "measured")
        self.assertAlmostEqual(exact["plan"]["overrun_seconds"], 0.)

    def test_reserve_next_candidate_only_when_allowed_to_stop_at_target(self):
        opts = dict(guard_probe_budget=True, local_probe_reserves=RESERVES, probe_budget_seconds=.05)
        early = self.choose(["cpu"], selection_target_seconds=2., **opts)
        self.assertEqual((early["source"], early["selected_ranks"]), ("target", [1]))
        first, = early["plan"]["budget_guard"]["checks"]
        self.assertAlmostEqual(first["estimated_seconds"], .02)
        missed = self.choose(["cpu"], selection_target_seconds=1., **opts)
        self.assertEqual((missed["source"], missed["selected_ranks"]), ("budget", [0]))
        self.assertEqual(missed["candidates"], [])
        checks = missed["plan"]["budget_guard"]["checks"]
        self.assertEqual([c["decision"] for c in checks], ["run", "estimated_over_budget"])
        self.assertAlmostEqual(checks[-1]["estimated_seconds"], .2)
        expensive = self.choose(local_trial_order="registered", selection_target_seconds=10., **opts)
        self.assertEqual(expensive["source"], "budget")

    def test_missing_reserves_fall_back_to_fastest_completed_cost(self):
        row = self.choose(["cpu"], guard_probe_budget=True, probe_budget_seconds=.03,
                          local_probe_reserves=(("cpu", .01), ("cuda:0", 5.)))
        self.assertEqual(row["source"], "budget")
        first, second = row["plan"]["budget_guard"]["checks"]
        self.assertAlmostEqual(first["estimated_seconds"], .01)
        self.assertAlmostEqual(second["estimated_seconds"], .02)
        self.assertEqual(second["decision"], "estimated_over_budget")

    def test_manual_and_zero_budget_do_not_consume_reserves(self):
        opts = dict(local_probe_reserves=RESERVES, guard_probe_budget=True, selection_target_seconds=2.,
                    probe_budget_seconds=0., local_budget_history=True)
        manual = self.choose(fixed_devices=("cpu",), **opts)
        self.assertEqual((manual["source"], manual["selected_ranks"]), ("manual", [1]))
        zero = self.choose(**opts)
        self.assertEqual((zero["source"], zero["reason"]), ("budget", "seconds_budget_exceeded"))
        for result in (manual, zero):
            self.assertFalse(result["plan"]["target"]["checks"])
            self.assertFalse(result["plan"].get("budget_guard", {}).get("checks"))

    def test_cpu_load_recheck_is_charged_before_acceptance(self):
        samples = ((.04, "clear"), (.05, "clear"))
        row = self.timed(["cpu"], samples=samples, selection_target_seconds=1.7)
        self.assertEqual(row["source"], "target")
        check, = row["plan"]["target"]["checks"]
        self.assertAlmostEqual(check["elapsed_seconds"], .11)
        self.assertAlmostEqual(check["estimated_seconds"], 1.65)
        busy = self.timed(["cpu"], samples=(samples[0], (.05, "busy")), selection_target_seconds=1.7)
        self.assertEqual((busy["source"], busy["selected_ranks"]), ("load", [0]))
        self.assertNotIn("history_key", busy)
        self.assertFalse(busy["explanation"]["target"]["accepted"])

    def test_cpu_load_recheck_is_repeated_only_after_a_new_probe(self):
        # Before the recheck the estimate is 1.60 s, then it becomes 1.65 s.
        samples = ((.04, "clear"), (.05, "clear"))
        row = self.timed(["cpu", "mps"], samples=samples + ((.03, "clear"),), selection_target_seconds=1.63)
        self.assertEqual(row["source"], "measured")
        self.assertAlmostEqual(row["calibration_seconds"], .34)
        check, = row["plan"]["target"]["checks"]
        self.assertEqual(check["decision"], "continue")
        self.assertAlmostEqual(check["estimated_seconds"], 1.65)
        reserved = self.timed(["cpu"], samples=samples, selection_target_seconds=1.63, guard_probe_budget=True,
                              local_probe_reserves=RESERVES, probe_budget_seconds=.25)
        self.assertEqual(reserved["reason"], "estimated_probe_over_budget")
        expired = self.timed(["cpu"], samples=samples, selection_target_seconds=1.7, probe_budget_seconds=.1)
        self.assertEqual(expired["source"], "budget")
        self.assertEqual(expired["plan"]["target"]["checks"][0]["decision"], "over_budget")
        self.assertAlmostEqual(expired["plan"]["overrun_seconds"], .01)

    def record(self, decision, elapsed, *, error=None):
        receipt = devices.record_result(self.policy, decision, 0., error, finished=elapsed)
        self.assertEqual(receipt["status"], "recorded")
        self.assertEqual(receipt["full_calibration"], decision["source"] == "measured" and error is None)

    @SQLITE
    def test_full_trial_history_cannot_price_out_a_reserved_target_attempt(self):
        opts = dict(guard_probe_budget=True, probe_budget_seconds=.05, selection_target_seconds=2.)
        for count in (1, 2):
            # One launch informs the guard. Two also inform cost and payback.
            self.record(self.choose(["cpu", "mps"]), 1.54)
            for extra in (dict(local_probe_reserves=RESERVES), dict(local_budget_history=True)):
                with self.subTest(runs=count, settings=extra):
                    row = self.timed(["cpu"], target_start_time=9.9, **opts, **extra)
                    self.assertEqual(row["source"], "target")
                    self.assertAlmostEqual(row["plan"]["target"]["startup_seconds"], .1)
                    self.assertEqual(row["plan"]["local_budget"]["scope"], "next")
            explicit = self.choose(probe_cost_seconds=.10, local_probe_reserves=RESERVES, **opts)
            self.assertEqual(explicit["reason"], "seconds_budget_exceeded")

    @SQLITE
    def test_probe_reserve_covers_dispersion_and_new_slowdowns(self):
        opts = dict(local_budget_history=True, guard_probe_budget=True)
        for cost in (.32, .22, .26, .4):
            trial = self.choose(["cpu", "mps"], mps=(cost + .005, cost, fixture.MPS[2]))
            self.record(trial, 1.54)
            if cost in (.26, .4):
                # First use median .26 + MAD .04, then the latest .40.
                row = self.choose(preview=True, **opts)
                cpu, mps = row["plan"]["local_budget"]["candidates"]
                estimate = .30 if cost == .26 else .40
                self.assertAlmostEqual(cpu["reserve_seconds"], .016)
                self.assertAlmostEqual(mps["reserve_seconds"], estimate)
                first, = row["plan"]["budget_guard"]["checks"]
                self.assertAlmostEqual(first["estimated_seconds"], .016 + estimate)

    @SQLITE
    def test_one_full_measurement_can_price_probes_but_cannot_set_a_worker_floor(self):
        seed = self.choose(["cpu", "mps"])
        self.record(seed, 2.4)
        options = dict(guard_probe_budget=True, local_budget_history=True,
                       local_probe_reserves=(("cpu", .03), ("mps", .10)))
        # The full historical comparison would cost more than this budget.
        # Pricing only the next device still allows a cheap attempt.
        early = self.choose(["cpu"], selection_target_seconds=2., probe_budget_seconds=.05, **options)
        self.assertEqual(early["source"], "target")
        self.assertEqual(early["history_key"], seed["history_key"])
        cpu, mps = early["plan"]["local_budget"]["candidates"]
        self.assertEqual((cpu["ranks"], mps["ranks"]), ([1], [0]))
        self.assertEqual((cpu["worker_samples"], cpu["worker_floor_seconds"]), (1, 0.))
        for row, cost, reserve in ((cpu, .016, .03), (mps, .195, .195)):
            self.assertEqual(row["probe_samples"], 1)
            self.assertAlmostEqual(row["probe_seconds"], cost)
            self.assertAlmostEqual(row["reserve_seconds"], reserve)
        for preview in (True, False):
            result = self.choose(preview=preview, probe_budget_seconds=.22, **options)
            self.assertEqual(result["source"], "budget")
            first, = result["plan"]["budget_guard"]["checks"]
            self.assertAlmostEqual(first["estimated_seconds"], .225)

    @SQLITE
    def test_measured_and_target_times_combine_but_only_measured_can_vote(self):
        root = dict(root_costs_seconds=(.2,))
        seed = self.choose(["cpu", "mps"], **root)
        self.record(seed, 1.7)
        early = self.choose(["cpu"], selection_target_seconds=2., **root)
        self.record(early, 2.)
        result = self.timed(["cpu", "mps"], selection_target_seconds=2.1, local_budget_history=True,
                            target_start_time=9.9, **root)
        self.assertEqual(result["source"], "measured")
        check, = result["plan"]["target"]["checks"]
        self.assertEqual(check["decision"], "continue")
        self.assertAlmostEqual(check["worker_floor_seconds"], 2.)
        self.assertAlmostEqual(check["estimated_seconds"], .1 + .02 + 2. + .2)
        votes = result["history"]["observations"]
        self.assertEqual([(r["ranks"], r["runs"]) for r in votes if r["runs"]], [([1], 1)])
        self.assertIsNone(result["history"]["recommended_ranks"])

    @SQLITE
    def test_worker_floor_retains_latest_and_robust_spread_from_last_five_only(self):
        seed = self.choose(["cpu"], selection_target_seconds=2.)
        # The 100 s run drops out. Median 1.9 and MAD .1 outweigh the newest 1.8.
        for seconds in (100., 2., 2.4, 1.8, 1.9, 1.8):
            self.record(seed, seconds)
        opts = dict(local_budget_history=True, selection_target_seconds=2.)
        result = self.choose(["cpu", "mps"], **opts)
        cpu, mps = result["plan"]["local_budget"]["candidates"]
        self.assertEqual((cpu["worker_samples"], mps["worker_samples"]), (5, 0))
        self.assertAlmostEqual(cpu["worker_floor_seconds"], 2.)
        check, = result["plan"]["target"]["checks"]
        self.assertAlmostEqual(check["estimated_seconds"], 2.02)
        self.assertEqual(check["decision"], "continue")
        self.record(seed, 3.1)
        later = self.choose(["cpu", "mps"], **opts)
        self.assertAlmostEqual(later["plan"]["target"]["checks"][0]["worker_floor_seconds"], 3.1)
        self.assertFalse(later["history"]["observations"])
        self.assertEqual(self.choose(["cpu"], selection_target_seconds=2.)["source"], "target")
        short = self.choose(["cpu"], expected_steps=256, **opts)
        self.assertEqual(short["plan"]["target"]["checks"][0]["worker_floor_seconds"], 0.)

    @SQLITE
    def test_floor_cannot_reduce_the_live_estimate_or_leak_between_devices(self):
        seed = self.choose(["cpu"], selection_target_seconds=2.)
        for _ in range(2):
            self.record(seed, 1.)
            for source, ranks in (("target", [0]), ("manual", [1]), ("cache", [1])):
                self.assertTrue(history.record(self.policy.history_dir, seed["history_key"], 512, ranks,
                                               source=source, elapsed_seconds=12.))
        row = self.choose(["cpu", "mps"], selection_target_seconds=1.5, local_budget_history=True)
        self.assertEqual((row["source"], row["selected_ranks"]), ("measured", [1]))
        cpu, mps = row["plan"]["local_budget"]["candidates"]
        self.assertEqual((cpu["worker_samples"], cpu["worker_floor_seconds"]), (2, 1.))
        self.assertEqual((mps["worker_samples"], mps["worker_floor_seconds"]), (2, 12.))
        check, = row["plan"]["target"]["checks"]
        self.assertAlmostEqual(check["estimated_seconds"], 1.56)
        self.assertEqual(check["decision"], "continue")

    @SQLITE
    def test_failure_invalidates_probe_and_worker_evidence_across_horizons(self):
        measured = self.choose(["cpu", "mps"])
        self.record(measured, 2.)
        early = self.choose(["cpu"], selection_target_seconds=2.)
        self.record(early, 3.)
        self.assertTrue(history.record(self.policy.history_dir, early["history_key"], 256, [0],
                                       source="target", elapsed_seconds=0., error=RuntimeError()))
        result = self.choose(["cpu"], selection_target_seconds=2., local_budget_history=True,
                             guard_probe_budget=True, probe_budget_seconds=.05)
        self.assertEqual(result["history"]["reason"], "recent_failure")
        self.assertEqual(result["source"], "target")
        for row in result["plan"]["local_budget"]["candidates"]:
            self.assertEqual((row["probe_samples"], row["worker_samples"]), (0, 0))
            self.assertEqual((row["reserve_seconds"], row["worker_floor_seconds"]), (0., 0.))
