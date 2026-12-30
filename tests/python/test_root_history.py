"""Charge external transfers exactly once when comparing groups on different hosts."""
from dataclasses import replace
from importlib.util import find_spec
import json
import unittest

from forest_p import _device_selection as selection, _selection_history as history
from forest_p._selection_explanation import completed

if __package__:
    from . import test_selection_load as load
    from .test_profile_reuse import trial, POOL
else:
    import test_selection_load as load
    from test_profile_reuse import trial, POOL


def decision(costs, rows):
    return history._decision({history._ranks((i,)): [i] for i in range(3)},
        [(history._ranks((r,)), source, elapsed, prediction, None, None)
         for r, source, elapsed, prediction in rows], .05, root_costs=costs)


def samples(group, seconds, count=3, source="manual", prediction=None):
    return [(group, source, seconds, prediction)] * count


class RootComparisons(unittest.TestCase):
    def test_partial_controls_and_noise_margin_use_total_cost(self):
        records = samples(0, 14.) + samples(1, 10.)
        for transfer, outcome in ((0., [1]), (1., [1]), (3.5, None), (4., None), (5., [0]), (25., [0])):
            with self.subTest(transfer=transfer):
                row = decision({1: transfer}, records)
                self.assertEqual(row["recommended_ranks"], outcome)
                self.assertEqual([v["median_seconds"] for v in row["observations"]], [14., 10.])
        partial = records + samples(2, 4., count=1)
        self.assertEqual(decision({1: 8., 2: 15.}, partial)["recommended_ranks"], [0])
        self.assertEqual(decision({1: 8., 2: 4.}, partial)["reason"], "faster_partial_history")
        self.assertEqual(decision({0: 100., 1: 100.}, records)["reason"], "uncertain_gain")

    def test_repeated_profile_veto_prices_both_roots(self):
        runs = samples(0, 14.) + samples(1, 10., count=2, source="profiles")
        veto, = decision({1: 8., 0: 1.}, runs)["profile_vetoes"]
        self.assertEqual(veto["ranks"], [1])
        self.assertEqual((veto["last_seconds"], veto["control_seconds"]), ([10., 10.], 14.))
        self.assertEqual((veto["root_cost_seconds"], veto["control_root_cost_seconds"]), (8., 1.))
        self.assertAlmostEqual(veto["margin_seconds"], .75)
        self.assertNotIn("profile_vetoes", decision({0: 9., 1: 8.}, runs))

    def test_unchanged_worker_speed_does_not_trip_drift_due_to_external_time(self):
        for source in ("cache", "profiles", "measured"):
            with self.subTest(source=source):
                base = samples(1, 10., source=source, prediction=40.)
                self.assertFalse(decision({1: 30.}, base)["invalidate"])
                changed = samples(1, 19., count=2, source=source, prediction=40.)
                self.assertEqual(decision({1: 30.}, changed)["reason"], "prediction_drift")
        # Formal history already stores the worker median, with no external fee.
        self.assertEqual(decision({1: 30.}, samples(1, 19., source="history", prediction=10.))["reason"],
                         "prediction_drift")

    def test_reuse_compares_total_cost_even_if_the_helper_is_the_faster_worker(self):
        pool = replace(POOL, num_nodes=2, ranks=(POOL.ranks[0], replace(POOL.ranks[1], node_rank=1)))
        policy = selection.AutoDevices(lambda: None, 512, "synthetic", root_costs_seconds=(0., 20.))
        observed = [dict(ranks=[1], median_seconds=32., runs=1),
                    dict(ranks=[0, 1], median_seconds=44., runs=1)]
        group, vote = selection._rescore_profiles(policy, pool, [trial()] * 2, observed)
        self.assertEqual((vote["reason"], group["selected_ranks"]), ("accepted", [0, 1]))
        observed[0]["median_seconds"] = 20.
        self.assertEqual(selection._rescore_profiles(policy, pool, [trial()] * 2, observed)[1]["reason"],
                         "contrary_training_times")

    def test_calibration_readers_distinguish_worker_drift_from_transfer_time(self):
        records = dict(trial()[1], seconds=5.)
        groups = {history._ranks(p["ranks"]): p["ranks"] for p in records["candidates"]}
        def read(elapsed, errors):
            row = (history._ranks((1,)), "measured", elapsed, 40., None, 128, json.dumps(records))
            return history._calibration_samples([row, row], groups, 3, None, None,
                                                error_steps=128, errors=errors, root_costs={1: 30.})
        errors = {}
        self.assertEqual(len(read(10., errors)), 2)
        # The robust policy corrects the raw signed difference at the point
        # of use. Removing the charge here as well would double-count it.
        self.assertEqual(errors, {(1,): [-30., -30.]})
        self.assertEqual(read(19., errors), [])
        self.assertEqual(errors, {})


@unittest.skipUnless(find_spec("sqlite3"), "history requires SQLite")
class RootLaunch(unittest.TestCase):
    def setUp(self):
        self.fixture = load.SelectionLoadTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def select(self, transfer, budget=0., **kwargs):
        return self.fixture.choose(peer="clear", checked=False, probe_budget_seconds=budget, explain_selection=True,
                                   root_costs_seconds=transfer, **kwargs)

    def fill(self, costs, times=(14., 10.)):
        key = self.select(costs)["history_key"]
        for rank, elapsed in zip((0, 2), times, strict=True):
            for _ in range(3):
                self.assertTrue(history.record(self.fixture.history, key, 512, (rank,), source="manual",
                                               elapsed_seconds=elapsed))

    def test_all_history_read_paths_resolve_global_rank_to_host_and_preserve_manual(self):
        for fees, selected in (((0., 8.), [0]), ((0., 1.), [2])):
            self.fill(fees)
            for options in ({}, {"reuse_calibrations": True}, {"probe_payback": "robust", "budget": 10.},
                            {"guard_probe_budget": True, "budget": 10.}):
                with self.subTest(fees=fees, options=options):
                    row = self.select(fees, **options)
                    self.assertEqual((row["source"], row["selected_ranks"]), ("history", selected))
                    self.assertFalse(self.fixture.trials)
                    detail = row["explanation"]
                    self.assertEqual([p["projected_seconds"] for p in detail["candidates"]], [14., 10. + fees[1]])
                    actual = 10. if selected == [2] else 14.
                    check = completed(detail, actual, None, 512)
                    self.assertEqual(check["error"]["elapsed_seconds"], 0.)
            self.assertEqual(self.select(fees, fixed_ranks=(2,))["source"], "manual")
            root = self.select(fees, root_node=0)
            self.assertEqual(root["selected_ranks"], [0])
        self.assertEqual(self.select((0., 12.))["source"], "budget")

    def test_transfer_in_the_other_direction_changes_winner(self):
        self.fill((7., 0.), (10., 14.))
        row = self.select((7., 0.))
        self.assertEqual((row["source"], row["selected_ranks"]), ("history", [2]))

    def test_explicit_devices_validate_fee_shape_before_history_lookup(self):
        for fees in ((0.,), (1.,), (0., 1., 2.)):
            with self.subTest(fees=fees), self.assertRaisesRegex(ValueError, "one root cost"):
                self.select(fees, fixed_devices=("mps", "cuda:0"))
        row = self.select((0., 8.), fixed_devices=("mps", "cuda:0"))
        self.assertEqual((row["source"], row["selected_ranks"]), ("manual", [0, 2]))


if __name__ == "__main__":
    unittest.main()
