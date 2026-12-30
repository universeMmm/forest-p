"""Replay manual controls and subsequent feedback without the launcher or torch."""
from collections import Counter
import unittest

from benchmarks import compare_manual_history as study


def receipt(rank, elapsed, wall=3.):
    return dict(stored=dict(elapsed_s=elapsed, ranks=[rank]),
                metrics=dict(devices=[study.DEVICES[rank]]), wall_s=wall)


def controls(mps, cpu):
    return [receipt(rank, t) for rank, values in enumerate((mps, cpu)) for t in values]


class ManualHistoryReportTests(unittest.TestCase):
    def test_collection_precedes_disjoint_holdouts_in_both_orders(self):
        cases = list(study._blocks())
        self.assertEqual(len(cases), len({seed for _, _, seed, _ in cases}))
        self.assertEqual(Counter(b for _, b, _, _ in cases), dict(control=8, extra=4, holdout=10, drift=3))
        self.assertEqual(sum(len(order) for _, _, _, order in cases), 73)
        for stream in study.GROUPS:
            rows = [row for row in cases if row[0] == stream]
            self.assertEqual([row[1] for row in rows[:3]], ["control", "control", "extra"])
            self.assertEqual(rows[0][3], rows[1][3][::-1])
            self.assertCountEqual(rows[3][3], study.ARMS)
            self.assertEqual(rows[3][3], rows[4][3][::-1])
            self.assertEqual(sum(study._delay(*row[:3], arm) for row in rows if row[1] != "drift"
                                 for arm in row[3]), 6. if stream.endswith("_delayed") else 0.)

    def test_outlier_is_never_removed_and_repeat_cost_stays_separate(self):
        prior = controls([12., 4.], [1., 1.2])
        self.assertEqual(study._extra(prior), "fixed_mps")
        old = study._decision("auto", prior, [])
        interval = study._decision("interval", prior, [])
        more = study._decision("repeat", [*prior, receipt(0, 4.2)], [])
        self.assertEqual([r["selected_ranks"] for r in (old, interval, more)], [[0], [1], [1]])
        self.assertEqual(interval["controls"][0]["max_seconds"], 12.)
        self.assertAlmostEqual(interval["saving_seconds"], 2.8)
        self.assertEqual(interval["required_seconds"], .2)
        self.assertEqual(more["controls"][0]["last_seconds"], [4., 4.2])
        self.assertEqual(len(prior), 4)
        with self.assertRaises(ValueError):
            study._extra(prior[:-1])

    def test_paid_and_unpaid_histories_do_not_share_feedback(self):
        s = study._Stream()
        s.controls.extend(controls([12., 4.], [1., 1.2]))
        s.append("extra", "fixed_mps", receipt(0, 4.1))
        s.append("holdout", "interval", receipt(1, 5.))
        s.append("drift", "interval", receipt(1, 7.))
        for stage, arm, count, durations in (("holdout", "interval", 4, [5.]), ("drift", "interval", 4, [7.]),
                                             ("holdout", "repeat", 5, []), ("holdout", "auto", 4, [])):
            _, manual, recent = s.inputs(stage, arm)
            self.assertEqual(len(manual), count)
            self.assertEqual(study._samples(recent, 1), durations)

    def test_only_two_recent_same_device_slowdowns_can_withdraw_a_preference(self):
        prior = controls([20., 22.], [9., 11.])
        values = [receipt(1, 19.), receipt(0, 30.)]
        self.assertEqual(study._decision("interval", prior, values)["selected_ranks"], [1])
        values.append(receipt(1, 21.))
        veto = study._decision("interval", prior, values)
        self.assertEqual((veto["reason"], veto["selected_ranks"]), ("fallback_slowdown", [0]))
        self.assertEqual(veto["recent_fallback_seconds"], [19., 21.])
        self.assertEqual(study._decision("interval", prior, values+[receipt(1, 11.)])["selected_ranks"], [1])
        overlap = controls([1., 10.], [5., 7.])
        self.assertEqual(study._decision("interval", overlap, [])["reason"], "uncertain_controls")

    def test_missing_or_corrupt_case_is_rejected(self):
        case = dict(stream="copy", stage="holdout", seed=60420, order=list(study.ARMS), steps=129,
                    cycle=[4, 12, 4, 12], model="copy", validation_gap=0.,
                    runs={k: dict(metrics=dict(validation=1.)) for k in study.ARMS})

        def check():
            study._validate_case(case, "copy", "holdout", 60420, study.ARMS)

        check()
        case["runs"]["cpu"]["metrics"]["validation"] += .01
        case["validation_gap"] = .01
        with self.assertRaises(ValueError):
            check()
        case["runs"].pop("cpu")
        with self.assertRaises(ValueError):
            check()

    def test_repeat_and_initial_controls_are_each_charged_once_across_holdouts(self):
        state = study._Stream()
        state.controls.extend(controls([12., 4.], [1., 1.2]))
        state.extra.append(receipt(0, 4.1, wall=6.))
        for _ in range(2):
            rows = {}
            for arm in study.ARMS:
                rank = 0 if arm in ("mps", "auto") else 1
                row = receipt(rank, 1., wall=5. if not rank else 3.)
                row["metrics"].update(selection=None, local_fallback=dict(reason="test"))
                row["phases_s"] = dict(training=1., selection=0.)
                rows[arm] = row
            state.holdouts.append(rows)
        totals = state.totals()
        self.assertEqual(totals["controls_s"], 12.)
        result = totals["arms"]
        self.assertEqual(result["repeat"]["cost_from_scratch_s"], 24.)
        self.assertEqual(result["repeat"]["savings_vs_auto_s"], -2.)
        self.assertEqual(result["interval"]["savings_vs_auto_s"], 4.)
        self.assertEqual(result["interval"]["fastest_hits"], 2)
