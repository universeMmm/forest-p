"""Replay challenge receipts without torch, transformers or device clocks."""
from copy import deepcopy
import unittest

from benchmarks import compare_probe_cutoff as study


class CutoffReportTests(unittest.TestCase):
    def test_balanced_holdouts_and_control_isolation(self):
        blocks = list(study._blocks())
        self.assertEqual(len({x[2] for x in blocks}), 16)
        self.assertEqual(sum(len(x[3]) for x in blocks), 72)
        for model in study.GOALS:
            rows = [r for r in blocks if r[0] == model]
            self.assertEqual(rows[0][3], rows[1][3][::-1])
            self.assertCountEqual(rows[0][3], study.MANUAL)
            for first, later in zip(rows[2:5], rows[5:], strict=True):
                self.assertEqual(first[1], later[1])
                self.assertEqual(first[3], later[3][::-1])
                self.assertEqual("reuse" in first[3], first[1] == rows[0][1] == rows[1][1])
                self.assertTrue(set(study.ARMS).issubset(first[3]))

    def test_forecast_uses_two_warm_steps_per_class_and_counts_tail(self):
        a = study._schedule((4, 12, 4, 12))
        b = study._schedule((128, 128, 128, 32))
        self.assertEqual(a["counts"], [65, 64])
        self.assertEqual(b["counts"], [97, 32])
        self.assertEqual(study._loop([1, 5, 2, 6, 4, 8], a), (6+64*3+63*7, 62+61))
        self.assertEqual(study._loop([1, 2, 4, 5, 6, 8], b), (6+96*3+31*7, 94+29))
        self.assertEqual(study._loop([1, 2, 3, 4], None), (1+128*3, 128))

    def _partial(self):
        trial = dict(ranks=[1], execution="inline", elapsed_before_seconds=.01, trial_started_seconds=.02,
                     wall_seconds=.27, modeled_seconds=.25, step_seconds=[.0625, .0625, .0625])
        checks = [dict(completed_steps=n, elapsed_seconds=t, training_floor_seconds=cost,
                       estimated_min_seconds=1.+t+cost, decision=reason)
                  for n, (t, cost, reason) in enumerate(((.125, .0625, "continue"), (.1875, .0625, "continue"),
                                                        (.25, 8.0625, "challenge_projection_over_target")), 1)]
        cutoff = dict(mode="bound", checks=checks, window_seconds=trial["step_seconds"],
                      reason=checks[-1]["decision"], completed_steps=3, planned_steps=4,
                      worker_floor_seconds=0., root_cost_seconds=0.)
        d = dict(selection_seconds=.295, probe_cutoff=deepcopy(cutoff))
        return dict(probe_cutoff=cutoff, partial_probe=trial, selection_target=dict(startup_seconds=1.),
                    selection_explanation=d)

    def test_partial_clock_and_evidence_replay(self):
        m = self._partial()
        self.assertEqual(study._prefix(m, "bound", [m["partial_probe"]], None, 2.),
                         "challenge_projection_over_target")
        for key, value in (("elapsed_before_seconds", .03), ("trial_started_seconds", .04),
                           ("wall_seconds", .23), ("modeled_seconds", .15), ("step_seconds", [.01]*4)):
            bad = dict(m["partial_probe"], **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                study._prefix(dict(m, partial_probe=bad), "bound", [bad], None, 2.)
        with self.assertRaises(ValueError):
            study._prefix(m, "off", [m["partial_probe"]], None, 2.)
        with self.assertRaises(ValueError):
            study._prefix(m, "bound", [m["partial_probe"]], None, 12.)

    def test_matching_copies_cannot_hide_an_incorrect_floor(self):
        m = self._partial()
        for data in (m, m["selection_explanation"]):
            data["probe_cutoff"]["checks"][-1].update(training_floor_seconds=7., estimated_min_seconds=8.25)
        with self.assertRaises(ValueError):
            study._prefix(m, "bound", [m["partial_probe"]], None, 2.)
