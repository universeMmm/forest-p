"""Replay challenge clocks, periodic coverage and the admission verdict offline."""
import unittest
from copy import deepcopy

from benchmarks import compare_challenge_budget as study


class ChallengeReportTests(unittest.TestCase):
    def test_study_preserves_both_orders_and_disjoint_seeds(self):
        blocks = list(study._blocks())
        self.assertEqual(len({row[3] for row in blocks}), 10)
        for model in study.CYCLES:
            for shape in (False, True):
                subset = [order for name, cycle, _, _, order in blocks if name == model and bool(cycle) == shape]
                self.assertEqual(len(subset), 3 if shape else 2)
                for order in subset:
                    self.assertCountEqual(order, study.ARMS)
                for plain, guard in (("cpu", "mps"), ("plain", "guard"), ("expired_plain", "expired_guard")):
                    self.assertEqual({arms.index(plain) < arms.index(guard) for arms in subset}, {True, False})

    def test_periodic_steps_include_the_unfinished_tail(self):
        self.assertEqual(study._schedule(129)["counts"], [97, 32])
        samples = [.5, .125, .25, .75, .5, .5]
        trial = dict(ranks=[1], execution="inline", elapsed_before_seconds=.01,
                     step_seconds=samples, modeled_seconds=sum(samples)+.125, wall_seconds=sum(samples)+.25)
        score = study._project(trial, 129, study.CYCLES["gpt2"])
        self.assertEqual(score["projected_seconds"], .125+.5+96*.1875+.75+31*.5)
        self.assertEqual(score["uncertainty_seconds"], 94*.0625)
        trial["step_seconds"].pop()
        with self.assertRaises(ValueError):
            study._project(trial, 129, study.CYCLES["gpt2"])

    def test_replay_checks_time_even_when_the_decision_is_unchanged(self):
        check = dict(ranks=[1], elapsed_seconds=.125, root_cost_seconds=0., remaining_seconds=-.125,
                     worker_floor_seconds=0., reserve_seconds=0., decision="challenge_target_exhausted")
        t = dict(startup_seconds=2., precheck=check)
        m = dict(selection_explanation=dict(target=deepcopy(t), selection_seconds=.25), selection_target=t)
        self.assertEqual(study._admission(m, 2., True, 0., []), "challenge_target_exhausted")
        with self.assertRaises(ValueError):
            study._admission(m, 2., True, 0., [dict(elapsed_before_seconds=.125)])
        for target in (m["selection_target"], m["selection_explanation"]["target"]):
            target["precheck"]["remaining_seconds"] = 0.
        with self.assertRaises(ValueError):
            study._admission(m, 2., True, 0., [])

    def test_replay_rejects_unaccounted_skips_and_guarded_legacy_arms(self):
        t = dict(startup_seconds=.5)
        m = dict(selection_explanation=dict(target=t, selection_seconds=.1), selection_target=t)
        with self.assertRaises(ValueError):
            study._admission(m, 2., True, 0., [])
        t["precheck"] = dict(ranks=[1], elapsed_seconds=.05, root_cost_seconds=0., remaining_seconds=1.45,
                             worker_floor_seconds=0., reserve_seconds=0., decision="run")
        with self.assertRaises(ValueError):
            study._admission(m, 2., True, 0., [])
        with self.assertRaises(ValueError):
            study._admission(m, 2., False, 0., [dict(elapsed_before_seconds=.05)])
