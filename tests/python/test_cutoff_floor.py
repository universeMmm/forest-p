"""Compare the challenge's training lower bound against completed device scores.

For any nonnegative continuation, replacing the unseen times by zeros can
only decrease each order statistic, including both central values of an
even-sized sample. The projection weights are nonnegative. Counting a lone
class visit only once also cannot increase its cost. Enumerate completions
to check that sampling, class counts and window expansion preserve this.
"""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest

from forest_p import _device_selection as selection
from forest_p._challenge_cutoff import projection_floor
from forest_p._probe_schedule import make_schedule, project


SPARSE = (16,) * 7 + (128,) * 7
POOL = SimpleNamespace(ranks=[SimpleNamespace(node_rank=0)])


def schedule_for(policy):
    return make_schedule(policy.step_cycle, policy.steps, policy.repeats, expected_steps=policy.expected_steps)


class ProjectionFloorTests(unittest.TestCase):
    def policy(self, steps, repeats, *, expected=None, width=1, cycle=()):
        return selection.AutoDevices(self.fail, steps, "floor", repeats=repeats, expected_steps=expected,
                                     probe_window_steps=width, step_cycle=cycle, root_costs_seconds=(.5,))

    def check_completions(self, policy):
        schedule = schedule_for(policy)
        original = deepcopy(schedule)
        width = policy.probe_window_steps
        size = 1 + policy.repeats // width
        # Binary fractions keep the scorer comparison exact even after
        # subtracting setup and the external charge. Values are raw totals.
        alphabet = (.125, .375, 1.) if size <= 5 else (.125, 1.)
        for values in product(alphabet, repeat=size):
            windows = [values[0], *(width * t for t in values[1:])]
            times = selection._trial_durations(policy, [windows])
            profile = dict(ranks=[0], setup_seconds=.25, step_seconds=times)
            score, = selection._score(policy, [profile], POOL)["candidates"]
            # Exclude setup, root fees and the entire uncertainty margin.
            training = score["projected_seconds"] - score["root_cost_seconds"] - score["setup_seconds"]
            previous = 0.
            for end in range(size + 1):
                prefix = windows[:end]
                bound = projection_floor(policy, prefix, schedule)
                self.assertEqual(prefix, windows[:end])
                self.assertGreaterEqual(bound, previous, (prefix, schedule))
                self.assertLessEqual(bound, training, (prefix, windows, schedule))
                previous = bound
            # With every sample known, the only deliberate discount is a
            # class whose sole observation would have been extrapolated.
            discount = sum((item["steps"] - 1) * item["first_seconds"]
                           for item in score.get("step_classes", ()) if item["samples"] == 1)
            self.assertEqual(previous, training - discount)
        self.assertEqual(schedule, original)

    def test_every_completion_of_fixed_and_grouped_prefixes(self):
        for policy in (self.policy(1, 3), self.policy(2, 4), self.policy(17, 5),
                       self.policy(100, 4, expected=1), self.policy(100, 4, expected=7),
                       self.policy(3, 6, width=2), self.policy(128, 8, width=2, expected=13),
                       self.policy(127, 9, width=3), self.policy(257, 100, width=25, expected=2)):
            with self.subTest(steps=policy.steps, repeats=policy.repeats, width=policy.probe_window_steps,
                              expected=policy.expected_steps):
                self.check_completions(policy)

    def test_every_completion_with_wrapping_sparse_and_unseen_classes(self):
        for policy in (self.policy(1, 3, cycle=(4, 8)), self.policy(2, 5, cycle=(4, 8, 16)),
                       self.policy(41, 3, cycle=(1, 2, 3, 4)), self.policy(37, 4, cycle=(2, 3, 2, 4)),
                       self.policy(40, 4, expected=2, cycle=(2, 3, 2, 4)),
                       *(self.policy(112, 5, cycle=SPARSE, expected=n) for n in (None, 1, 2, 7, 8, 10))):
            with self.subTest(steps=policy.steps, cycle=policy.step_cycle, expected=policy.expected_steps):
                self.check_completions(policy)

    def test_cold_step_and_zero_padded_odd_and_even_medians(self):
        odd = self.policy(7, 3)
        self.assertEqual(projection_floor(odd, [], None), 0.)
        self.assertEqual(projection_floor(odd, [2., 9.], None), 2.)
        self.assertEqual(projection_floor(odd, [2., 9., 1.], None), 2. + 6 * 1.)
        grouped = self.policy(100, 8, expected=7, width=2)
        # Two measured window means 9 and 5 plus two zeros have median 2.5.
        self.assertEqual(projection_floor(grouped, [2., 18., 10.], None), 2. + 6 * 2.5)
        self.assertEqual(projection_floor(grouped, [2., 18., 10., 14.], None), 2. + 6 * 6.)

    def test_sparse_projection_uses_the_actual_horizon_per_class(self):
        policy = self.policy(112, 5, expected=10, cycle=SPARSE)
        schedule = schedule_for(policy)
        self.assertEqual(schedule["indices"], [0, 1, 2, 7, 8, 9])
        self.assertEqual(schedule["projection_counts"], [7, 3])
        # A first visit costs 2 or 4. The second class has one unmeasured warm step.
        self.assertEqual(projection_floor(policy, [2., 9., 1., 4., 8.], schedule), 2. + 6 * 5. + 4. + 2 * 4.)
        early = self.policy(112, 5, expected=2, cycle=SPARSE)
        self.assertEqual(projection_floor(early, [2., 9., 99., 88.], schedule_for(early)), 11.)

    def test_classes_with_only_a_cold_sample_never_extrapolate(self):
        policy = self.policy(40, 3, cycle=(1, 2, 3, 4))
        schedule = schedule_for(policy)
        self.assertEqual(projection_floor(policy, [1., 2., 4.], schedule), 7.)
        self.assertEqual(project(schedule, [1., 2., 4., 8.])[0], 150.)
        self.assertEqual(projection_floor(policy, [1., 2., 4., 8.], schedule), 15.)

    def test_periodic_sum_uses_the_same_rounding_order_as_project(self):
        policy = self.policy(4, 3, cycle=(1, 2, 3, 4))
        schedule = schedule_for(policy)
        windows = [.3, .6, .1, .1]
        self.assertEqual(projection_floor(policy, windows, schedule), project(schedule, windows)[0])
