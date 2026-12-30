"""Read real forecast errors from the same admissible window as prior calibration costs."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


GROUPS = ((0,), (0, 1), (1, 0))
KEY = "b5" * 32
TRIAL = dict(seconds=2., candidates=[
    dict(ranks=list(group), setup_seconds=.125, step_seconds=[.25] * 4) for group in GROUPS
])


def row(group=(0,), source="cache", elapsed=10., predicted=10., steps=64, failure=None,
        trial=TRIAL, first=None, stamp=100.):
    encoded = json.dumps(trial) if source == "measured" else None
    return (history._ranks(group), source, elapsed, predicted, failure, steps,
            encoded, json.dumps(first) if first is not None else None, stamp)


class ForecastErrors(unittest.TestCase):
    def read(self, rows, *, now=None, age=None):
        groups = {history._ranks(group): list(group) for group in GROUPS}
        errors = {(9,): [100.]}
        trials = history._calibration_samples(rows, groups, 3, now, age, error_steps=64, errors=errors)
        self.assertEqual(trials, history._calibration_samples(rows, groups, 3, now, age))
        return trials, errors

    def test_errors_are_signed_bounded_and_specific_to_ordered_group_and_steps(self):
        rows = [row((1, 0), source="measured", elapsed=8.), row((0, 1), elapsed=12.)]
        rows.extend(row(elapsed=t) for t in range(8, 15))
        rows.extend([row(steps=128, source="measured", elapsed=9.), row(predicted=None)])
        rows.extend(row(source=source, elapsed=11.) for source in
                    ("other", "manual", "budget", "profiles", "history", "only_device", "direct"))
        trials, errors = self.read(rows)
        self.assertEqual(trials, [(64, TRIAL), (128, TRIAL)])
        self.assertEqual(errors, {(0,): [0., 1., 2., 3., 4.], (0, 1): [2.], (1, 0): [-2.]})

    def test_independent_errors_require_an_unmodified_first_split(self):
        regular = dict(allocations=[5, 3], times_s=[1., .4])
        hint = dict(regular, reference=[4, 4])
        trials, errors = self.read([row((0, 1), source="measured", first=hint),
                                    row((0, 1), first=hint), row((0, 1), first=regular, elapsed=9.),
                                    row((0, 1), first={"times_s": []})])
        self.assertEqual(errors, {(0, 1): [-1.]})
        self.assertEqual(len(trials), 1)
        self.assertEqual(history._independent_profiles(trials), [])

    def test_exclude_expired_forecasts_even_if_their_launch_committed_recently(self):
        rows = [row(source="measured", elapsed=11.), row(elapsed=12.), row(elapsed=9., stamp=101.)]
        self.assertEqual(self.read(rows, now=102., age=10.), ([], {(0,): [-1.]}))

    def test_faults_and_drift_reset_all_groups_before_filtering_on_length(self):
        for barrier in ([row(steps=96, failure="TimeoutError")], [row(steps=96, predicted=0.)],
                        [row(steps=96, source="measured", trial=None)], [row(steps=3, source="measured")],
                        [row((0, 1), elapsed=5.), row((0, 1), elapsed=4., steps=96)],
                        [row(elapsed=16.), row(elapsed=15., steps=96)]):
            with self.subTest(barrier=barrier):
                rows = [row(source="measured"), row((1, 0), elapsed=9.), *barrier,
                        row((0, 1), elapsed=11., source="measured")]
                self.assertEqual(self.read(rows), ([(64, TRIAL)], {(0, 1): [1.]}))

    def test_optional_legacy_rows_and_default_no_error_output(self):
        groups = {history._ranks(group): list(group) for group in GROUPS}
        errors = {(1,): [9.]}
        rows = [row(source="measured", elapsed=8.)[:7], row(elapsed=13.)[:7]]
        history._calibration_samples(rows, groups, 3, None, None, errors=errors)
        self.assertEqual(errors, {})
        self.assertEqual(self.read(rows), ([(64, TRIAL)], {(0,): [-2., 3.]}))

    @unittest.skipUnless(find_spec("sqlite3"), "optional SQLite history")
    def test_sqlite_single_snapshot_and_empty_or_invalidated_read(self):
        with TemporaryDirectory() as folder, patch.object(history.time, "time", return_value=100.) as clock:
            path = Path(folder)
            errors = {(1,): [10.]}

            def inspect():
                return history.inspect_calibration_samples(path, KEY, 64, GROUPS, repeats=3,
                    max_age_seconds=300., min_gain=.05, cached_winner=None, reuse_first_batch=False, errors=errors)

            self.assertEqual(inspect()[1], [])
            self.assertEqual(errors, {})
            for key, steps, source, elapsed in [(KEY, 64, "measured", 11.), (KEY, 64, "cache", 9.),
                                                ("c7" * 32, 64, "cache", 14.), (KEY, 128, "cache", 12.)]:
                self.assertTrue(history.record(path, key, steps, (0,), source=source, elapsed_seconds=elapsed,
                                               predicted_seconds=10., calibration=TRIAL))
            with patch.object(history, "_launch_window", wraps=history._launch_window) as windows:
                controls, trials = inspect()
            self.assertEqual(windows.call_count, 1)
            self.assertEqual(controls["observations"][0]["runs"], 2)
            self.assertEqual(trials, [(64, TRIAL)])
            self.assertEqual(errors, {(0,): [1., -1.]})
            clock.return_value = 99.
            self.assertEqual(inspect()[0]["reason"], "history_clock_rollback")
            self.assertEqual(errors, {})
            errors[(1,)] = [10.]
            with patch.object(history, "_connect", side_effect=OSError):
                self.assertEqual(inspect()[0]["reason"], "history_unavailable")
            self.assertEqual(errors, {})


if __name__ == "__main__":
    unittest.main()
