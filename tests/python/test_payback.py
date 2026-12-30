"""Paired end-to-end training costs, including setup, losses and reversals."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from forest_p.payback import Run, compare_runs, main


def series(*durations, val=1., steps=4):
    return [Run(str(i), t, val, steps) for i, t in enumerate(durations)]


class TestPayback(unittest.TestCase):
    def test_first_lead_can_disappear(self):
        report = compare_runs(series(5, 5, 5, 5), series(4, 8, 2, 4))
        self.assertEqual([t["cumulative_saving_seconds"] for t in report["trajectory"]], [1., -2., 1., 2.])
        self.assertEqual(report["first_positive_run"], 1)
        self.assertEqual(report["positive_since_run"], 3)
        self.assertEqual(report["total_gap_percent"], -10.)
        self.assertEqual(report["median_job_gap_percent"], -20.)
        self.assertEqual(report["worst_job_gap_percent"], 60.)
        self.assertTrue(report["ahead_at_end"])
        lost = compare_runs(series(5, 5), series(4, 8))
        self.assertEqual(lost["first_positive_run"], 1)
        self.assertIsNone(lost["positive_since_run"])
        self.assertFalse(lost["ahead_at_end"])

    def test_charge_selection_once_and_separate_setup(self):
        candidate = [Run(str(i), t, 1., 4, source=source, selection_seconds=charge)
                     for i, (t, source, charge) in enumerate([(8., "measured", 3.), (3., "cache", .1),
                                                              (3., "cache", .1), (3., "cache", .1)])]
        report = compare_runs((row for row in series(5, 5, 5, 5)), iter(candidate),
                              baseline_setup_seconds=1, candidate_setup_seconds=2)
        self.assertEqual(report["baseline"]["total_seconds"], 21.)
        self.assertEqual(report["candidate"]["total_seconds"], 19.)
        self.assertEqual(report["candidate"]["selection_seconds"], 3.3)
        self.assertEqual(report["candidate"]["sources"], {"measured": 1, "cache": 3})
        self.assertEqual(report["first_positive_run"], 4)
        self.assertEqual([t["cumulative_saving_seconds"] for t in report["trajectory"]], [-4., -2., 0., 2.])
        self.assertEqual(report["trajectory"][0]["job_saving_seconds"], -3.)

    def test_equal_costs_are_not_savings(self):
        for baseline, candidate, upfront in [([.3], [.1], .2), ([.1, .2], [.1, .1], .1)]:
            report = compare_runs(series(*baseline), series(*candidate), candidate_setup_seconds=upfront)
            self.assertFalse(report["ahead_at_end"])
            self.assertIsNone(report["first_positive_run"])
            self.assertEqual(report["total_saving_seconds"], 0)
            self.assertEqual(report["total_gap_percent"], 0)

    def test_require_matching_sequence(self):
        a = series(1., 2.)
        for b, c in [([], []), (a, a[:1]), (a, a[::-1]), (a + a, a + a), (a, [None, None])]:
            with self.assertRaises(ValueError):
                compare_runs(b, c)

    def test_fixed_steps_and_quality_are_both_required(self):
        for b in (series(1., val=1.003), series(1., steps=3)):
            with self.assertRaises(ValueError):
                compare_runs(series(2.), b)
        close = compare_runs(series(2.), series(1., val=1.0001))
        self.assertEqual(close["quality"]["mode"], "fixed_steps")

    def test_allow_unequal_steps_only_when_both_reach_the_target(self):
        a, b = series(1., val=.3, steps=10), series(.4, val=.4, steps=6)
        self.assertTrue(compare_runs(a, b, target_loss=.4)["ahead_at_end"])
        for x, y in ((a, b), (b, a)):
            with self.assertRaises(ValueError):
                compare_runs(x, y, target_loss=.35)

    def test_bad_runs_and_charges(self):
        good = asdict(series(2.)[0])
        for changes in [dict(source="pending"), dict(source="probe"), dict(job_id=" "), dict(job_id=42),
                        dict(steps=True), dict(steps=-1), dict(steps=1.), dict(wall_seconds=0),
                        dict(selection_seconds=-1), dict(selection_seconds=3), dict(validation_loss=math.nan),
                        dict(wall_seconds=True), dict(selection_seconds=math.inf), dict(wall_seconds=10**400)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Run(**{**good, **changes})
        for changes in [dict(baseline_setup_seconds=-1), dict(candidate_setup_seconds=True),
                        dict(tolerance=-.1), dict(target_loss=math.inf), dict(tolerance=math.nan)]:
            with self.assertRaises(ValueError):
                compare_runs(series(1), series(1), **changes)
        with self.assertRaises(ValueError):
            compare_runs(series(1e308, 1e308), series(1., 1.))

    def test_json_command_and_bad_input(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "example.json"
            data = dict(baseline=[asdict(series(3)[0])], candidate=[asdict(series(2)[0])])
            f.write_text(json.dumps(data))
            output = StringIO()
            with redirect_stdout(output):
                main([str(f)])
            self.assertEqual(json.loads(output.getvalue()), compare_runs(series(3), series(2)))
            for bad in ('[]', '{}', '{"baseline": [], "baseline": []}', json.dumps(dict(data, unexpected=1)),
                        json.dumps(dict(data, baseline=[None])), json.dumps(dict(data, target_loss=math.nan))):
                f.write_text(bad)
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    main([str(f)])


if __name__ == "__main__":
    unittest.main()
