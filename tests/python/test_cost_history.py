"""Cross-budget preflight uses complete, successful, independent trial profiles."""
from contextlib import closing
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _selection_history as history


KEY = "a1" * 32
GROUPS = [(0,), (1,), (0, 1)]


def calibration(seconds=6., joint=.09):
    def profile(group, setup, cold, warm):
        return dict(ranks=list(group), setup_seconds=setup, step_seconds=[cold, warm, warm, warm],
                    notes="private text")

    return dict(seconds=seconds, candidates=[profile((0,), .1, .2, .1),
                                             profile((1,), .15, .2, .2),
                                             profile((0, 1), 1.6, .5, joint)],
                workload="private text")


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class CostHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / history._FILE

    def save(self, trial=None, *, steps=128, source="measured", elapsed=13., **kwargs):
        self.assertTrue(history.record(self.folder, KEY, steps, (0,), source=source,
                                       elapsed_seconds=elapsed, calibration=trial, **kwargs))

    def read(self, *, key=KEY, steps=512, groups=GROUPS, **kwargs):
        result = history.calibration_prior(self.folder, key, steps, groups, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_different_lengths_project_setup_cold_and_warm_steps_separately(self):
        self.save(calibration())
        for source in ("cache", "history", "budget", "manual"):
            self.save(calibration(), source=source)
        self.assertIsNone(self.read())
        self.save(calibration(8.), steps=256)
        result = self.read()
        self.assertEqual(result["source_steps"], [128, 256])
        self.assertEqual(result["runs"], 2)
        self.assertEqual(result["probe_cost_seconds"], 6.)
        self.assertEqual(result["median_probe_cost_seconds"], 7.)
        self.assertEqual(result["probe_cost_mad_seconds"], 1.)
        self.assertAlmostEqual(result["saving_per_run_seconds"], .01 * 511 - 1.8)
        self.assertEqual(self.read(steps=128)["saving_per_run_seconds"], 0.)
        self.assertAlmostEqual(self.read(steps=1024)["saving_per_run_seconds"], .01 * 1023 - 1.8)
        self.assertNotIn("selected_ranks", result)
        self.assertNotIn(b"private text", self.path.read_bytes())

    def test_costs_are_keyed_by_root_and_fallback_is_explicit(self):
        for _ in range(2):
            trial = calibration()
            trial["candidates"][1]["step_seconds"] = [.2, .08, .08, .08]
            self.save(trial)
        self.assertAlmostEqual(self.read()["saving_per_run_seconds"], 511 * .02 - .05)
        self.assertAlmostEqual(self.read(root_costs={1: 10.})["saving_per_run_seconds"], 511 * .01 - 1.8)
        self.assertEqual(self.read(fallback=(1,))["saving_per_run_seconds"], 0.)
        for data in [dict(fallback=(2,)), dict(fallback=(0, 1)), dict(root_costs={1: -1}),
                     dict(root_costs={0: True}), dict(steps=0), dict(key="ff" * 32),
                     dict(groups=GROUPS[:2]), dict(groups=GROUPS[::-1]), dict(groups=GROUPS + [(0,)])]:
            self.assertIsNone(self.read(**data))

    def test_jitter_can_prevent_an_overconfident_veto(self):
        for joint in (.08, .1):
            trial = calibration(joint=joint)
            trial["candidates"][0]["step_seconds"] = [.2, .08, .10, .12]
            self.save(trial)
        result = self.read()
        other = result["candidates"][1]
        self.assertEqual(other["ranks"], [0, 1])
        self.assertAlmostEqual(other["median_saving_seconds"], .01 * 511 - 1.8)
        self.assertAlmostEqual(other["saving_mad_seconds"], .01 * 511)
        self.assertAlmostEqual(other["raw_margin_seconds"], .02 * 511)
        self.assertAlmostEqual(result["saving_per_run_seconds"], .02 * 511 - 1.8 + .02 * 511 / math.sqrt(2))
        self.assertGreater(result["saving_per_run_seconds"], result["probe_cost_seconds"])

    def test_failure_and_persistent_drift_across_budgets_reset_evidence(self):
        for _ in range(2):
            self.save(calibration())
        self.save(calibration(), steps=256, error=RuntimeError("private text"))
        self.assertIsNone(self.read())
        self.save(calibration())
        self.assertIsNone(self.read())
        self.save(calibration())
        self.save(source="cache", predicted_seconds=8.)
        self.assertIsNotNone(self.read())
        self.save(source="cache", steps=256, elapsed=26., predicted_seconds=16.)
        self.assertIsNone(self.read())
        self.save(calibration())
        self.assertIsNone(self.read())
        self.save(calibration())
        self.assertEqual(self.read()["runs"], 2)

    def test_window_expiry_and_wrapped_short_trials(self):
        with patch.object(history.time, "time", return_value=100.):
            self.save(calibration(), steps=2)
            self.save(calibration(), steps=3)
            self.assertIsNone(self.read())
            self.assertIsNotNone(self.read(steps=2))
            for steps in range(16, 22):
                self.save(calibration(), steps=steps)
            self.assertEqual(self.read()["source_steps"], list(range(17, 22)))
        for now in (99., 111.):
            with patch.object(history.time, "time", return_value=now):
                self.assertIsNone(self.read(max_age_seconds=10))

    def test_missing_duplicate_nonfinite_and_malformed_observations_abstain(self):
        import sqlite3

        self.assertIsNone(self.read())
        self.assertFalse(self.path.exists())
        for mutation in (lambda t: t.update(seconds=True), lambda t: t["candidates"].pop(),
                         lambda t: t["candidates"][2].update(ranks=[0]),
                         lambda t: t["candidates"][1].update(setup_seconds=float("nan")),
                         lambda t: t["candidates"][0].update(step_seconds=[.1] * 6),
                         lambda t: t["candidates"][0].update(step_seconds=[.1, .1, .1, float("inf")])):
            self.save(calibration())
            self.save(calibration())
            invalid = calibration()
            mutation(invalid)
            self.save(invalid)
            self.assertIsNone(self.read())
        self.save(calibration())
        self.save(calibration())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE launches SET calibration='unreadable' WHERE rowid=(SELECT max(rowid) FROM launches)")
        self.assertIsNone(self.read())
        with patch.dict("sys.modules", {"sqlite3": None}):
            self.assertIsNone(self.read())

    def test_upgrade_and_first_insert_are_one_transaction(self):
        import sqlite3

        self.path.touch(mode=0o600)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE launches (timestamp REAL, digest TEXT, steps INTEGER, ranks TEXT,
                        source TEXT, elapsed REAL, predicted REAL, failure TEXT)""")
            db.execute("""CREATE TRIGGER fail BEFORE INSERT ON launches BEGIN
                        SELECT RAISE(ABORT, 'simulated failure'); END""")
        self.assertFalse(history.record(self.folder, KEY, 128, (0,), source="measured",
                                        elapsed_seconds=10., calibration=calibration()))
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertEqual(len(db.execute("PRAGMA table_info(launches)").fetchall()), 8)
            db.execute("DROP TRIGGER fail")
        batch = dict(allocations=[10], times_s=[.1])
        for _ in range(2):
            self.save(calibration(), first_batch=batch)
        self.assertEqual(self.read()["runs"], 2)
        self.assertEqual(history.inspect(self.folder, KEY, 128, GROUPS)["observations"][0]["first_batch"], batch)
