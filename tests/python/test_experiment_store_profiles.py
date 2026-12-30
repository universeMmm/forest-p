"""A single execution can contribute batches to several independent profiles."""

from contextlib import closing
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from forest_p import _experiment_store as store


CLEAR, BUSY = "1c" * 32, "2b" * 32
FIRST, SECOND = "3a" * 32, "40" * 32


def entry(seconds, *, pair=False, ok=True):
    return dict(signature=[FIRST, SECOND] if pair else [FIRST], seconds=float(seconds), quality_ok=ok, retries=0)


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ExperimentStoreProfileTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name) / "private"
        self.path = self.directory / store._FILE
        clock = patch.object(store.time, "time", return_value=100.)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def save(self, profiles, age=60.):
        return store.append_profiles(self.directory, profiles, max_age_seconds=age)

    def check(self, key, *entries, age=60.):
        expected = ("hit", list(entries)) if entries else ("miss", [])
        self.assertEqual(store.recent(self.directory, key, age), expected)

    def test_one_timestamp_one_connection_and_only_numeric_data_and_digests(self):
        import sqlite3

        profiles = {CLEAR: ([entry(1), dict(entry(2), workload="private workload")], None),
                    BUSY: ([entry(3, ok=False), dict(entry(4, pair=True), error="private detail")], None)}
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            self.assertTrue(self.save(profiles))
        self.clock.assert_called_once_with()
        connect.assert_called_once()
        self.assertEqual(list(self.directory.iterdir()), [self.path])
        self.assertNotIn(b"private", self.path.read_bytes())
        if os.name == "posix":
            self.assertEqual(self.directory.stat().st_mode & 0o077, 0)
            self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.check(CLEAR, entry(2), entry(1))
        self.check(BUSY, entry(4, pair=True), entry(3, ok=False))
        self.assertTrue(store.append(self.directory, CLEAR, [entry(5)]))
        self.check(CLEAR, entry(5), entry(2), entry(1))

    def test_retirement_is_scoped_to_profile_and_inclusive_time_window(self):
        self.clock.return_value = 39.
        self.assertTrue(store.append(self.directory, CLEAR, [entry(1, pair=True)]))
        self.clock.return_value = 40.
        shared = entry(3, pair=True)
        self.assertTrue(store.append(self.directory, CLEAR, [entry(2), shared]))
        self.assertTrue(store.append(self.directory, BUSY, [shared, entry(4)]))
        self.clock.return_value = 100.
        clear = Mock(return_value=[0])
        busy = Mock(return_value=[])
        self.assertTrue(self.save({CLEAR: ([entry(6)], clear), BUSY: ([entry(7)], busy)}))
        clear.assert_called_once_with([shared, entry(2)])
        busy.assert_called_once_with([entry(4), shared])
        self.clock.return_value = 102.
        self.check(CLEAR, entry(6), entry(2), entry(1, pair=True), age=100.)
        self.check(BUSY, entry(7), entry(4), shared, age=100.)

    def test_clock_rollback_resets_only_conflicted_profile_in_write_transaction(self):
        self.assertTrue(self.save({CLEAR: ([entry(1)], None)}))
        self.clock.return_value = 101.
        self.assertTrue(self.save({BUSY: ([entry(5, pair=True)], None)}))
        self.clock.return_value = 100.
        self.assertEqual(store.recent(self.directory, BUSY, 60.), ("unavailable", []))
        failed = entry(3, ok=False)
        retire = Mock(return_value=[])
        self.assertTrue(self.save({BUSY: ([failed], retire)}))
        retire.assert_called_once_with([])
        self.clock.return_value = 102.
        self.check(CLEAR, entry(1))
        self.check(BUSY, failed)

    def test_late_insert_failure_restores_retired_rows_and_undoes_every_insert(self):
        import sqlite3

        old = entry(1, pair=True)
        self.assertTrue(self.save({CLEAR: ([old], None), BUSY: ([old], None)}))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TRIGGER reject BEFORE INSERT ON observations
                WHEN NEW.quality_ok = 0 BEGIN SELECT RAISE(ABORT, 'private failure'); END""")
        retire = Mock(return_value=[0])
        self.assertFalse(self.save({CLEAR: ([entry(2)], retire), BUSY: ([entry(3), entry(4, ok=False)], retire)}))
        self.assertEqual(retire.call_count, 2)
        self.check(CLEAR, old)
        self.check(BUSY, old)

    def test_second_callback_error_or_invalid_indices_roll_back_first_retirement(self):
        old = entry(1, pair=True)
        self.assertTrue(self.save({CLEAR: ([old], None), BUSY: ([old], None)}))
        for bad in (Mock(side_effect=RuntimeError("private failure")), None, [1], [-1], [False], [0, 1]):
            with self.subTest(bad=bad):
                retire = Mock(return_value=[0])
                invalid = bad if callable(bad) else Mock(return_value=bad)
                self.assertFalse(self.save({CLEAR: ([entry(2)], retire), BUSY: ([entry(3)], invalid)}))
                retire.assert_called_once_with([old])
                invalid.assert_called_once_with([old])
                self.check(CLEAR, old)
                self.check(BUSY, old)

    def test_validate_entire_execution_before_opening_store(self):
        retire = Mock(return_value=[])
        valid = ([entry(1)], retire)
        for profiles in (None, [], {}, {"name": valid}, {CLEAR: valid, BUSY.upper(): valid}):
            self.assertFalse(self.save(profiles))
        for batch in (None, (), ([], None), ([entry(2)],), valid + (None,), ([entry(2)], 0),
                      ((entry(2),), None), ([entry(2), entry(0)], None), ([dict(entry(2), signature=[])], None)):
            self.assertFalse(self.save({CLEAR: valid, BUSY: batch}))
        for age in (None, False, 0, -1., float("inf"), float("nan")):
            self.assertFalse(self.save({CLEAR: ([entry(1)], None)}, age))
        with patch.dict("sys.modules", {"sqlite3": None}):
            self.assertFalse(self.save({CLEAR: valid, BUSY: valid}))
        retire.assert_not_called()
        self.clock.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_retention_limit_applies_once_to_legacy_and_all_profiles(self):
        legacy = "51" * 32
        self.assertTrue(store.append(self.directory, legacy, [entry(1)]))
        rows = [entry(n) for n in range(1, 2049)]
        self.assertTrue(self.save({CLEAR: (rows, None), BUSY: ([entry(2049), entry(2050)], None)}))
        self.check(legacy)
        self.check(CLEAR, *rows[:1:-1])
        self.check(BUSY, entry(2050), entry(2049))
