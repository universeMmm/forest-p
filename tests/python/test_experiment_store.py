"""Local experiment history must fail closed without disclosing caller metadata."""

from contextlib import closing
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p import _experiment_store as store


KEY, OTHER = "a1" * 32, "b2" * 32
FIRST, SECOND = "f3" * 32, "04" * 32


def entry(seconds=2., *, success=True):
    return dict(signature=[FIRST, SECOND], seconds=seconds, quality_ok=success, retries=0)


@unittest.skipUnless(find_spec("sqlite3"), "optional sqlite3 unavailable")
class ExperimentStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "private #1"
        self.path = self.folder / store._FILE

    def read(self, key=KEY, age=60.):
        return store.recent(self.folder, key, age)

    def save(self, *rows, key=KEY):
        self.assertTrue(store.append(self.folder, key, list(rows)))

    def test_missing_store_is_read_only_and_no_sqlite_degrades_gracefully(self):
        self.assertEqual(self.read(), ("miss", []))
        self.assertFalse(self.folder.exists())
        with patch.dict("sys.modules", {"sqlite3": None}):
            self.assertEqual(self.read(), ("unavailable", []))
            self.assertFalse(store.append(self.folder, KEY, [entry()]))
        self.assertFalse(self.folder.exists())
        self.folder.mkdir()
        self.assertEqual(self.read(), ("miss", []))
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_order_is_stable_for_shared_timestamps_and_only_whitelisted_data_persists(self):
        import sqlite3

        a = entry(1.)
        b = dict(entry(5., success=False), signature=[FIRST], retries=1)
        c = entry(3.)
        with patch.object(store.time, "time", return_value=100.) as clock:
            self.save(dict(a, name="private input", message="private input"), b)
            clock.assert_called_once_with()
            self.assertEqual(self.read(OTHER), ("miss", []))
            self.save(entry(), key=OTHER)
        with patch.object(store.time, "time", return_value=101.):
            self.save(c)
            self.assertEqual(self.read(), ("hit", [c, b, a]))
            self.assertEqual(self.read(OTHER), ("hit", [entry()]))
            self.assertIs(self.read()[1][1]["quality_ok"], False)
        self.assertNotIn(b"private input", self.path.read_bytes())
        self.assertEqual(list(self.folder.iterdir()), [self.path])
        with closing(sqlite3.connect(self.path)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(observations)")}
            self.assertEqual(columns, {"key", "signature", "seconds", "quality_ok", "retries", "timestamp"})

    def test_expiry_is_inclusive_and_even_slightly_future_records_block_reuse(self):
        with patch.object(store.time, "time", return_value=100.):
            self.save(entry())
        for now, expected in [(99.999, "unavailable"), (100., "hit"), (110., "hit"), (110.001, "expired")]:
            with patch.object(store.time, "time", return_value=now):
                self.assertEqual(self.read(age=10.), (expected, [entry()] if expected == "hit" else []))

    def test_bad_arguments_never_create_history_or_append_a_partial_batch(self):
        for key in (None, KEY.upper(), KEY[:-1], "g" * 64, b"a" * 64):
            self.assertFalse(store.append(self.folder, key, [entry()]))
            self.assertEqual(self.read(key), ("unavailable", []))
        for age in (None, True, -1., 0., float("inf"), float("nan")):
            self.assertEqual(self.read(age=age), ("unavailable", []))
        for entries in (None, [], [None], [entry(), {}], entry()):
            self.assertFalse(store.append(self.folder, KEY, entries))
        for name, values in {
            "signature": ([], FIRST, [FIRST, FIRST], [None], [FIRST.upper()], [FIRST[:-1]], (FIRST,)),
            "quality_ok": (None, "yes", 1, 0),
            "seconds": (True, 0., -1., float("nan"), float("inf"), "1"),
            "retries": (False, -1, 2**63, 2., None)
        }.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    bad = dict(entry(), **{name: value})
                    self.assertFalse(store.append(self.folder, KEY, [entry(), bad]))
        self.assertFalse(self.folder.exists())

    def test_a_late_write_error_rolls_back_the_whole_batch(self):
        import sqlite3

        self.save(entry())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TRIGGER reject BEFORE INSERT ON observations
                WHEN NEW.quality_ok = 0 BEGIN SELECT RAISE(ABORT, 'failure detail'); END""")
        self.assertFalse(store.append(self.folder, KEY, [entry(3.), entry(4., success=False)]))
        self.assertEqual(self.read(), ("hit", [entry()]))

    def test_invalid_recent_records_invalidate_only_their_key(self):
        import sqlite3

        self.save(entry(), key=OTHER)
        for index, (column, bad) in enumerate([
            ("signature", FIRST * 2), ("signature", FIRST.upper()), ("signature", FIRST[:-1]),
            ("signature", ""), ("seconds", -1.), ("seconds", float("inf")), ("quality_ok", 2),
            ("retries", -1), ("retries", 1.5), ("timestamp", "bad")
        ]):
            with self.subTest(column=column, bad=bad):
                key = f"{index:064x}"
                self.save(entry(), entry(7., success=False), key=key)
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute(f"UPDATE observations SET {column}=? WHERE key=? AND seconds=7", (bad, key))
                self.assertEqual(self.read(key), ("unavailable", []))
                self.assertEqual(self.read(OTHER), ("hit", [entry()]))

    def test_bad_expired_record_does_not_block_new_observations(self):
        import sqlite3

        with patch.object(store.time, "time", return_value=10.):
            self.save(entry())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE observations SET signature=CAST(x'ff' AS TEXT), quality_ok=-1")
        with patch.object(store.time, "time", return_value=100.):
            self.save(entry(3.))
            self.assertEqual(self.read(), ("hit", [entry(3.)]))

    def test_global_limit_evicts_oldest_appends_across_keys(self):
        self.save(entry(), key=OTHER)
        rows = [entry(float(n)) for n in range(1, store._LIMIT + 2)]
        self.save(*rows)
        self.assertEqual(self.read(OTHER), ("miss", []))
        self.assertEqual(self.read(), ("hit", rows[:0:-1]))

    def test_corrupt_database_is_not_overwritten(self):
        self.folder.mkdir()
        self.path.touch(mode=0o600)
        self.path.write_bytes(b"unreadable data")
        self.assertEqual(self.read(), ("unavailable", []))
        self.assertFalse(store.append(self.folder, KEY, [entry()]))
        self.assertEqual(self.path.read_bytes(), b"unreadable data")

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_private_permissions_and_symlink_rejection(self):
        self.save(entry())
        self.assertEqual(self.folder.stat().st_mode & 0o077, 0)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.path.chmod(0o644)
        self.assertEqual(self.read(), ("unavailable", []))
        self.assertFalse(store.append(self.folder, KEY, [entry()]))
        self.path.chmod(0o600)
        target = self.path.rename(self.folder / "target")
        self.path.symlink_to(target)
        self.assertEqual(self.read(), ("unavailable", []))
        self.assertFalse(store.append(self.folder, KEY, [entry()]))
