"""Best-effort local experiment history containing only digests and numeric data."""

from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import stat
import time


_FILE = "forest-p-experiments-v1.sqlite3"
_LIMIT = 2048
# Domain tag for an overlap that needs confirmation after a timing change.
# Older readers ignore the unrecognized member instead of trusting the sample.
_PENDING = sha256(b"forest-p.overlap-change.v1").hexdigest()


def _digest(value):
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _seconds(value):
    return type(value) in (float, int) and 0 < value < 1e20


def _clock():
    stamp = time.time()
    if type(stamp) not in (int, float) or not 0 <= stamp < 1e20:
        raise ValueError("Invalid history clock")
    return stamp


def _reversed(stamps, now):
    """Insertion order must agree with wall time, including the newest commit."""
    previous = now
    for stamp in stamps:
        if type(stamp) not in (int, float) or not 0 <= stamp < 1e20:
            raise ValueError("Invalid observation timestamp")
        if stamp > previous:
            return True
        previous = stamp
    return False


def _entry(signature, seconds, quality_ok, retries):
    if (type(signature) is not list or not signature or not all(map(_digest, signature))
            or len(set(signature)) != len(signature) or not _seconds(seconds)
            or type(quality_ok) is not bool or type(retries) is not int or not 0 <= retries < 2**63):
        raise ValueError("Invalid experiment observation")
    result = dict(signature=signature, seconds=float(seconds), quality_ok=quality_ok, retries=retries)
    if signature[0] == _PENDING:
        if len(signature) < 3 or not quality_ok:
            raise ValueError("Invalid change marker")
        result.update(signature=signature[1:], confirmation_required=True)
    return result


def encoded_signature(entry):
    return (_PENDING if entry.get("confirmation_required") else "") + "".join(entry["signature"])


def _connect(sqlite3, directory, *, write):
    if not directory:
        raise ValueError("Missing history directory")
    path = Path(directory) / _FILE
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or os.name == "posix" and (info.st_mode & 0o077 or info.st_uid != os.geteuid())):
        raise OSError("Experiment history must be a private regular file")
    mode = "rw" if write else "ro"
    return sqlite3.connect(path.absolute().as_uri() + "?mode=" + mode, uri=True, timeout=.05)


def _retire(db, key, stamp, age, obsolete):
    """Retire individual records under the same write lock as the incoming measurements."""
    records = db.execute("""SELECT rowid, signature, seconds, quality_ok, retries FROM observations
                            WHERE key=? AND ? - timestamp BETWEEN 0 AND ?
                            ORDER BY timestamp DESC, rowid DESC LIMIT ?""",
                         (key, stamp, age, _LIMIT)).fetchall()
    previous = []
    for _, encoded, seconds, quality, retries in records:
        if type(encoded) is not str or len(encoded) % 64 or type(quality) is not int or quality not in (0, 1):
            raise ValueError("Invalid observation")
        signature = [encoded[i:i + 64] for i in range(0, len(encoded), 64)]
        previous.append(_entry(signature, seconds, bool(quality), retries))
    try:
        indices = list(obsolete(previous))
    except Exception:
        raise ValueError("Cannot retire previous observations") from None
    if any(type(i) is not int or not 0 <= i < len(records) for i in indices):
        raise ValueError("Invalid observation index")
    db.executemany("DELETE FROM observations WHERE key=? AND rowid=?",
                   ((key, records[i][0]) for i in indices))


def append(directory, key, entries, *, obsolete=None, max_age_seconds=None):
    """Commit a list of measured batches together, retaining the latest 2048 rows globally."""
    if not _digest(key) or obsolete is not None and not _seconds(max_age_seconds):
        return False
    return _commit(directory, {key: (entries, obsolete)}, max_age_seconds)


def append_profiles(directory, profiles, *, max_age_seconds):
    """Atomically save {profile digest: (entries, retirement callback or None)}.

    Each callback sees only recent measurements from its own profile. All
    profiles share one write lock, timestamp and global retention limit.
    """
    if type(profiles) is not dict or not profiles or not _seconds(max_age_seconds):
        return False
    return _commit(directory, profiles, max_age_seconds)


def _commit(directory, profiles, max_age_seconds):
    try:
        import sqlite3
    except ImportError:
        return False
    try:
        rows, retirements = [], []
        for key, batch in profiles.items():
            if not _digest(key) or type(batch) is not tuple or len(batch) != 2:
                return False
            entries, obsolete = batch
            if type(entries) is not list or not entries or obsolete is not None and not callable(obsolete):
                return False
            if obsolete is not None:
                retirements.append((key, obsolete))
            for item in entries:
                if type(item) is not dict:
                    return False
                row = _entry(item.get("signature"), item.get("seconds"), item.get("quality_ok"), item.get("retries"))
                # Preserve validated values. The retirement callback can mark
                # an overlap only after seeing prior rows under the write lock.
                rows.append((key, row, item))
        with closing(_connect(sqlite3, directory, write=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS observations (
                key TEXT NOT NULL, signature TEXT NOT NULL, seconds REAL NOT NULL,
                quality_ok INTEGER NOT NULL, retries INTEGER NOT NULL, timestamp REAL NOT NULL)""")
            stamp = _clock()
            for key in profiles:
                stamps = db.execute("SELECT timestamp FROM observations WHERE key=? ORDER BY rowid DESC", (key,))
                if _reversed((r[0] for r in stamps), stamp):
                    # A later failure must never sort *before* an older success
                    # in chronological order, or expire first. Reset only this
                    # conflicted profile, atomically with the new observations.
                    db.execute("DELETE FROM observations WHERE key=?", (key,))
            for key, obsolete in retirements:
                _retire(db, key, stamp, max_age_seconds, obsolete)
            for _, row, item in rows:
                if item.get("confirmation_required"):
                    if len(row["signature"]) < 2 or not row["quality_ok"]:
                        raise ValueError("Invalid change marker")
                    row["confirmation_required"] = True
            db.executemany("""INSERT INTO observations
                (key, signature, seconds, quality_ok, retries, timestamp) VALUES (?, ?, ?, ?, ?, ?)""",
                           ((key, encoded_signature(row), row["seconds"], row["quality_ok"], row["retries"], stamp)
                            for key, row, _ in rows))
            db.execute("""DELETE FROM observations WHERE rowid <=
                (SELECT rowid FROM observations ORDER BY rowid DESC LIMIT 1 OFFSET ?)""", (_LIMIT,))
        return True
    except (OSError, TypeError, ValueError, OverflowError, sqlite3.Error):
        return False


def recent(directory, key, max_age_seconds, *, capture=None):
    """Return (status, newest-first observations) without creating the directory or database.

    A malformed in-window record invalidates the key. Skipping one could hide a
    failed run. An inconsistent time order invalidates the entire profile.
    Optional capture receives metadata from the same read, never a second query.
    """
    if not _digest(key) or not _seconds(max_age_seconds):
        return "unavailable", []
    try:
        import sqlite3
    except ImportError:
        return "unavailable", []
    try:
        with closing(_connect(sqlite3, directory, write=False)) as db:
            # Non-ASCII bytes fail digest validation, but only after checking
            # the timestamp. A bad expired payload must not hide recent runs.
            db.text_factory = lambda raw: raw.decode("ascii", "replace")
            records = db.execute("""SELECT timestamp, signature, seconds, quality_ok, retries, rowid
                FROM observations WHERE key=? ORDER BY rowid DESC LIMIT ?""",
                                 (key, _LIMIT)).fetchall()
        if not records:
            return "miss", []
        now = _clock()
        if _reversed((r[0] for r in records), now):
            if capture is not None:
                capture["clock_conflict"] = True
            return "unavailable", []
        rows = []
        expired = []
        for stamp, encoded, seconds, quality, retries, _ in records:
            if now - stamp > max_age_seconds:
                if capture is not None and type(encoded) is str:
                    expired.append(encoded.removeprefix(_PENDING))
                continue
            if type(encoded) is not str or len(encoded) % 64 or type(quality) is not int or quality not in (0, 1):
                return "unavailable", []
            signature = [encoded[i:i + 64] for i in range(0, len(encoded), 64)]
            rows.append(_entry(signature, seconds, bool(quality), retries))
        if capture is not None:
            capture.update(now=now, latest=records[0][0],
                           identities=[(r[-1], r[0], r[1].startswith(_PENDING)) for r in records[:len(rows)]],
                           expired=expired, total=len(records))
        return ("hit" if rows else "expired"), rows
    except FileNotFoundError:
        return "miss", []
    except (OSError, TypeError, ValueError, OverflowError, sqlite3.Error):
        return "unavailable", []
