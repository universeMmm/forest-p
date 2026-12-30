"""Read-only evidence for history expiry during a Qwen scheduling study.

The training clock and SQLite's civil clock need not advance together.
Bracket a plan by adjacent commits, never by subtracting training duration.
"""
from contextlib import closing

from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest


# The three study protocols all ran with the original one-hour setting.
MAX_AGE_SECONDS = 3600.


def tracks_changes(records):
    """The live window and persistent overlap change markers shipped together."""
    formats = {"window" in r["plan"]["history"] for r in records if r["plan"] is not None}
    _require(len(formats) == 1, "Missing plans or inconsistent scheduling versions")
    return formats.pop()


def decision(archived, *, age=MAX_AGE_SECONDS):
    """Check the live submission seal, then replay without its local SQLite identity.

    Older protocols omit the window. Its row IDs and exact read time
    cannot be independently reconstructed from relative benchmark clocks.
    Recompute all scheduling inputs and decisions independently of these fields.
    """
    info = dict(archived["history"])
    if "window" not in info:
        return archived
    seal = info.pop("seal")
    _require(seal == _digest(dict(archived, history=info)), "Invalid scheduling plan seal")
    window = info.pop("window")
    _require(set(window) == {"max_age_seconds", "newest_age_seconds", "revision"} and window["max_age_seconds"] == age,
             "Invalid scheduling window")
    _number(window["max_age_seconds"], "validity period", positive=True)
    _hash(window["revision"], "observation revision")
    if window["newest_age_seconds"] is not None:
        _number(window["newest_age_seconds"], "observation age")
        expected = "expired" if window["newest_age_seconds"] > age else "hit"
        _require(info["status"] == expected, "Observation age contradicts the history status")
    else:
        _require(info["status"] not in ("hit", "expired"), "Missing scheduling timestamp")
    result = dict(archived, history=info)
    info["seal"] = _digest(result)
    return result


def _scope(row):
    return "history" if row["kind"] == "auto" or row["kind"].startswith("collect_") else "controls"


def attach(data, folder):
    """Export relative commit times. A pruned or unrelated database is insufficient."""
    import sqlite3
    from forest_p._experiment_store import _connect

    _require("retention" not in data, "Already has retention evidence")
    sources = {}
    for scope in ("history", "controls"):
        try:
            with closing(_connect(sqlite3, folder / scope, write=False)) as db:
                rows = db.execute("""SELECT timestamp, key, signature, seconds, quality_ok, retries
                                     FROM observations ORDER BY rowid""").fetchall()
        except sqlite3.Error as exc:
            raise ValueError("Cannot read experiment observations") from exc
        sources[scope] = iter(rows)
    commits, origin = [], None
    for row in data["records"]:
        n = row["execution"]["history"]["batches"]
        if not n:
            commits.append(None)
            continue
        scope = _scope(row)
        batch = [next(sources[scope], None) for _ in range(n)]
        _require(None not in batch and len({r[0] for r in batch}) == 1, "Missing or split transaction")
        stamp = batch[0][0]
        if origin is None:
            origin = stamp
        offset = stamp - origin
        commits.append(dict(offset_s=offset, digest=_digest([scope, offset, [r[1:] for r in batch]])))
    _require(all(next(s, None) is None for s in sources.values()), "Unattributed database observations")
    return dict(data, retention=dict(original_digest=_digest(data), commits=commits))


class Timeline:
    """Filter only on proven expiry. Do not guess when the bounds straddle the cutoff."""

    def __init__(self, data):
        self.age = MAX_AGE_SECONDS
        info = data["retention"]
        _require(info["original_digest"] == _digest({k: v for k, v in data.items() if k != "retention"}),
                 "Measurements differ from the original report")
        self.commits = info["commits"]
        previous = None
        for row, item in zip(data["records"], self.commits, strict=True):
            _require((item is not None) == (row["execution"]["history"]["status"] == "recorded"),
                     "Missing or unexpected history timestamp")
            if item is not None:
                stamp = item["offset_s"]
                _number(stamp, "timestamp")
                _hash(item["digest"], "transaction digest")
                _require(stamp == 0 if previous is None else stamp >= previous, "Nonmonotonic commit offsets")
                previous = stamp
        self.last = 0.
        self.stamps = {}
        self.seen = set()
        self.expired = []

    def filter(self, index, row, profiles, *, planning):
        """Before each plan use both bounds. For a write use the exact commit offset."""
        phase = "plan" if planning else "write"
        if planning:
            state = row["plan"]["history"]["cpu_load"]["status"]
            upper = next((c["offset_s"] for c in self.commits[index:] if c), float("inf"))
            lower = self.last
        else:
            state = row["execution"]["history"]["cpu_load"]["before"]["status"]
            lower = upper = self.commits[index]["offset_s"]
        keep = []
        for entry in profiles[state]:
            stamp = self.stamps[id(entry)]
            if stamp < lower - self.age:
                continue
            _require(stamp >= upper - self.age, "Uncertain history expiry between adjacent commits")
            keep.append(entry)
        if len(keep) < len(profiles[state]):
            self.expired.append(dict(label=row["label"], phase=phase, entries=len(profiles[state])-len(keep)))
        profiles[state] = keep
        return not keep and (_scope(row), state) in self.seen

    def verify(self, index, row, state, entries, context):
        from forest_p._experiment_history import _digest as profile_digest
        from forest_p._experiment_store import encoded_signature

        item = self.commits[index]
        scope = _scope(row)
        stamp = item["offset_s"]
        key = profile_digest([context, state])
        batch = [[key, encoded_signature(e), e["seconds"], int(e["quality_ok"]), e["retries"]]
                 for e in entries]
        _require(item["digest"] == _digest([scope, stamp, batch]), "Unmatched SQLite transaction")
        self.last = stamp
        self.seen.add((scope, state))
        # Entries remain alive in the profiles. Never add a timestamp to the
        # rows themselves because they participate in the plan's snapshot.
        for entry in entries:
            self.stamps[id(entry)] = stamp
