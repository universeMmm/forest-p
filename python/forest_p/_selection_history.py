"""Best-effort local history of completed launches, separate from trial timings.

The key is a digest produced by the coordinator. Never store workload names,
hosts, model contents, paths or exception messages. Job timings exclude
selection. Complete calibration costs are stored separately for budget decisions.
"""

from collections import Counter, defaultdict
from contextlib import closing
from math import sqrt
import os
import json
from pathlib import Path
from statistics import median
import time

from ._probe_schedule import project


_LIMIT = 256
_WINDOW = 5
_MIN_RUNS = 3
_NONVOTING = ("target", "fallback")
_SOURCES = {"manual", "measured", "cache", "budget", "history", "profiles", "only_device", "direct", *_NONVOTING}
_FILE = "forest-p-history-v1.sqlite3"


def _valid_job(key, steps):
    return (type(key) is str and len(key) == 64 and not set(key.lower()) - set("0123456789abcdef")
            and type(steps) is int and 0 < steps < 2**63)


def _seconds(value):
    return type(value) in (int, float) and 0 < value < 1e20


def _ranks(group):
    if (not isinstance(group, (list, tuple)) or not 0 < len(group) <= 1024
            or any(type(r) is not int or not 0 <= r < 2**31 for r in group)
            or len(set(group)) != len(group)):
        raise ValueError("Invalid ordered ranks")
    return ",".join(map(str, group))


def _connect(sqlite3, directory, *, write):
    path = Path(directory) / _FILE
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
    if (path.is_symlink() or not path.is_file()
            or os.name == "posix" and path.stat().st_mode & 0o077):
        raise OSError("History file missing or not private")
    mode = "rw" if write else "ro"
    return sqlite3.connect(path.absolute().as_uri() + "?mode=" + mode, uri=True, timeout=.05)


def _batch(data, count):
    """Only numerical partitions and compute timings may cross this boundary."""
    if not isinstance(data, dict):
        return None
    sizes, times = data.get("allocations"), data.get("times_s")
    if (not isinstance(sizes, list) or len(sizes) != count or not isinstance(times, list) or len(times) != count
            or any(type(n) is not int or not 0 <= n < 2**63 for n in sizes)
            or any(type(t) not in (float, int) or not 0 <= t < 1e20 for t in times)):
        return None
    batch = dict(allocations=sizes, times_s=times)
    reference = data.get("reference")
    if (isinstance(reference, list) and len(reference) == count
            and all(type(n) is int and 0 < n < 2**63 for n in reference)
            and sum(reference) == sum(sizes) and reference != sizes):
        batch["reference"] = reference
    return batch


def _valid_windows(times, width):
    """After the cold step every observed window has exactly one mean."""
    repeats = len(times) - 1
    if type(width) is not int or width < 1 or repeats < 3 * width or repeats % width:
        return False
    return width == 1 or all(times[i] == times[i - 1] for i in range(2, len(times)) if (i - 1) % width)


def _calibration(data, selected, *, probe_window_steps=1):
    """Whitelist numeric observations. Never persist a decision or caller-provided labels."""
    if not isinstance(data, dict) or not _seconds(data.get("seconds")):
        return None
    rows = data.get("candidates")
    if not isinstance(rows, (list, tuple)) or len(rows) < 2:
        return None
    seen, profiles = set(), []
    for row in rows:
        if not isinstance(row, dict) or not _seconds(row.get("setup_seconds")):
            return None
        try:
            group = _ranks(row.get("ranks"))
        except ValueError:
            return None
        times = row.get("step_seconds")
        if (group in seen or not isinstance(times, (list, tuple)) or not 4 <= len(times) <= 101
                or not all(map(_seconds, times)) or not _valid_windows(times, probe_window_steps)
                or profiles and len(times) != len(profiles[0]["step_seconds"])):
            return None
        profiles.append(dict(ranks=list(row["ranks"]), setup_seconds=row["setup_seconds"], step_seconds=list(times)))
        seen.add(group)
    if selected in seen and any(len(p["ranks"]) == 1 for p in profiles):
        return dict(seconds=data["seconds"], candidates=profiles)


def record(history_dir, key, steps, ranks, *, source, elapsed_seconds, predicted_seconds=None, error=None,
           first_batch=None, calibration=None, training_seconds=None):
    """Record a real launch on the coordinator. Return False on any storage failure."""
    if history_dir is None or not _valid_job(key, steps):
        return False
    if not _seconds(elapsed_seconds) and not (error is not None and elapsed_seconds == 0):
        return False
    if source in _NONVOTING:
        # Neither an early acceptance nor a fallback can confirm itself.
        # Retain worker duration and any failure, never a forecast or split.
        predicted_seconds = first_batch = None
    if predicted_seconds is not None and not _seconds(predicted_seconds):
        return False
    try:
        import sqlite3
    except ImportError:
        return False
    try:
        group = _ranks(ranks)
        # Custom exceptions may carry user input in their names.
        failure = None if error is None else next((kind.__name__ for kind in (
            TimeoutError, OSError, ValueError, TypeError, MemoryError, RuntimeError, KeyboardInterrupt)
            if isinstance(error, kind)), "OtherError")
        origin = source if source in _SOURCES else "other"
        trial = _calibration(calibration, group) if origin == "measured" and failure is None else None
        batch = _batch(first_batch, len(ranks))
        # Keep feedback on an actually applied split so an unsuccessful
        # transfer can be stopped. A profile choice cannot be a new control.
        if origin == "profiles" and batch and "reference" not in batch:
            batch = None
        keep_loop = (trial is not None and _seconds(training_seconds) and training_seconds <= elapsed_seconds
                     and steps >= len(trial["candidates"][0]["step_seconds"])
                     and (first_batch is None or batch is not None and "reference" not in batch))
        with closing(_connect(sqlite3, history_dir, write=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS launches (
                timestamp REAL, digest TEXT, steps INTEGER, ranks TEXT, source TEXT,
                elapsed REAL, predicted REAL, failure TEXT, first_batch TEXT, calibration TEXT)""")
            columns = {col[1] for col in db.execute("PRAGMA table_info(launches)")}
            for name in ("first_batch", "calibration"):
                if name not in columns:
                    db.execute(f"ALTER TABLE launches ADD COLUMN {name} TEXT")
            # The optional scalar stays outside the hashed calibration payload.
            # Old writers use named columns and can keep writing after migration.
            if keep_loop and "training" not in columns:
                db.execute("ALTER TABLE launches ADD COLUMN training REAL")
            inserted = db.execute("""INSERT INTO launches
                          (timestamp, digest, steps, ranks, source, elapsed, predicted, failure, first_batch, calibration)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (time.time(), key, steps, group, origin, elapsed_seconds, predicted_seconds, failure,
                        json.dumps(batch) if batch is not None else None,
                        json.dumps(trial) if trial is not None else None))
            if keep_loop:
                db.execute("UPDATE launches SET training=? WHERE rowid=?", (training_seconds, inserted.lastrowid))
            db.execute("DELETE FROM launches WHERE rowid <= "
                       "(SELECT rowid FROM launches ORDER BY rowid DESC LIMIT 1 OFFSET ?)", (_LIMIT,))
        return True
    except (OSError, TypeError, ValueError, sqlite3.Error):
        return False


def _launch_window(db, key, now, max_age_seconds, *, profiles=True, observed=False, optional_profiles=False):
    """Return the newest contiguous rows and whether a clock gap hides earlier evidence."""
    # Omit unused payloads, also allowing ordinary reads of pre-calibration databases.
    trial = "calibration" if profiles else "NULL"
    if not _seconds(now):
        return None, False
    db.text_factory = lambda raw: raw.decode("ascii", "replace")
    extra = ""
    if observed or optional_profiles:
        db.execute("BEGIN")
        columns = {col[1] for col in db.execute("PRAGMA table_info(launches)")}
        if optional_profiles and "calibration" in columns:
            trial = "calibration"
        if observed and "training" in columns:
            extra = ", training"
    rows = db.execute(f"""SELECT ranks, source, elapsed, predicted, failure, steps, {trial}, first_batch, timestamp{extra}
                          FROM launches WHERE digest=? ORDER BY rowid DESC LIMIT ?""", (key, _LIMIT))
    current = []
    latest = now
    expired = False
    for row in rows:
        stamp = row[8]
        if not _seconds(stamp):
            return None, False
        # A timestamp predicate in SQL could skip an expired failure and
        # revive older evidence after a clock change. Never cross that gap.
        if stamp < now - max_age_seconds:
            expired = True
            continue
        if expired:
            # Older updates beyond the gap cannot be trusted, but subsequent
            # commits can build a new comparison without waiting for expiry.
            # A separate JSON file has no commit position in this window.
            return current, True
        if stamp > latest:
            return None, False
        group, source, elapsed, predicted, failure, steps = row[:6]
        if (source not in _SOURCES and source != "other" or type(steps) is not int or steps <= 0
                or not _seconds(elapsed) and not (failure is not None and elapsed == 0)
                or predicted is not None and not _seconds(predicted)
                or not isinstance(group, str) or _ranks([int(r) for r in group.split(",")]) != group):
            raise ValueError("Invalid launch record")
        current.append(row)
        latest = stamp
    return current, False


def _read_window(directory, key, now, max_age_seconds, **settings):
    # An inaccessible store (including a dangling link) might contain a
    # failure newer than the cache. Only a genuinely absent file is benign.
    try:
        (Path(directory) / _FILE).lstat()
    except FileNotFoundError:
        return [], False
    import sqlite3
    try:
        with closing(_connect(sqlite3, directory, write=False)) as db:
            return _launch_window(db, key, now, max_age_seconds, **settings)
    except sqlite3.Error as exc:
        raise OSError("Cannot read training history") from exc


def _worker_estimate(source, predicted, groups, group, root_costs):
    """A score prices external transfers. SQLite elapsed covers only formal workers.

    Keep stored values intact: the robust payback policy already adjusts its
    signed errors for this charge. History predictions are raw worker medians.
    """
    if not root_costs or predicted is None or source not in ("measured", "cache", "profiles"):
        return predicted
    worker = predicted - root_costs.get(groups[group][0], 0.)
    return worker if worker > 0 else None


def _repeated_miss(previous, group, elapsed, predicted):
    """Compare ratios across budgets for the same ordered device group."""
    if predicted is None:
        return False
    direction = 1 if elapsed >= 1.5 * predicted else -1 if elapsed <= .5 * predicted else 0
    repeated = bool(direction) and previous.get(group) == direction
    # A third matching miss is still drift, even after a new measurement.
    previous[group] = direction
    return repeated


def _decode_trial(encoded, group, expected, steps, repeats, probe_window_steps):
    """Require the complete candidate roster and the original probe shape."""
    if encoded is None:
        return None
    try:
        trial = _calibration(json.loads(encoded), group, probe_window_steps=probe_window_steps)
    except (TypeError, ValueError, RecursionError):
        return None
    if trial is None or [p["ranks"] for p in trial["candidates"]] != expected:
        return None
    if repeats is not None and (steps <= repeats or len(trial["candidates"][0]["step_seconds"]) != repeats + 1):
        return None
    return trial


def _calibration_samples(rows, groups, repeats, now, max_age_seconds, *, probe_window_steps=1,
                         error_steps=None, errors=None, root_costs=None, observed=False, after=0):
    """Collect fresh profiles and optionally signed, same-budget prediction errors.

    A failure or repeated same-direction bias starts a new evidence window.
    The optional errors dictionary is independent of the profile vote count.
    Cache hits are observations of forecast error, never new trial profiles.
    """
    trials, previous = [], {}
    expected = list(groups.values())

    def reset():
        trials.clear()
        if errors is not None:
            errors.clear()

    reset()
    for index, row in enumerate(rows, 1):
        group, source, elapsed, predicted, failure, steps, encoded = row[:7]
        if source in _NONVOTING and failure is None:
            continue
        stale = (failure is not None or not _seconds(elapsed) or (source not in _SOURCES and source != "other")
                 or type(steps) is not int or steps <= 0 or group not in groups)
        if stale or predicted is not None and not _seconds(predicted):
            reset()
            previous.clear()
            continue
        estimate = _worker_estimate(source, predicted, groups, group, root_costs)
        if _repeated_miss(previous, group, elapsed, estimate):
            reset()
            continue
        # A same-length veto cuts votes, costs and errors while preserving
        # the independent cross-length failure and drift checks above.
        if index <= after:
            continue
        if source != "measured" and not (errors is not None and source == "cache"):
            continue
        if source == "measured":
            trial = _decode_trial(encoded, group, expected, steps, repeats, probe_window_steps)
            if trial is None:
                reset()
                previous.clear()
                continue
        # The profile predates the job. Keep failures and drift above as
        # barriers, but never give an old profile a new lease at commit.
        if now is not None and now - row[8] + elapsed > max_age_seconds:
            continue
        if source == "measured":
            trials.append((steps, trial))
        include_loop = (observed and source == "measured" and len(row) > 9
                        and _seconds(row[9]) and row[9] <= elapsed and steps > 1)
        include_error = errors is not None and steps == error_steps and predicted is not None
        if not (include_loop or include_error):
            continue
        # An applied first-batch hint changes the job under observation.
        # Exclude it even when this launch does not request partition reuse.
        if len(row) > 7 and row[7] is not None:
            try:
                first = json.loads(row[7])
            except (TypeError, ValueError, RecursionError):
                continue
            if first is not None and (not _batch(first, len(groups[group])) or "reference" in first):
                continue
        if include_loop:
            trial["loop"] = dict(ranks=groups[group], training_seconds=row[9])
        if include_error:
            values = errors.setdefault(tuple(groups[group]), [])
            values.append(elapsed - predicted)
            del values[:-_WINDOW]
    return trials[-_WINDOW:]


def _independent_profiles(samples):
    return samples if len(samples) >= 2 else []


def _recent_calibrations(rows, groups, repeats, *, probe_window_steps=1):
    """Replay a preselected archive window without absolute timestamps."""
    return _independent_profiles(_calibration_samples(rows, groups, repeats, None, None,
                                                       probe_window_steps=probe_window_steps))


def _calibration_window(history_dir, key, steps, candidates, max_age_seconds, repeats=None, *,
                        probe_window_steps=1, root_costs=None, min_gain=.05):
    """Read complete trials in launch order, including intervening failures and drift."""
    if history_dir is None or not _valid_job(key, steps) or not _seconds(max_age_seconds):
        return {}, []
    try:
        candidates = list(candidates)
        groups = {_ranks(group): list(group) for group in candidates}
        if len(groups) != len(candidates) or len(groups) < 2:
            return {}, []
    except (TypeError, ValueError):
        return {}, []
    # A separate cost or preview lookup must respect the same training
    # veto as the combined lookup, even after a fresh measurement.
    _, samples = inspect_calibration_samples(
        history_dir, key, steps, candidates, repeats=repeats, max_age_seconds=max_age_seconds,
        min_gain=min_gain, cached_winner=None, reuse_first_batch=False,
        probe_window_steps=probe_window_steps, root_costs=root_costs)
    return groups, _independent_profiles(samples)


def calibration_profiles(history_dir, key, steps, candidates, *, repeats, max_age_seconds=3600,
                         probe_window_steps=1, root_costs=None, min_gain=.05):
    """Return two to five independent measured profiles, oldest first, or an empty list.

    Each (source_steps, calibration) pair covers the same ordered candidates
    and one cold plus repeats warm updates without wrapping the source data.
    """
    if type(repeats) is not int or not 3 <= repeats <= 100:
        return []
    return _calibration_window(history_dir, key, steps, candidates, max_age_seconds, repeats,
                               probe_window_steps=probe_window_steps, root_costs=root_costs, min_gain=min_gain)[1]


def _center_and_mad(values):
    center = median(values)
    return center, median(abs(x - center) for x in values)


def _estimate(trials, groups, fallback, steps, root_costs, schedule=None, *, probe_window_steps=1):
    """Project paired differences, retaining between-launch and within-launch noise."""
    lengths, records = zip(*trials)
    repeats = len(records[0]["candidates"][0]["step_seconds"]) - 1
    # Calibration length is independent of the formal training budget. Do
    # not extrapolate a wrapped trial to a workload with unseen steps.
    if steps > min(lengths) and min(lengths) <= repeats:
        return None
    costs, differences, margins = [], defaultdict(list), defaultdict(list)
    for trial in records:
        costs.append(trial["seconds"])
        projected = {}
        for group, p in zip(groups, trial["candidates"]):
            if len(p["step_seconds"]) != repeats + 1 or not _valid_windows(p["step_seconds"], probe_window_steps):
                return None
            extra = root_costs.get(p["ranks"][0], 0.)
            if type(extra) not in (int, float) or not 0 <= extra < 1e20:
                return None
            if schedule is None:
                cold, *warm = p["step_seconds"]
                typical, mad = _center_and_mad(warm)
                duration = extra + p["setup_seconds"] + cold + (steps - 1) * typical
                spread = (steps - 1) * mad
            else:
                projected_work, spread, _ = project(schedule, p["step_seconds"])
                duration = extra + p["setup_seconds"] + projected_work
            if not _seconds(duration):
                return None
            projected[group] = duration, spread
        base, spread = projected[fallback]
        for group, (duration, uncertainty) in projected.items():
            if group != fallback:
                differences[group].append(base - duration)
                margins[group].append(spread + uncertainty)

    candidates = []
    for group, gains in differences.items():
        gain, mad = _center_and_mad(gains)
        raw_margin = median(margins[group])
        # Repeated independent trials reduce the effect of within-trial
        # jitter. Keep the full between-trial MAD for persistent changes.
        # This is a budget heuristic, not a statistical confidence interval.
        upper = max(0., gain + mad + raw_margin / sqrt(len(trials)))
        if not upper < 1e20:
            return None
        candidates.append(dict(ranks=groups[group], median_saving_seconds=gain,
                               saving_mad_seconds=mad, raw_margin_seconds=raw_margin,
                               optimistic_saving_seconds=upper))
    cost, deviation = _center_and_mad(costs)
    return dict(runs=len(trials), source_steps=list(lengths), repeats=repeats,
                fallback_ranks=groups[fallback], candidates=candidates,
                median_probe_cost_seconds=cost, probe_cost_mad_seconds=deviation,
                probe_cost_seconds=max(min(costs), cost - deviation),
                saving_per_run_seconds=max(p["optimistic_saving_seconds"] for p in candidates))


def calibration_prior(history_dir, key, steps, candidates, *, fallback=None, root_costs=None, max_age_seconds=3600,
                      snapshot=None, schedule=None, probe_window_steps=1, min_gain=.05):
    """Estimate whether another calibration may pay off, never who should train.

    Compare a low estimate of probing cost with optimistic possible savings.
    Use only independent complete probes under the same device, shape, link
    and workload digest, even when their planned job lengths differed.
    """
    if root_costs is not None and not isinstance(root_costs, dict):
        return None
    if snapshot is None:
        groups, trials = _calibration_window(history_dir, key, steps, candidates, max_age_seconds,
                                              probe_window_steps=probe_window_steps, root_costs=root_costs,
                                              min_gain=min_gain)
    else:
        groups = {_ranks(group): list(group) for group in candidates}
        trials = snapshot
    if not trials:
        return None
    try:
        direct = (_ranks(fallback) if fallback is not None
                  else next((k for k, v in groups.items() if len(v) == 1), None))
        if direct not in groups or len(groups[direct]) != 1:
            return None
        return _estimate(trials, groups, direct, steps, root_costs or {}, schedule,
                         probe_window_steps=probe_window_steps)
    except (TypeError, ValueError):
        return None


def _partition(batches, min_gain):
    """Estimate a bounded first step only from independent, matching pairs."""
    controls = [b for b in batches if b and "reference" not in b][-_WINDOW:]
    if len(controls) < _MIN_RUNS:
        return dict(reason="insufficient_batches")
    base = controls[-1]["allocations"]
    if (len(base) != 2 or min(base) < 1 or not 8 <= sum(base) < 2**63
            or any(b["allocations"] != base or min(b["times_s"]) < 1.e-9 for b in controls)):
        return dict(reason="incompatible_batches")
    times = [b["times_s"] for b in controls]
    centers = [median(group) for group in zip(*times)]
    # A single noisy run must not reverse the direction of a transfer.
    slow = int(centers[0] < centers[1])
    if any(t[slow] <= t[1 - slow] for t in times[-_MIN_RUNS:]):
        return dict(reason="unstable_bottleneck")
    per_sample = [c / n for c, n in zip(centers, base)]
    total = sum(base)
    target = round(total * per_sample[1] / sum(per_sample))
    shift = min(total // 8, abs(base[0] - target), base[slow] - 1)
    sizes = base.copy()
    sizes[slow] -= shift
    sizes[1 - slow] += shift
    predicted = max(c * n for c, n in zip(per_sample, sizes))
    margin = max(min_gain * max(centers), sum(median(abs(t[i] - c) for t in times)
                                                for i, c in enumerate(centers)))
    if max(centers) - predicted <= margin or shift == 0:
        return dict(reason="uncertain_partition_gain")
    trials = [max(b["times_s"]) for b in batches if b and b.get("reference") == base
              and b["allocations"][slow] < base[slow] and min(b["times_s"]) >= 1.e-9]
    # A prediction never constitutes evidence of a successful transfer.
    # Reject this direction after two non-improvements, even if the
    # rounded proposal moved by a sample between runs.
    if len(trials) >= 2 and min(trials[-2:]) >= median(max(t) for t in times):
        return dict(reason="partition_not_faster")
    return dict(reason="stable_bottleneck", reference=base, allocations=sizes, runs=len(times),
                median_times_s=centers, estimated_compute_s=predicted, margin_s=margin)


def _control_rows(rows, steps):
    if steps is None:
        # Offline replays supply only same-budget controls in commit order.
        for row in rows:
            yield (*row, True, None, None)
    else:
        for row in reversed(rows):
            yield (*row[:5], row[7], row[5] == steps, row[8], row[6])


def _warm_single(groups, group, source, encoded, first_batch, steps, repeats, probe_window_steps):
    """Only a local probe of this very worker can precede a comparable launch."""
    if len(groups[group]) != 1:
        return False
    if source == "target":
        return encoded is None and first_batch is None
    if source != "measured" or steps is None:
        return False
    if first_batch is not None:
        try:
            batch = json.loads(first_batch)
        except (TypeError, ValueError, RecursionError):
            return False
        if not _batch(batch, 1) or "reference" in batch:
            return False
    trial = _decode_trial(encoded, group, list(groups.values()), steps, repeats, probe_window_steps)
    return trial is not None and len(trial["candidates"][0]["step_seconds"]) <= steps


def _history_veto(groups, observations, group, times, min_gain, root_costs):
    """A pair of slow reuses can retire its evidence, never elect a rival."""
    if len(times) < 2:
        return None
    pair = times[-2:]
    costs = root_costs or {}
    charge = costs.get(groups[group][0], 0.)
    own = observations.get(group, [])[-_WINDOW:]
    noise = max(_center_and_mad(pair)[1], _center_and_mad(own)[1] if own else 0.)
    best = veto = None
    for other, samples in observations.items():
        if group == other or len(samples) < _MIN_RUNS:
            continue
        center, mad = _center_and_mad(samples[-_WINDOW:])
        fee = costs.get(groups[other][0], 0.)
        total = center + fee
        margin = max(min_gain * total, mad + noise)
        if min(pair) + charge > total + margin and (best is None or total < best):
            best = total
            veto = dict(ranks=groups[group], last_seconds=pair, control_ranks=groups[other],
                        control_seconds=center, margin_seconds=margin)
            if root_costs:
                veto.update(root_cost_seconds=charge, control_root_cost_seconds=fee)
    return veto


def _clear_outputs(*outputs):
    for output in outputs:
        if output is not None:
            output.clear()


def _add_time(output, ranks, elapsed):
    values = output.setdefault(tuple(ranks), [])
    values.append(elapsed)
    del values[:-_WINDOW]


def _decision(groups, rows, min_gain, cached_winner=None, *, reuse_first_batch=False,
              steps=None, cached_at=None, root_costs=None, calibration_window=None,
              target_timings=None, repeats=None, probe_window_steps=1, target_cutoff=None,
              manual_timings=None, fallback_timings=None, strict_cache=False):
    failures = Counter()
    observations = defaultdict(list)
    profile_times = defaultdict(list)
    history_times = defaultdict(list)
    previous = {}
    first = {}
    batches = defaultdict(list)
    stale = barrier = veto = None
    observed = False
    _clear_outputs(target_timings, manual_timings, fallback_timings)

    def reset():
        observations.clear()
        profile_times.clear()
        history_times.clear()
        first.clear()
        batches.clear()
        _clear_outputs(target_timings, manual_timings, fallback_timings)

    for index, row in enumerate(_control_rows(rows, steps), 1):
        group, source, elapsed, predicted, failure, first_batch, same_budget, stamp, encoded = row
        if group not in groups:
            continue
        if failure is None and (not _seconds(elapsed) or predicted is not None and not _seconds(predicted)):
            continue
        # Keep the time floor separate from ranking, profiles and drift.
        # A complete measurement can reopen a window. An early acceptance
        # cannot reopen it or leave a sample behind an active barrier.
        if (target_timings is not None and failure is None and same_budget
                and (source == "measured" or source == "target" and not (stale or veto))
                and (target_cutoff is None or stamp - elapsed >= target_cutoff)
                and _warm_single(groups, group, source, encoded, first_batch, steps, repeats, probe_window_steps)):
            _add_time(target_timings, groups[group], elapsed)
        if source in _NONVOTING and failure is None:
            # Negative feedback only. A cold manual result for this device
            # starts a new window. Other devices cannot erase a slowdown.
            if (fallback_timings is not None and source == "fallback" and same_budget
                    and len(groups[group]) == 1
                    and (target_cutoff is None or stamp - elapsed >= target_cutoff)):
                _add_time(fallback_timings, groups[group], elapsed)
            continue
        estimate = _worker_estimate(source, predicted, groups, group, root_costs)
        if failure is not None or _repeated_miss(previous, group, elapsed, estimate):
            if failure is not None:
                if same_budget:
                    failures[group] += 1
                stale = "recent_failure"
                previous.clear()
            else:
                stale = stale or "prediction_drift"
            # Cut the window at the event itself. Keep subsequent healthy
            # controls even when the next probe runs at another budget.
            barrier = stamp
            reset()
            veto = None
            observed = False
            continue
        if source == "measured":
            # A new comparison can restore reuse. A budget fallback alone
            # cannot re-enable it, and repeated misses never reach here.
            stale = None
        if not same_budget:
            continue
        observed = True
        if source == "measured":
            profile_times.clear()
            history_times.clear()
            veto = None
        raw_batch = json.loads(first_batch) if first_batch is not None else None
        batch = _batch(raw_batch, len(groups[group]))
        if source == "profiles" and batch and "reference" not in batch:
            batch = None
        if batch:
            first[group] = batch
            if reuse_first_batch and (source != "history" or "reference" in batch):
                batches[group].append(batch)
        # Do not treat a run selected by this history as independent evidence.
        if batch and "reference" in batch:
            history_times.pop(group, None)
            continue
        if source == "profiles":
            profile_times[group].append(elapsed)
        elif source != "history":
            history_times.pop(group, None)
            observations[group].append(elapsed)
            # Manual controls can rebuild a comparison after a veto. Never
            # mix them with warm trials or automatic, possibly partial runs.
            if (source == "manual" and len(groups[group]) == 1
                    and (target_cutoff is None or stamp - elapsed >= target_cutoff)
                    and (first_batch is None or batch and "reference" not in raw_batch)):
                if manual_timings is not None:
                    _add_time(manual_timings, groups[group], elapsed)
                if fallback_timings is not None:
                    fallback_timings.pop(tuple(groups[group]), None)
            if veto and len(observations[group]) == _MIN_RUNS:
                fresh = [groups[k] for k, values in observations.items() if len(values) >= _MIN_RUNS]
                if len(fresh) >= 2 and any(len(ranks) == 1 for ranks in fresh):
                    veto = None
        elif predicted is None:
            # A different projected length is not a comparable forecast.
            history_times.pop(group, None)
        elif not stale and not veto:
            history_times[group].append(elapsed)
            veto = _history_veto(groups, observations, group, history_times[group], min_gain, root_costs)
            if veto:
                barrier = stamp
                if calibration_window is not None:
                    # Preserve commit order even with identical timestamps.
                    calibration_window["after"] = index
                reset()
                observed = False

    summary = []
    for group, ranks in groups.items():
        samples = observations[group][-_WINDOW:]
        if samples or failures[group]:
            center = median(samples) if samples else None
            deviation = median(abs(t - center) for t in samples) if samples else None
            summary.append(dict(ranks=ranks, runs=len(samples), failures=failures[group],
                                median_seconds=center, mad_seconds=deviation, first_batch=first.get(group)))
            if root_costs:
                summary[-1]["root_cost_seconds"] = root_costs.get(ranks[0], 0.)
            if reuse_first_batch and len(ranks) == 2:
                summary[-1]["partition"] = _partition(batches[group], min_gain)
    if veto:
        stale = "contrary_training_times"
    if stale:
        _clear_outputs(target_timings, manual_timings, fallback_timings)
    reason = "insufficient_evidence" if observed or failures else "no_history"
    decision = dict(invalidate=bool(stale), reason=stale or reason,
                    observations=summary, recommended_ranks=None)
    if veto:
        decision["history_veto"] = veto
    # A successful comparison in a different directory cannot rehabilitate
    # a raw file written before the failure or drift. Leave files untouched.
    if cached_winner is not None and barrier is not None and (not _seconds(cached_at) or cached_at <= barrier):
        decision["discard_cache"] = True
        cached_winner = None

    def projected(row):
        return row["median_seconds"] + row.get("root_cost_seconds", 0.)

    # Repeated real slowdowns can disqualify a profile without ever
    # turning a profile-selected launch into a vote for a different group.
    for group, times in profile_times.items():
        if len(times) < 2:
            continue
        controls = [row for row in summary if row["runs"] >= 2 and row["ranks"] != groups[group]]
        charge = (root_costs or {}).get(groups[group][0], 0.)
        for control in sorted(controls, key=projected):
            center = projected(control)
            margin = max(min_gain * center, control["mad_seconds"])
            if min(times[-2:]) + charge > center + margin:
                decision.setdefault("profile_vetoes", []).append(dict(
                    ranks=groups[group], last_seconds=times[-2:], control_ranks=control["ranks"],
                    control_seconds=control["median_seconds"], margin_seconds=margin))
                if root_costs:
                    decision["profile_vetoes"][-1].update(
                        root_cost_seconds=charge, control_root_cost_seconds=control["root_cost_seconds"])
                if not strict_cache and groups[group] == cached_winner:
                    # An ordinary cache hit must not bypass this group's
                    # veto or block an independent historical winner. The
                    # strict path still needs the raw row to check agreement.
                    decision["discard_cache"] = True
                    cached_winner = None
                break
    eligible = [item for item in summary if item["runs"] >= _MIN_RUNS]
    if stale or len(eligible) < 2 or not any(len(item["ranks"]) == 1 for item in eligible):
        return decision
    best = min(eligible, key=projected)
    # A partial sample can veto, but never win, a historical comparison.
    if any(0 < item["runs"] < _MIN_RUNS and projected(item) < projected(best) for item in summary):
        decision["reason"] = "faster_partial_history"
        return decision
    # Do not displace the winner of a complete, valid probe comparison until
    # it too has enough real launches. Wall times and projections differ in scope.
    if cached_winner is not None and not any(item["ranks"] == cached_winner for item in eligible):
        decision["reason"] = "insufficient_cached_winner_history"
        return decision
    for other in eligible:
        if other is best:
            continue
        saving = projected(other) - projected(best)
        if saving <= max(min_gain * projected(other), best["mad_seconds"] + other["mad_seconds"]):
            decision["reason"] = "uncertain_gain"
            return decision
    decision.update(reason="historical_gain", recommended_ranks=best["ranks"])
    return decision


def _controls(window, groups, steps, min_gain, cached_winner, cached_at, reuse_first_batch, now, max_age_seconds,
              root_costs=None, calibration_window=None, *, target_timings=None, repeats=None, probe_window_steps=1,
              manual_timings=None, fallback_timings=None, strict_cache=False):
    rows, gap = window
    # Recheck cache age at the history snapshot, including a clock change
    # between the two reads. Never expose wall-clock timestamps in reports.
    expired = cached_winner is not None and cached_at is not None and (
        not _seconds(cached_at) or not 0 <= now - cached_at <= max_age_seconds)
    discard = expired or (gap and cached_winner is not None)
    current = _decision(groups, rows, min_gain, None if discard else cached_winner,
                        reuse_first_batch=reuse_first_batch, steps=steps, cached_at=cached_at,
                        root_costs=root_costs, calibration_window=calibration_window,
                        target_timings=target_timings, repeats=repeats, probe_window_steps=probe_window_steps,
                        target_cutoff=now - max_age_seconds, manual_timings=manual_timings,
                        fallback_timings=fallback_timings, strict_cache=strict_cache)
    if discard:
        current["discard_cache"] = True
        if gap and not rows:
            current.update(invalidate=True, reason="history_clock_rollback")
    return current


def inspect(history_dir, key, steps, candidates, *, max_age_seconds=3600, min_gain=.05, cached_winner=None,
            reuse_first_batch=False, cached_at=None, root_costs=None, target_timings=None,
            repeats=None, probe_window_steps=1, manual_timings=None, fallback_timings=None, strict_cache=False):
    """Summarize matching launches. A recommendation compares observed groups only."""
    _clear_outputs(target_timings, manual_timings, fallback_timings)
    empty = dict(invalidate=False, reason="no_history", observations=[], recommended_ranks=None)
    if history_dir is None or not _valid_job(key, steps) or not _seconds(max_age_seconds):
        return empty
    try:
        groups = {_ranks(ranks): list(ranks) for ranks in candidates}
        now = time.time()
        window = _read_window(history_dir, key, now, max_age_seconds,
                              profiles=False, optional_profiles=target_timings is not None)
        if window[0] is None:
            return dict(empty, invalidate=True, reason="history_clock_rollback")
        return _controls(window, groups, steps, min_gain, cached_winner, cached_at, reuse_first_batch,
                         now, max_age_seconds, root_costs, target_timings=target_timings,
                         repeats=repeats, probe_window_steps=probe_window_steps,
                         manual_timings=manual_timings, fallback_timings=fallback_timings, strict_cache=strict_cache)
    except (ImportError, OSError, TypeError, ValueError, RecursionError):
        _clear_outputs(target_timings, manual_timings, fallback_timings)
        return dict(empty, invalidate=True, reason="history_unavailable")


def inspect_calibration_samples(history_dir, key, steps, candidates, *, repeats, max_age_seconds,
                                min_gain, cached_winner, reuse_first_batch, probe_window_steps=1, cached_at=None,
                                errors=None, root_costs=None, observed=False, target_timings=None,
                                manual_timings=None, fallback_timings=None, strict_cache=False):
    """Read controls and complete, fresh trials from the same SQLite snapshot.

    A failed read must not look like a lack of contrary observations followed
    by a successful, independent read of the calibrations. A single trial can
    inform probe admission only. Require _independent_profiles before voting.
    For local singleton probes the optional target_timings output holds up
    to five recent formal worker times per group, excluding selection and
    external root costs. Early acceptance contributes only to this output.
    manual_timings contains only explicitly fixed singleton launches at
    this horizon, from the same window and with the same duration bounds.
    fallback_timings can only withdraw an interval preference. These runs
    never count toward the independent controls or the calibration history.
    """
    _clear_outputs(errors, target_timings, manual_timings, fallback_timings)
    empty = dict(invalidate=False, reason="no_history", observations=[], recommended_ranks=None)
    try:
        groups = {_ranks(group): list(group) for group in candidates}
        now = time.time()
        rows, gap = _read_window(history_dir, key, now, max_age_seconds, observed=observed)
        if rows is None:
            return dict(empty, invalidate=True, reason="history_clock_rollback"), []
        window = {}
        current = _controls((rows, gap), groups, steps, min_gain, cached_winner, cached_at, reuse_first_batch,
                            now, max_age_seconds, root_costs, window, target_timings=target_timings,
                            repeats=repeats, probe_window_steps=probe_window_steps,
                            manual_timings=manual_timings, fallback_timings=fallback_timings, strict_cache=strict_cache)
        if current["invalidate"]:
            return current, []
        samples = _calibration_samples(reversed(rows), groups, repeats, now, max_age_seconds,
                                        probe_window_steps=probe_window_steps, error_steps=steps, errors=errors,
                                        root_costs=root_costs, observed=observed, **window)
        return current, samples
    except (ImportError, OSError, TypeError, ValueError, RecursionError):
        _clear_outputs(errors, target_timings, manual_timings, fallback_timings)
        return dict(empty, invalidate=True, reason="history_unavailable"), []


def inspect_with_calibrations(history_dir, key, steps, candidates, *, repeats, max_age_seconds,
                              min_gain, cached_winner, reuse_first_batch, age_from_probe=False, probe_window_steps=1,
                              cached_at=None, root_costs=None, target_timings=None, manual_timings=None,
                              fallback_timings=None, strict_cache=False):
    """Return controls, eligible profile votes and optionally single-trial costs."""
    current, samples = inspect_calibration_samples(
        history_dir, key, steps, candidates, repeats=repeats, max_age_seconds=max_age_seconds,
        min_gain=min_gain, cached_winner=cached_winner, reuse_first_batch=reuse_first_batch,
        probe_window_steps=probe_window_steps, cached_at=cached_at, root_costs=root_costs,
        target_timings=target_timings, manual_timings=manual_timings,
        fallback_timings=fallback_timings, strict_cache=strict_cache)
    costs = [(length, trial["seconds"]) for length, trial in samples] if age_from_probe else []
    return current, _independent_profiles(samples), costs
