"""Validate the finite-plan study using just the Python standard library."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import measure_finite_switch as study

FIXED = ("cpu", "mps", "torch-cpu", "torch-mps")
AUTO = ("zero", "interval", "probe")
DEVICES = ("mps", "cpu")
SCHEDULE = dict(indices=[0, 1, 6, 7], classes=[0, 0, 1, 2], counts=[6, 11, 7], covered=True, distinct=3)
PREFIX = dict(indices=[0, 1, 2, 3], classes=[0, 0, 0, 0], counts=[6], covered=True, distinct=1)
HINT = dict(cursor=6, remaining=dict(steps=18, counts=[0, 11, 7], distinct=2))
LIMIT = 0.0002
DIFFS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj
    def invalid(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def verify_identity(row, cell, arm, seed, versions):
    require(row["cell"] == cell and row["arm"] == arm and row["seed"] == seed
            and row["threads"] == int(cell[-1]) and row["versions"] == versions,
            "Condition, seed, CPU thread count or runtime changed")
    require(finite(row["seconds"]) and 0 < row["seconds"] < 310, "Missing wall time")


def verify_controls(detail, known=None):
    """Recompute the two-device interval decision from the recorded manual timings."""
    require(detail["requested"] == "interval" and detail["default_ranks"] == [0]
            and detail["selected_ranks"] in ([0], [1]) and detail["root_cost_seconds"] == 0.,
            "Wrong cost policy")
    controls = detail["controls"]
    if known is not None:
        require(controls == known, "Manual observations changed across cells or during holdout")
    if not controls:
        require(detail["reason"] == "insufficient_controls" and detail["selected_ranks"] == [0],
                "Using unobserved evidence")
        return
    require(len(controls) == 2, "Missing a manual device")
    for rank, row in enumerate(controls):
        sample = row["last_seconds"]
        require(row["ranks"] == [rank] and row["runs"] == 2 and len(sample) == 2
                and all(finite(x) and x > 0 for x in sample), "Expected two observations per device")
        center = median(sample)
        require((row["min_seconds"], row["median_seconds"], row["max_seconds"], row["mad_seconds"]) ==
                (min(sample), center, max(sample), median(abs(x-center) for x in sample)),
                "Interval endpoints or spread changed")
    candidate = min(range(2), key=lambda i: controls[i]["median_seconds"])
    other = 1 - candidate
    rival = controls[other]["min_seconds"]
    gain = rival - controls[candidate]["max_seconds"]
    threshold = 0.05 * rival
    recent = detail["recent_fallback_seconds"]
    require(len(recent) <= 2 and all(finite(x) and x > 0 for x in recent), "Invalid fallback history")
    reason = "separated_controls"
    if gain <= threshold:
        reason = "uncertain_controls"
    elif len(recent) == 2 and rival - min(recent) <= threshold:
        reason = "fallback_slowdown"
    require(detail["candidate_ranks"] == [candidate] and detail["competing_ranks"] == [other]
            and detail["saving_seconds"] == gain and detail["required_seconds"] == threshold,
            "Incorrect interval calculation")
    # Neither of the two manual samples per rank can be outvoted by an
    # interval launch. No full trial is ever written to this history.
    require(detail["reason"] == reason, "Incorrect interval decision")
    require(detail["selected_ranks"] == ([candidate] if detail["reason"] == "separated_controls" else [0]),
            "Contradictory fallback")


def check_snapshots(data):
    snapshots = data["snapshots"]
    require(len(snapshots) == len(study.CELLS)+2 and snapshots[0]["before"] == study.digest({}),
            "Measurements must begin without history")
    keys, observations = {}, {}
    for number, snap in enumerate(snapshots):
        require(is_hash(snap["before"]) and snap["before"] == snap["after"], "Preview changed the history files")
        if number:
            require(snap["before"] != snapshots[number-1]["after"], "Missing history writes")
        require(list(snap["previews"]) == list(study.CELLS), "Missing isolation preview")
        for i, cell in enumerate(study.CELLS):
            item = snap["previews"][cell]
            verify_identity(item, cell, "inspect", study.SEEDS[0], data["versions"])
            d = item["decision"]
            require(is_hash(d["key"]) and keys.setdefault(cell, d["key"]) == d["key"]
                    and d["probes"] == 0 and d["write"] is None and d["schedule"] == SCHEDULE
                    and d["source"] == "budget" and d["seconds"] == 0., "Previewed a different route")
            detail = d["controls"]
            if i >= number:
                require(d["history"] == "no_history", "Timing leaked to an unseen shape or thread count")
                verify_controls(detail, [])
            else:
                require(d["history"] == "insufficient_evidence" and detail["controls"],
                        "Manual history not isolated from trial profiles")
                verify_controls(detail, observations.setdefault(cell, detail["controls"]))
                if number <= len(study.CELLS):
                    require(not detail["recent_fallback_seconds"], "Fallback timing before the first holdout")
    require(len(set(keys.values())) == len(study.CELLS), "Different cases shared a history key")
    return keys, observations


def verify_timeline(data, cell, controls):
    """Bound worker times by their source processes and track the rolling pair."""
    for rank, control in enumerate(controls):
        bounds = [r["seconds"] for r in data["controls"][cell] if r["device"] == DEVICES[rank]]
        require(all(t < bound for t, bound in zip(control["last_seconds"], bounds, strict=True)),
                "A control exceeds its entire launch")
    candidate = min(range(2), key=lambda rank: controls[rank]["median_seconds"])
    runs = [b["runs"][cell]["interval"] for b in data["blocks"]]
    final = data["snapshots"][-1]["previews"][cell]
    bounds, previous = [], []
    for row in [*runs, final]:
        recent = row["decision"]["controls"]["recent_fallback_seconds"]
        require(len(recent) == len(bounds) and recent[:len(previous)] == previous
                and all(t < wall for t, wall in zip(recent, bounds, strict=True)),
                "Fallback timing does not match the preceding decisions")
        if row["arm"] == "inspect":
            break
        if row["device"] == DEVICES[candidate]:
            previous = recent[-1:]
            bounds = [*bounds[-1:], row["seconds"]]
        else:
            previous = recent


def verify_job(row, cell, arm, seed, versions, keys, observations, *, collect=False):
    verify_identity(row, cell, arm, seed, versions)
    d, device = row["decision"], row["device"]
    require(device in DEVICES and finite(d["seconds"]) and finite(row["check_seconds"])
            and d["seconds"] >= 0 and row["check_seconds"] > 0
            and d["seconds"]+row["check_seconds"] < row["seconds"], "Overlapping or missing costs")
    source = {"zero": "budget", "interval": "budget", "probe": "measured", "resume": "checkpoint"}
    expected = "torch" if arm.startswith("torch-") else source.get(arm, "manual")
    schedule = None if expected in ("torch", "checkpoint") else PREFIX if arm == "begin" else SCHEDULE
    require(d["source"] == expected and d["schedule"] == schedule
            and d["probes"] == (2 if arm == "probe" else 0), "Wrong plan, source or probe count")
    if expected == "torch":
        require(d["seconds"] == 0., "A fixed PyTorch baseline cannot calibrate")
    if arm in AUTO:
        require(d["seconds"] > 0., "Missing selection time")
    if arm in FIXED:
        require(device == arm.split("-")[-1], "Fixed device changed")
    if arm == "zero":
        require(device == "mps", "Unexpected default device")
    if collect or arm == "interval":
        require(d["key"] == keys[cell] and d["write"] == dict(status="recorded", reason="committed",
                full_calibration=False), "Timing not recorded against the intended key")
    else:
        require(d["key"] is None and d["history"] is None and d["write"] is None, "Contaminated comparison")
    if arm == "interval":
        verify_controls(d["controls"], observations[cell])
        require(d["controls"]["selected_ranks"] == [DEVICES.index(device)]
                and d["history"] == "insufficient_evidence", "Trained on the wrong device")
    else:
        require(d["controls"] is None, "Unexpected interval evidence")
    require(row["hint"] == (HINT if arm == "resume" else None)
            and row["resumed"] == (6 if arm == "resume" else 0), "Skipped or repeated initial steps")
    if arm in ("begin", "resume"):
        require(device == ("cpu" if cell.startswith("short") else "mps"), "Checkpoint device changed")
    steps = 6 if arm == "begin" else 24
    counts = study.decoder.token_counts(steps=steps, lengths=study.settings(cell)[0], batch_size=32)
    check = row["check"]
    require(check["quality_ok"] is True and check["normalization"] == "tokens"
            and check["steps"] == check["optimizer_steps"] == steps and row["counts"] == counts
            and len(row["losses"]) == steps, "Mismatched work, labels or optimizer steps")
    require(all(finite(check[k]) and 0 <= check[k] <= LIMIT for k in DIFFS)
            and check["max_scheduler_difference"] is None
            and all(finite(x) and x > 0 for x in [row["validation"], *row["losses"]]),
            "Invalid training result or failed reference check")


def check_restarts(data, check):
    require(list(data["restarts"]) == list(study.CELLS), "Missing recovery scenario")
    results = {}
    for cell, row in data["restarts"].items():
        other = ("short" if cell.startswith("long") else "long")+cell[-2:]
        for arm in ("begin", "resume"):
            check(row[arm], cell, arm, study.RESTART_SEED)
        verify_identity(row["reject"], other, "reject", study.RESTART_SEED, data["versions"])
        require(row["reject"]["denied"] == ["preview", "run"] and is_hash(row["before"])
                and row["before"] == row["after"] != study.digest({}), "Rejected restore modified a checkpoint")
        begin, resume = row["begin"], row["resume"]
        require(begin["losses"] == resume["losses"][:6] and begin["counts"] == resume["counts"][:6],
                "Committed prefix changed on resume")
        results[cell] = dict(device=begin["device"], seconds=resume["seconds"],
                             max_reference_gap=max(resume["check"][k] for k in DIFFS))
    return results


def verify(data, wheel=None):
    require(data["complete"] is True and data["sha256"] == study.digest(
            {k: v for k, v in data.items() if k != "sha256"}), "Incomplete or modified recording")
    require(all(data.get(k) == v for k, v in study.protocol().items())
            and is_hash(data["wheel_sha256"]) and data["versions"]["engine"] == "0.5.0.dev54"
            and isinstance(data["versions"]["torch"], str) and data["versions"]["torch"], "Unexpected setup")
    if wheel is not None:
        require(study.file_digest(wheel) == data["wheel_sha256"], "This is a different wheel")
    keys, observations = check_snapshots(data)
    jobs = []

    def check(row, cell, arm, seed, **kwargs):
        verify_job(row, cell, arm, seed, data["versions"], keys, observations, **kwargs)
        jobs.append(row)

    require(list(data["controls"]) == list(study.CELLS) and len(data["blocks"]) == len(study.SEEDS),
            "Missing collection or held-out block")
    for cell, controls in data["controls"].items():
        for i, (row, (seed, arm)) in enumerate(zip(controls, study.CONTROL, strict=True)):
            check(row, cell, arm, seed, collect=True)
            require(row["decision"]["history"] == ("insufficient_evidence" if i else "no_history"),
                    "Incorrect evidence on manual launch")
    spreads = []
    for i, (seed, block) in enumerate(zip(study.SEEDS, data["blocks"], strict=True)):
        require(block["seed"] == seed and list(block["runs"]) == study.groups(i), "Changed order or seed")
        for cell, runs in block["runs"].items():
            require(list(runs) == study.order(i, cell) and set(runs) == set(FIXED+AUTO), "Missing or reordered run")
            for arm, row in runs.items():
                check(row, cell, arm, seed)
            for column in zip(*([r["validation"], *r["losses"]] for r in runs.values()), strict=True):
                spreads.append(max(column)-min(column))
            require(max(spreads) <= LIMIT, "Loss spread exceeds the common threshold")
    for cell in study.CELLS:
        verify_timeline(data, cell, observations[cell])
    restarts = check_restarts(data, check)
    totals = {cell: summarize(data, cell) for cell in study.CELLS}
    return dict(passed=True, versions=data["versions"], wheel_sha256=data["wheel_sha256"], cells=totals,
                controls=16, comparisons=len(data["blocks"])*len(study.CELLS)*len(study.ARMS),
                training_launches=len(jobs), read_only_previews=sum(len(s["previews"]) for s in data["snapshots"]),
                preview_seconds=math.fsum(r["seconds"] for s in data["snapshots"] for r in s["previews"].values()),
                rejected_restores=len(restarts), restarts=restarts,
                max_spread=max(spreads), max_reference_gap={k: max(r["check"][k] for r in jobs) for k in DIFFS})


def summarize(data, cell):
    rows = [block["runs"][cell] for block in data["blocks"]]
    best = [min(FIXED, key=lambda k: row[k]["seconds"]) for row in rows]
    baseline = [r[k]["seconds"] for r, k in zip(rows, best, strict=True)]
    # A different winning device can be immaterial at the roadmap's 5% target.
    near_ties = 0
    for row in rows:
        times = [min(row[d]["seconds"], row["torch-"+d]["seconds"]) for d in DEVICES]
        near_ties += max(times) <= 1.05 * min(times)
    acquire = math.fsum(r["seconds"] for r in data["controls"][cell])
    totals = {arm: math.fsum(r[arm]["seconds"] for r in rows) for arm in study.ARMS}
    by_route = {}
    for arm in AUTO:
        gaps = [100*(r[arm]["seconds"]/b-1) for r, b in zip(rows, baseline, strict=True)]
        matches = sum(row[arm]["device"] == k.split("-")[-1] for row, k in zip(rows, best, strict=True))
        within = sum(r[arm]["seconds"] <= 1.05*b for r, b in zip(rows, baseline, strict=True))
        by_route[arm] = dict(seconds=totals[arm], median_pct=median(gaps), worst_pct=max(gaps), matches=matches,
                             within_five_pct=within,
                             devices=dict(Counter(r[arm]["device"] for r in rows)),
                             selection_seconds=math.fsum(r[arm]["decision"]["seconds"] for r in rows))
    return dict(total_seconds=totals, fastest=best, near_ties=near_ties, fastest_seconds=math.fsum(baseline),
                acquisition_seconds=acquire,
                with_acquisition_seconds=acquire+totals["interval"],
                vs_zero_with_acquisition_seconds=acquire+totals["interval"]-totals["zero"],
                interval_reasons=dict(Counter(r["interval"]["decision"]["controls"]["reason"] for r in rows)),
                automatic=by_route)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    try:
        result = verify(read(args.check), args.wheel)
    except (ValueError, OSError, KeyError, IndexError, TypeError, OverflowError) as error:
        parser.error(f"Unable to verify recording: {error}")
    print(json.dumps(result, indent=2, allow_nan=False))
