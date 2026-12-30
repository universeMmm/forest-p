"""Bound history writes for the archived Qwen queue using hypothetical CPU readings."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import _offline_package
from benchmarks.summarize_qwen_trials import _load


_PACKAGE = Path(__file__).resolve().parents[1] / "python/forest_p/__init__.py"


def _eligible(seeds, before, after):
    # The same missing observation closes the first batch and opens the next.
    return {middle: [seed for seed, end in zip(seeds, (before, after), strict=True)
                     if middle == end and middle in ("clear", "busy")]
            for middle in ("clear", "busy", "uncertain", "unavailable")}


def _scope(records):
    serial = []
    fixed = dict(single=0, parallel=0)
    unchanged = 0
    for row in records:
        history = row["execution"]["history"]
        if len(history["outcomes"]) == 1:
            fixed["single" if len(row["seeds"]) == 1 else "parallel"] += 1
            unchanged += history["batches"]
            continue
        load = history["cpu_load"]
        before, after = load["before"]["status"], load["after"]["status"]
        choices = _eligible(row["seeds"], before, after)
        counts = [len(seeds) for seeds in choices.values()]
        serial.append(dict(label=row["launch_label"], seeds=row["seeds"], before=before, after=after,
                           recorded=history["batches"], minimum=min(counts), maximum=max(counts),
                           eligible_seeds_by_middle=choices))
    # Missing readings from different submissions are unconstrained by each other.
    totals = {k: unchanged + sum(r[k] for r in serial) for k in ("recorded", "minimum", "maximum")}
    return dict(batches=sum(fixed.values()) + 2 * len(serial), **totals,
                unchanged=dict(**fixed, recorded=unchanged), serial=serial)


def replay(data):
    """Verify the original plans, runs and writes before considering any missing data."""
    with _offline_package(_PACKAGE):
        from benchmarks.check_qwen_queue import replay as verify

        verify(data)
    queue, controls = [_scope(r for r in data["records"] if r["directory"] == directory)
                       for directory in ("history", "controls")]
    combined = {k: queue[k] + controls[k] for k in ("batches", "recorded", "minimum", "maximum")}
    at_risk = [r["label"] for group in (queue, controls) for r in group["serial"]
               if r["recorded"] > r["minimum"]]
    return dict(scope="Fixed archived schedules. Intermediate readings are hypothetical. "
                      "Bounds cover eligible batch writes only. No performance gain was measured.",
                queue=queue, controls=controls, combined=combined, same_endpoints_at_risk=at_risk)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("qwen-queue-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
