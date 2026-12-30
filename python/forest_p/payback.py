"""Compare end-to-end costs of two ordered, quality-matched training series.

The caller times whole commands and pairs the same jobs using stable IDs.
This module needs neither PyTorch nor a device. Run `python -m forest_p.payback FILE`
with a JSON object containing baseline and candidate arrays of Run fields.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import median
from typing import Iterable


__all__ = ["Run", "compare_runs"]


def _number(value, name, *, minimum=None, positive=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"Invalid {name}")
    return float(value)


@dataclass(frozen=True)
class Run:
    """A completed launch. wall_seconds includes selection, validation and exit.

    Use the same job_id for identical input, initialization and training work
    across the two series. Include the repetition index in otherwise equal IDs.
    source is the actual route, e.g. manual, measured, cache, history or budget.
    """

    job_id: str
    wall_seconds: float
    validation_loss: float
    steps: int
    source: str = field(default="manual", kw_only=True)
    selection_seconds: float = field(default=0., kw_only=True)

    def __post_init__(self):
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise ValueError("A nonempty job_id is required")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Expected a positive number of completed steps")
        _number(self.wall_seconds, "wall_seconds", positive=True)
        _number(self.selection_seconds, "selection_seconds", minimum=0)
        if self.selection_seconds > self.wall_seconds:
            raise ValueError("Selection exceeds the whole launch")
        _number(self.validation_loss, "validation_loss")
        if not isinstance(self.source, str) or self.source not in (
            "manual", "budget", "cache", "history", "profiles", "measured", "load", "checkpoint", "only_device"
        ):
            raise ValueError("Expected a completed device selection or manual run")


def _costs(runs, setup):
    by_source = Counter(r.source for r in runs)
    return dict(setup_seconds=setup, selection_seconds=math.fsum(r.selection_seconds for r in runs),
                total_seconds=math.fsum([setup, *(r.wall_seconds for r in runs)]),
                sources=dict(by_source))


def _gap(reference, actual):
    # Treat one ULP as a tie, e.g. a .1 s launch plus .2 s setup versus .3 s.
    delta = reference - actual
    if abs(delta) <= math.ulp(max(reference, actual)):
        return 0., 0.
    return delta, _number(-100 * (delta / reference), "elapsed gap")


def compare_runs(baseline: Iterable[Run], candidate: Iterable[Run], *, tolerance: float = .0002,
                 target_loss: float | None = None, baseline_setup_seconds: float = 0.,
                 candidate_setup_seconds: float = 0.) -> dict:
    """Compare paired jobs in order. A positive saving means the candidate is faster.

    By default require identical completed step counts and validation losses
    within tolerance for each pair. With target_loss both final losses must
    reach that threshold, and step counts may differ. Neither mode infers
    first-hit times. Include extra one-time costs only in the setup arguments.
    Per-job gaps exclude setup. Prefix and total comparisons include it once.
    """
    baseline, candidate = tuple(baseline), tuple(candidate)
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Expected two nonempty series of equal length")
    if not all(isinstance(r, Run) for seq in (baseline, candidate) for r in seq):
        raise ValueError("Each completed job must be a Run")
    tolerance = _number(tolerance, "tolerance", minimum=0)
    if target_loss is not None:
        target_loss = _number(target_loss, "target_loss")
    base_setup = _number(baseline_setup_seconds, "baseline_setup_seconds", minimum=0)
    other_setup = _number(candidate_setup_seconds, "candidate_setup_seconds", minimum=0)
    # Accumulate exact input values in constant space per prefix. Converting
    # only each displayed total avoids drift across long sequences of jobs.
    base_time, other_time = Fraction(base_setup), Fraction(other_setup)
    first = since = None
    seen, trajectory, gaps = set(), [], []
    for index, (a, b) in enumerate(zip(baseline, candidate, strict=True), 1):
        if a.job_id != b.job_id or a.job_id in seen:
            raise ValueError(f"Job {index} has a duplicate or unmatched job_id")
        seen.add(a.job_id)
        difference = _number(abs(a.validation_loss - b.validation_loss), "validation difference")
        if target_loss is None:
            if a.steps != b.steps or difference > tolerance:
                raise ValueError(f"Job {index} has unequal steps or mismatched validation losses")
        elif max(a.validation_loss, b.validation_loss) > target_loss:
            raise ValueError(f"Job {index} missed the validation target")
        base_time += Fraction(a.wall_seconds)
        other_time += Fraction(b.wall_seconds)
        try:
            left, right = float(base_time), float(other_time)
        except OverflowError as exc:
            raise ValueError("Non-finite series duration") from exc
        saved, gap = _gap(left, right)
        per_run, per_gap = _gap(float(a.wall_seconds), float(b.wall_seconds))
        gaps.append(per_gap)
        if saved > 0:
            first = first or index
            since = since or index
        else:
            since = None
        trajectory.append(dict(job_id=a.job_id, runs=index, validation_difference=difference,
                               baseline_seconds=left, candidate_seconds=right,
                               job_saving_seconds=per_run, job_gap_percent=per_gap,
                               cumulative_saving_seconds=saved, cumulative_gap_percent=gap))
    return dict(runs=len(baseline), baseline=_costs(baseline, base_setup), candidate=_costs(candidate, other_setup),
                quality=dict(mode="fixed_steps" if target_loss is None else "target",
                             target_loss=target_loss, tolerance=tolerance if target_loss is None else None,
                             max_loss_difference=max(v["validation_difference"] for v in trajectory)),
                total_saving_seconds=saved, total_gap_percent=gap,
                median_job_gap_percent=_number(median(gaps), "median gap"), worst_job_gap_percent=max(gaps),
                first_positive_run=first, positive_since_run=since, ahead_at_end=since is not None,
                trajectory=trajectory)


def _object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Matched baseline and candidate runs as JSON")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.file.read_text(encoding="utf-8"), object_pairs_hook=_object)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        for name in ("baseline", "candidate"):
            rows = data.get(name)
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"Expected a list of runs for {name}")
            data[name] = [Run(**row) for row in rows]
        result = compare_runs(**data)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
