"""Optional cost projections for a single, already constructed plan."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, ulp


@dataclass(frozen=True)
class Payback:
    """Compare auto with single-device or same-process serial work.

    repetitions counts whole equivalent submissions, including the next one.
    acquisition_seconds is the total extra time spent obtaining timings.
    Use zero for history collected entirely from required work. Count any
    incremental per-submission overhead outside recorded batch times in
    overhead_seconds. Neither input affects scheduling or starts a trial.
    """
    repetitions: int
    acquisition_seconds: float
    baseline: str = "single"
    overhead_seconds: float = 0.

    def __post_init__(self):
        if type(self.repetitions) is not int or not 1 <= self.repetitions < 2 ** 53:
            raise ValueError("repetitions must be a positive integer below 2**53")
        for name in ("acquisition_seconds", "overhead_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value < 1e20:
                raise ValueError(f"{name} must be a nonnegative duration below 1e20")
        if type(self.baseline) is not str or self.baseline not in ("single", "series"):
            raise ValueError("baseline must be 'single' or 'series'")


def _projection(request, baseline, selected):
    # Work from the displayed decimal durations. A relative tolerance
    # applied after multiplication could erase many whole submissions.
    cost = Fraction(str(request.acquisition_seconds))
    saving = Fraction(str(baseline)) - Fraction(str(selected)) - Fraction(str(request.overhead_seconds))
    if abs(saving) <= 2 * max(ulp(baseline), ulp(selected), ulp(request.overhead_seconds)):
        saving = Fraction(0)
    net = saving * request.repetitions - cost
    count = None
    if saving > 0:
        # Zero extra cost still needs one submission to realize a saving.
        required = max(1, ceil(cost / saving))
        if required < 2 ** 53:
            count = required
    return dict(saved_per_submission_seconds=float(saving), net_seconds=float(net),
                break_even_repetitions=count, positive=net > 0)


def estimate(plan, request, data, provided):
    """Price only the final choice and a feasible, eligible baseline."""
    from ._experiment_history import _forecast

    def forecast(name):
        if not plan["plans"].get(name):
            return _forecast(plan, None, data, provided)
        if name == "series":
            row = plan["history"]["series"]
            return dict(status="measured", seconds=row["seconds"], min_samples=row["samples"],
                        low_seconds=row["low_seconds"], high_seconds=row["high_seconds"])
        return _forecast(plan, name, data, provided)

    selected = plan["selected"]
    base, choice = forecast(request.baseline), forecast(selected)
    report = dict(repetitions=request.repetitions, acquisition_seconds=request.acquisition_seconds,
                  overhead_seconds=request.overhead_seconds, baseline=request.baseline, selected=selected,
                  baseline_forecast=base, selected_forecast=choice, point=None, conservative=None)
    if not selected:
        return dict(report, status="no_selection")
    if base["status"] == "missing":
        return dict(report, status="missing_baseline")
    if selected == request.baseline:
        return dict(report, status="same_schedule")
    evidence = {base["status"], choice["status"]}
    if "provided" in evidence:
        return dict(report, status="provided")
    report["point"] = _projection(request, base["seconds"], choice["seconds"])
    if "limited" in evidence:
        return dict(report, status="limited")
    report["conservative"] = _projection(request, base["low_seconds"], choice["high_seconds"])
    return dict(report, status="measured")
