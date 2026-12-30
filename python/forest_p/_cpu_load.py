"""Optional short host-wide CPU load observation for device selection."""

from statistics import median
from time import perf_counter, sleep


_WINDOWS = 3
_INTERVAL = .04
_MIN_INTERVAL = .03
_MAX_CPUS = 65536
_FIELDS = {"status", "logical_cpus", "busy_fractions", "seconds"}
_REQUIRED = {"user", "system", "idle"}
_IDLE = {"idle", "iowait"}
# Linux guest counters are already in user/nice. Windows interrupt and DPC
# counters are already in system. Neither adds to the total elapsed CPU time.
_DUPLICATES = {"guest", "guest_nice", "interrupt", "dpc"}


def _status(fractions):
    if min(fractions) <= .35 and max(fractions) >= .55:
        return "uncertain"
    center = median(fractions)
    if center <= .35:
        return "clear"
    return "busy" if center >= .55 else "uncertain"


def validate(report):
    """Check the complete wire representation, including the derived classification."""
    if type(report) is not dict or report.keys() != _FIELDS:
        return False
    status, cpus = report["status"], report["logical_cpus"]
    fractions, seconds = report["busy_fractions"], report["seconds"]
    if (type(status) is not str or type(cpus) is not int or type(fractions) is not list
            or type(seconds) is not float or not 0 <= seconds < 1e20):
        return False
    if status == "unavailable":
        return cpus == 0 and not fractions
    return (0 < cpus <= _MAX_CPUS and len(fractions) == _WINDOWS
            and seconds >= _WINDOWS * _MIN_INTERVAL
            and all(type(f) is float and 0 <= f <= 1 for f in fractions)
            and status == _status(fractions))


def _snapshot(psutil):
    # On macOS the aggregate counters can stall between short observations.
    rows = [cpu._asdict() for cpu in psutil.cpu_times(percpu=True)]
    if not 0 < len(rows) <= _MAX_CPUS or not _REQUIRED.issubset(rows[0]):
        raise ValueError("Invalid CPU list")
    for row in rows:
        if (row.keys() != rows[0].keys()
                or any(type(v) not in (float, int) or not 0 <= v < 1e20 for v in row.values())):
            raise ValueError("Invalid CPU counters")
    return rows


def _fraction(before, after, elapsed):
    if (not _MIN_INTERVAL <= elapsed < 1e20 or len(before) != len(after)
            or before[0].keys() != after[0].keys()):
        raise ValueError("Inconsistent CPU snapshots")
    busy = idle = 0.
    for old, new in zip(before, after):
        progress = 0.
        for field, value in new.items():
            delta = value - old[field]
            if delta < 0:
                raise ValueError("CPU counter decreased")
            if field in _DUPLICATES:
                continue
            progress += delta
            if field in _IDLE:
                idle += delta
            else:
                busy += delta
        if not progress:
            raise ValueError("CPU counters stalled")
    # Tolerate clock tick quantization, but reject grossly incomplete coverage.
    if busy + idle < .5 * len(before) * elapsed:
        raise ValueError("Insufficient accounted CPU time")
    return round(busy / (busy + idle), 6)


def observe():
    """Read four per-CPU snapshots. Optional dependency or sampling failures are nonfatal."""
    started = None
    try:
        started = perf_counter()
        import psutil

        previous = _snapshot(psutil)
        last = perf_counter()
        if not 0 <= last - started < 1e20:
            raise ValueError("Invalid observation clock")
        fractions = []
        for _ in range(_WINDOWS):
            sleep(_INTERVAL)
            current = _snapshot(psutil)
            now = perf_counter()
            fractions.append(_fraction(previous, current, now - last))
            previous, last = current, now
        report = dict(status=_status(fractions), logical_cpus=len(previous),
                      busy_fractions=fractions, seconds=last - started)
        if validate(report):
            return report
    except Exception:
        # Optional native bindings can fail during import or at any snapshot.
        pass
    elapsed = 0.
    if started is not None:
        try:
            elapsed = perf_counter() - started
        except OSError:
            pass
    return dict(status="unavailable", logical_cpus=0, busy_fractions=[],
                seconds=float(elapsed) if 0 <= elapsed < 1e20 else 0.)
