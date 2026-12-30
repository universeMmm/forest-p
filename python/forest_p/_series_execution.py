"""One synchronous, ordered experiment series with a caller-owned lifetime."""

from time import perf_counter

from ._experiment_execution import _execute


class _AbortSeries(Exception):
    """Signal unsuccessful work to a context manager that publishes on clean exit."""


def dispatch(spec, open_series):
    """Open once, call run(task, (resource,), 1) in order and close once.

    A failed callback may already have published work. Never restart it or
    submit later tasks to the same process. Keep completed results even if
    closing the session fails. Only the whole series has a reusable price.
    """
    if not callable(open_series):
        raise TypeError("open_series must be callable")
    names, resources = tuple(spec.tasks), (spec.resource,)
    rows = []
    entered = failure = error_type = interrupted = None
    origin = perf_counter()
    try:
        with open_series(spec) as run:
            entered = perf_counter() - origin
            if not callable(run):
                failure, error_type = "startup_failed", "TypeError"
                raise _AbortSeries
            for name in names:
                try:
                    row = _execute(run, name, resources, 0, origin)
                except BaseException as exc:
                    # _execute records ordinary exceptions. A context manager
                    # must not turn a process interruption into a clean run.
                    interrupted = exc
                    raise
                rows.append(row)
                if not row["quality_ok"]:
                    attempt = row["attempts"][0]
                    failure, error_type = attempt["failure"], attempt["error_type"]
                    # Record the failure before __exit__, even if it suppresses
                    # this signal or raises a separate cleanup exception.
                    raise _AbortSeries
    except Exception as exc:
        if failure is None or not isinstance(exc, _AbortSeries):
            failure = "startup_failed" if entered is None else "cleanup_failed"
            error_type = type(exc).__name__
    if interrupted is not None:
        raise interrupted
    elapsed = perf_counter() - origin

    # Include setup before __enter__ and teardown through __exit__. Gaps
    # between callbacks are already charged in the overall makespan.
    startup = rows[0]["start_seconds"] if rows else elapsed if entered is None else entered
    cleanup = elapsed - (rows[-1]["end_seconds"] if rows else startup)
    failed_attempts = sum(not row["quality_ok"] for row in rows)
    for name in names[len(rows):]:
        rows.append(dict(task=name, resources=list(resources), quality_ok=False,
                         retries=0, attempts=[], failure="not_started",
                         start_seconds=None, end_seconds=None))
    failed_tasks = [row["task"] for row in rows if not row["quality_ok"]]
    return dict(selected="series", quality_ok=failure is None and not failed_tasks,
                makespan_seconds=elapsed, retries=0, failed_attempts=failed_attempts,
                failed_tasks=failed_tasks, tasks=rows,
                series=dict(startup_seconds=startup, cleanup_seconds=cleanup,
                            failure=failure, error_type=error_type))
