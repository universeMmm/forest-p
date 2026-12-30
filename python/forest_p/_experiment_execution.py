"""Explicit execution of a selected experiment schedule using caller-owned callbacks."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from time import perf_counter
from typing import NamedTuple


class _Job(NamedTuple):
    start: float
    task: str
    resources: tuple[str, ...]
    end: float
    after: tuple[str, ...]


def _names(values):
    return (isinstance(values, (list, tuple)) and bool(values)
            and all(isinstance(v, str) and v.strip() for v in values)
            and len(set(values)) == len(values))


def _wave_width(entries, evidence):
    if not isinstance(evidence, list) or any(not isinstance(row, dict) for row in evidence):
        raise ValueError("Missing concurrent evidence for measured schedule")
    waves = {}
    for row in entries:
        wave = row.get("wave")
        if type(wave) is not int or wave < 0:
            raise ValueError("Every measured experiment needs a nonnegative wave index")
        waves.setdefault(wave, []).append(row)

    previous = set()
    for index in range(len(waves)):
        batch = waves.get(index)
        if not batch or len({(r["start_seconds"], r["end_seconds"]) for r in batch}) != 1:
            raise ValueError("Expected consecutive waves with common times within each wave")
        if any(not previous.issubset(r.get("after", [])) for r in batch):
            raise ValueError("Each wave must wait for the entire previous wave")
        if len(batch) > 1:
            assignments = {r["task"]: list(r["resources"]) for r in batch}
            if not any(obs.get("assignments") == assignments and obs.get("quality_ok") is True
                       and obs.get("failure") is None and obs.get("rejection") is None
                       and type(obs.get("seconds")) in (float, int) and 0 < obs["seconds"] < 1e20
                       and batch[0]["start_seconds"] + obs["seconds"] == batch[0]["end_seconds"]
                       for obs in evidence):
                raise ValueError("No eligible measurement matches the selected concurrent wave")
        previous = {r["task"] for r in batch}
    return max(map(len, waves.values()))


def _schedule(plan):
    if not isinstance(plan, dict) or plan.get("missing_tasks") != []:
        raise ValueError("Expected a complete experiment plan")
    selected, plans = plan.get("selected"), plan.get("plans")
    if selected not in ("single", "joint", "independent", "mixed") or not isinstance(plans, dict):
        raise ValueError("No feasible experiment strategy selected")
    choice = plans.get(selected)
    entries = choice.get("schedule") if isinstance(choice, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("No selected schedule to execute")

    # Snapshot all callback inputs and check the entire schedule before launch.
    jobs, names = [], set()
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Invalid experiment schedule entry")
        task, resources = row.get("task"), row.get("resources")
        start, end = row.get("start_seconds"), row.get("end_seconds")
        if not isinstance(task, str) or not task.strip() or task in names:
            raise ValueError("Expected distinct, nonempty experiment names")
        if not _names(resources):
            raise ValueError("Expected distinct, nonempty resource names")
        if (selected in ("single", "independent") and len(resources) != 1
                or selected == "joint" and len(resources) < 2
                or selected in ("single", "joint") and jobs and tuple(resources) != jobs[0].resources):
            raise ValueError("Resource assignment conflicts with selected strategy")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end < float("inf")):
            raise ValueError("Invalid experiment time interval")
        after = row.get("after", [])
        if not isinstance(after, list) or (after and not _names(after)):
            raise ValueError("after must list distinct predecessor names")
        jobs.append(_Job(start, task, tuple(resources), end, tuple(after)))
        names.add(task)
    expected = plan.get("task_names", list(names))
    if not _names(expected) or names != set(expected):
        raise ValueError("Selected schedule must contain every experiment once")
    duration = choice.get("makespan_seconds")
    if type(duration) not in (int, float) or duration != max(job.end for job in jobs):
        raise ValueError("Inconsistent selected makespan")

    evidence = plan.get("concurrent_evidence")
    measured = evidence is not None and selected in ("independent", "mixed")
    width = _wave_width(entries, evidence) if measured or any("wave" in row for row in entries) else None
    jobs.sort()
    # The previous user of each resource must finish (including retries) first.
    order, last, by_name = TopologicalSorter(), {}, {}
    for index, job in enumerate(jobs):
        previous = {last[name] for name in job.resources if name in last}
        if any(jobs[i].end > job.start for i in previous):
            raise ValueError("Overlapping experiments share resources")
        for name in job.after:
            if name not in by_name or jobs[by_name[name]].end > job.start:
                raise ValueError("Each predecessor must finish by the planned start")
            previous.add(by_name[name])
        order.add(index, *previous)
        by_name[job.task] = index
        last.update(dict.fromkeys(job.resources, index))
    order.prepare()
    return selected, jobs, order, width


def _execute(run, task, resources, max_retries, origin):
    attempts = []
    for number in range(1, max_retries + 2):
        start = perf_counter() - origin
        result = failure = error_type = None
        try:
            output = run(task, resources, number)
            if isinstance(output, dict):
                result = dict(output)
            if result is None or type(result.get("quality_ok")) is not bool:
                failure = "invalid_result"
            elif not result["quality_ok"]:
                failure = "quality_failed"
        except Exception as exc:
            failure, error_type = "exception", type(exc).__name__
        end = perf_counter() - origin
        attempts.append(dict(attempt=number, quality_ok=failure is None, result=result,
                             failure=failure, error_type=error_type, start_seconds=start,
                             end_seconds=end, elapsed_seconds=end - start))
        if failure is None:
            break
    return dict(task=task, resources=list(resources), quality_ok=attempts[-1]["quality_ok"],
                retries=len(attempts) - 1, start_seconds=attempts[0]["start_seconds"],
                end_seconds=attempts[-1]["end_seconds"], attempts=attempts)


def execute_plan(plan, run, *, max_retries=0, max_workers=None):
    """Execute the selected plan_experiments schedule with a synchronous callback.

    run(task, resources, attempt) receives a tuple of resource names and a
    1-based attempt number. It must finish using the resources before returning
    a dict with a boolean quality_ok. Disjoint tasks can run on separate threads
    in the same process. The caller handles device binding and process isolation.

    Retries keep all assigned resources. Estimated start times determine resource
    order. Explicit after dependencies also wait for predecessor completion.
    Measured waves require enough workers for every member of the widest wave.
    Ordinary exceptions, invalid results and failed quality checks are recorded
    and retried up to max_retries. Final failures do not cancel other jobs.

    The report includes quality_ok, makespan_seconds, total retries, failed_attempts,
    failed_tasks and tasks in planned order. Each task lists attempts with
    relative start and end times, result dicts, and any failure or error_type.
    """
    if isinstance(plan, dict) and "history" in plan:
        raise ValueError("Use history.execute to recheck the measurements before launch")
    return _run_schedule(plan, run, max_retries, max_workers)


def _run_schedule(plan, run, max_retries, max_workers, *, sample=None):
    return _dispatch(*_schedule(plan), run, max_retries, max_workers, sample=sample)


def _assigned(assignments, run, max_retries, *, sample=None):
    """Run a user's fixed assignments without manufacturing time estimates."""
    jobs = [_Job(0., task, resources, 0., ()) for task, resources in sorted(assignments.items())]
    serial = len({job.resources for job in jobs}) == 1
    if not serial and not _names([r for job in jobs for r in job.resources]):
        raise ValueError("Assign one common group or disjoint groups in each call")
    order = TopologicalSorter()
    for i in range(len(jobs)):
        if serial and i:
            order.add(i, i - 1)
        else:
            order.add(i)
    order.prepare()
    return _dispatch("assigned", jobs, order, 1 if serial else len(jobs), run, max_retries, None, sample=sample)


def _dispatch(selected, jobs, order, width, run, max_retries, max_workers, *, sample=None):
    if not callable(run):
        raise TypeError("run must be callable")
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
        raise ValueError("max_workers must be a positive integer or None")
    if width is not None:
        if max_workers is not None and max_workers < width:
            raise ValueError("max_workers is too small for the selected concurrent wave")
        max_workers = width
    tasks = [None] * len(jobs)
    ready, running = [], {}
    samples = []
    origin = perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while order.is_active():
            for index in order.get_ready():
                heappush(ready, index)
            while ready and (max_workers is None or len(running) < max_workers):
                index = heappop(ready)
                job = jobs[index]
                future = pool.submit(_execute, run, job.task, job.resources, max_retries, origin)
                running[future] = index
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                index = running.pop(future)
                tasks[index] = future.result()
                order.done(index)
            # Only history schedules supply this hook. They have a barrier
            # between waves. Never sample between retries or while a sibling
            # is still running, even when it completes much later.
            if sample is not None and not running and not ready and order.is_active():
                start = perf_counter() - origin
                reading = sample()
                end = perf_counter() - origin
                samples.append(dict(start_seconds=start, end_seconds=end, reading=reading))
    elapsed = perf_counter() - origin
    failures = [t["task"] for t in tasks if not t["quality_ok"]]
    retries = sum(t["retries"] for t in tasks)
    report = dict(selected=selected, quality_ok=not failures, makespan_seconds=elapsed,
                  retries=retries, failed_attempts=retries + len(failures),
                  failed_tasks=failures, tasks=tasks)
    if sample is not None:
        report["_between"] = samples
    return report
