"""Replay a complete run_qwen_history study offline without loading Qwen or a local database."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.scheduling_retention import decision as checked_decision
from benchmarks.qwen_cluster import _digest
from benchmarks.run_qwen_history import TARGET, TASKS, eligible, options, quality
from benchmarks.summarize_qwen_trials import _load
from forest_p._experiment_history import _member, _observed, _summaries
from forest_p.experiments import ConcurrentEstimate, RunEstimate, plan_experiments


def _training_settings(data):
    s = data["settings"]
    _integer(data["first_seed"], "first_seed", 0)
    _integer(data["holdouts"], "holdouts")
    _require(data["first_seed"] + 2 * (data["holdouts"] + 1) <= 2**64, "Invalid seed range")
    _integer(s["cpu_threads"], "cpu_threads")
    _require(s["accelerator"] in ("mps", "cuda:0"), "Invalid accelerator")
    fixed = dict(epochs=1, target=TARGET, max_length=64, microbatch_size=1, batch_size=2, lr=.0001,
                 task="qwen2-qv-r8-fp32-v1")
    _require(all(type(s[k]) is type(v) and s[k] == v for k, v in fixed.items()), "Changed training settings")
    _hash(s["model_sha256"], "model_sha256")
    for name in ("train", "validation"):
        _hash(s["fixture"][name], name)
    return s


def _settings(data):
    s = _training_settings(data)
    _require(data["initial"] == data["changed_environment"] == "miss",
             "Expected cold and changed environment misses")
    _require(isinstance(data["records"], list) and len(data["records"]) == 3 + 2 * data["holdouts"],
             "Incomplete or extra study records")
    return s


def _plan(archived, context, rows, accelerator):
    """Use only the batches known at this decision, excluding serial controls."""
    archived = checked_decision(archived)
    info = dict(archived["history"])
    if "seal" in info:  # Earlier measurement archives predate the seal.
        seal = info.pop("seal")
        _require(seal == _digest(dict(archived, history=info)), "Invalid plan seal")
    jobs = options(accelerator)
    assignments = {_member(context, t, r.resources): (t, r.resources) for t in jobs for r in jobs[t]}
    evidence = _summaries(rows, assignments)
    observations, concurrent, times = [], [], {}
    for mapping, value in sorted(evidence.items()):
        seconds, reason = value["seconds"], value["rejection"]
        observations.append(dict(assignments={t: list(g) for t, g in mapping}, samples=value["samples"],
                                 seconds=seconds, rejection=reason, retries=0))
        if not reason:
            if len(mapping) == 1:
                times[mapping[0]] = seconds
            else:
                concurrent.append(ConcurrentEstimate(mapping, seconds, True))
    expected = dict(status="hit", context=context, snapshot=_digest(rows), observations=observations)
    _require(_digest(info) == _digest(expected), "History does not match preceding measured batches")
    forecasts = {t: [RunEstimate(r.resources, times[t, r.resources], True) for r in jobs[t]] for t in jobs}
    plan = plan_experiments(forecasts, concurrent=concurrent)
    _require(_digest({k: v for k, v in archived.items() if k != "history"}) == _digest(plan),
             "Archived recommendation differs from the measured plan")
    choice = plan["plans"][plan["selected"]]
    schedule = choice["schedule"]
    devices = [r["resources"][0] for r in schedule]
    parallel = schedule[0]["end_seconds"] > schedule[1]["start_seconds"]
    # Compare both predictions for exactly the mapping and overlap actually executed.
    standalone = [times[r["task"], tuple(r["resources"])] for r in schedule]
    isolated = max(standalone) if parallel else sum(standalone)
    return dict(selected=plan["selected"], devices=devices, parallel=parallel,
                predicted_s=choice["makespan_seconds"], isolated_s=isolated)


def _run(task, name, seed, device, kind, settings, makespan, *, steps=32, accept=eligible):
    _require(task["task"] == name and task["resources"] == [device], "Task or resource mismatch")
    _require(task["quality_ok"] is True and type(task["retries"]) is int and task["retries"] == 0,
             "Unsuccessful task or unexpected retry")
    start, end = task["start_seconds"], task["end_seconds"]
    _number(start, "task start")
    _number(end, "task end", positive=True)
    _require(start < end <= makespan, "Task outside execution window")
    attempt, = task["attempts"]
    result = attempt["result"]
    _require(type(attempt["attempt"]) is int and attempt["attempt"] == 1
             and attempt["failure"] is None and attempt["error_type"] is None
             and attempt["quality_ok"] is True and result["quality_ok"] is True, "Failed attempt")
    for key, expected in (("start_seconds", start), ("end_seconds", end), ("elapsed_seconds", end - start)):
        _number(attempt[key], key)
        _require(attempt[key] == expected, "Inconsistent attempt times")
    row = result["run"]
    _require(row["file"] == f"{kind}-{seed}.json", "Wrong launch report")
    _require(accept(row, seed, device), f"Invalid launch, device, seed or validation target for {kind} {seed}")
    report = row["report"]
    contract, worker = report["contract"], report["workers"][0]
    _require(contract["steps"] == steps
             and all(contract[k] == settings[k] for k in ("max_length", "batch_size", "lr"))
             and all(worker[k] == settings[k] for k in ("cpu_threads", "microbatch_size")),
             "Training parameters differ from the study")
    variable = ("devices", "seed", "initial_adapter_sha256")
    scenario = dict(contract={k: v for k, v in contract.items() if k not in variable},
                    host=worker["host_sha256"], torch=worker["torch"],
                    validation_tokens=report["validation_tokens"],
                    time_scope=report["time_scope"], byte_scope=report["byte_scope"],
                    tokens=[step["valid_tokens"] for step in report["history"]])
    return row, scenario


def _execution(record, settings, devices, selected, parallel, scenarios, *, expected_history=None,
               launch_label=None):
    wall, decision = record["wall_s"], record["plan_s"]
    result = record["execution"]
    duration = result["makespan_seconds"]
    _number(wall, "wall_s", positive=True)
    _number(decision, "plan_s")
    _number(duration, "makespan_seconds", positive=True)
    _require(result["selected"] == selected and result["quality_ok"] is True and result["failed_tasks"] == []
             and all(type(result[k]) is int and result[k] == 0 for k in ("retries", "failed_attempts")),
             "Execution failed or differs from plan")
    names = TASKS[:len(devices)]
    batches = [list(names)] if parallel else [[t] for t in names]
    if expected_history is None:
        expected_history = dict(status="recorded", batches=len(batches))
    _require(_digest(result["history"]) == _digest(expected_history), "Wrong recorded batch count or status")
    tasks = result["tasks"]
    _require(isinstance(tasks, list) and len(tasks) == len(names), "Wrong number of tasks")
    # Job clocks start at dispatch. Process clocks start before planning. There
    # must be one common dispatch offset putting each process inside its task.
    lower, upper = decision, wall - duration
    processes = []
    for i, task in enumerate(tasks):
        row, scenario = _run(task, names[i], record["seeds"][i], devices[i], launch_label or record["kind"],
                             settings, duration)
        scenarios.add(_digest(scenario))
        lower = max(lower, row["end_s"] - task["end_seconds"])
        upper = min(upper, row["start_s"] - task["start_seconds"])
        processes.append((row["start_s"], row["end_s"]))
    _require(lower <= upper + 1.e-9, "Inconsistent process, execution and outer clock windows")
    if len(tasks) == 2:
        for (a, b), (c, d) in (processes, [(t["start_seconds"], t["end_seconds"]) for t in tasks]):
            if parallel:
                _require(max(a, c) < min(b, d), "Missing concurrent overlap")
            else:
                _require(b <= c, "Serial launches overlap or are out of order")
    return batches


def _replay(data):
    settings = _settings(data)
    accelerator = settings["accelerator"]
    context = data["before_overlap"]["history"]["context"]
    _hash(context, "history context")
    serial = [accelerator, accelerator]
    fixed = dict(serial=serial, cpu=["cpu"], pair=["cpu", accelerator], control=serial)
    scenarios, rows, checks, holdouts = set(), [], [], []
    records = iter(data["records"])
    for index in range(data["holdouts"] + 1):
        seed = data["first_seed"] + 2 * index
        seeds = [seed, seed + 1]
        order = ("history", "control") if index % 2 else ("control", "history")
        if index == 0:
            order = ("serial", "cpu", "pair")
        group = {}
        for kind in order:
            record = group[kind] = next(records)
            _require(type(record["index"]) is int and record["index"] == index and record["kind"] == kind
                     and _digest(record["seeds"]) == _digest(seeds), "Wrong record order or seed sequence")
            if kind == "pair":
                before = _plan(data["before_overlap"], context, rows, accelerator)
            if kind == "history":
                forecast = _plan(record["plan"], context, rows, accelerator)
                selected, devices, parallel = forecast["selected"], forecast["devices"], forecast["parallel"]
            else:
                _require(record["plan"] is None, "Fixed assignment has an unexpected plan")
                selected, devices, parallel = "assigned", fixed[kind], kind == "pair"
            batches = _execution(record, settings, devices, selected, parallel, scenarios)
            if kind != "control":
                rows = list(reversed(_observed(context, record["execution"], batches))) + rows
        comparisons = quality(group.values())
        _require(len(comparisons) == (2 if index else 4) and all(c["quality_ok"] for c in comparisons),
                 f"Same-seed quality mismatch in group {index}")
        checks.extend(comparisons)
        if not index:
            collection = sum(r["wall_s"] for r in group.values())
            continue
        history, control = group["history"], group["control"]
        actual, baseline = history["wall_s"], control["wall_s"]
        holdouts.append(dict(index=index, seeds=seeds, **forecast, history_s=actual, serial_s=baseline,
                             plan_s=history["plan_s"], execution_s=history["execution"]["makespan_seconds"],
                             saved_vs_serial_percent=100 * (1 - actual / baseline),
                             history_abs_error_s=abs(actual - forecast["predicted_s"]),
                             isolated_abs_error_s=abs(actual - forecast["isolated_s"])))
    _require(len(scenarios) == 1, "Workload, environment or step tokens changed across seeds")
    final = _plan(data["final_plan"], context, rows, accelerator)
    summary = {}
    for metric in ("saved_vs_serial_percent", "history_abs_error_s", "isolated_abs_error_s"):
        values = [h[metric] for h in holdouts]
        summary["median_" + metric] = median(values)
        summary["worst_" + metric] = (min if metric == "saved_vs_serial_percent" else max)(values)
    return dict(collection_s=collection, before_overlap=before, final_plan=final,
                holdouts=holdouts, summary=summary,
                max_abs_difference=max(c["max_abs_difference"] for c in checks),
                max_validation_loss_difference=max(c["validation_loss_difference"] for c in checks))


def replay(data):
    """Return end-to-end savings and absolute prediction errors for every fresh pair."""
    try:
        return _replay(data)
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError, StopIteration) as exc:
        raise ValueError(f"Malformed history measurements ({exc})") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("history-m5.json"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(replay(_load(args.input)), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
