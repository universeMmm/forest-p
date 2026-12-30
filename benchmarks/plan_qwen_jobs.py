"""Replay a five-way Qwen comparison. Only --execute-case launches any jobs."""
import argparse
from pathlib import Path
from statistics import median
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_qwen_jobs import audit, check_repeat
from benchmarks.qwen_cluster import _digest, _identity
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_jobs import PLACEMENTS, launch, prepare, read_report
from benchmarks.summarize_qwen_trials import _load
from forest_p.experiments import ConcurrentEstimate, RunEstimate, execute_plan, plan_experiments

TASKS = ("first", "second")


def resources(accelerator):
    return {"accelerator": (accelerator,), "cpu": ("cpu",), "joint": tuple(sorted((accelerator, "cpu")))}


def _forecast(case, accelerator, measured):
    groups = resources(accelerator)
    jobs = {t: [] for t in TASKS}
    for label, group in groups.items():
        entry = case["strategies"][label]
        # Charge each serial launch the gap since the preceding process exit.
        # The second task's duration also includes final teardown.
        first = entry["runs"][0]["end_s"]
        for task, seconds in zip(TASKS, (first, entry["wall_s"] - first)):
            jobs[task].append(RunEstimate(group, seconds, quality_ok=True))
    waves = []
    for label in ("split", "reverse"):
        assignment = tuple((task, groups[device]) for task, device in zip(TASKS, PLACEMENTS[label]))
        waves.append(ConcurrentEstimate(assignment, case["strategies"][label]["wall_s"], quality_ok=True))
    plan = plan_experiments(jobs, concurrent=waves if measured else None)
    choice = plan["plans"][plan["selected"]]
    rows = {row["task"]: row for row in choice["schedule"]}
    devices = {group: label for label, group in groups.items()}
    mapping = tuple(devices[tuple(rows[t]["resources"])] for t in TASKS)
    overlap = max(row["start_seconds"] for row in rows.values()) < min(row["end_seconds"] for row in rows.values())
    label = next((k for k, v in PLACEMENTS.items() if mapping == v and overlap == (k in ("split", "reverse"))), None)
    return dict(placement=label, predicted_s=choice["makespan_seconds"], plan=plan)


def _score(forecast, check):
    label = forecast["placement"]
    if not label or not check["valid"]:
        return None
    times = check["wall_s"]
    observed = times[label]
    return dict(placement=label, observed_s=observed, prediction_error_s=forecast["predicted_s"] - observed,
                gap_percent=100 * (observed / min(times.values()) - 1),
                saved_vs_single_percent=100 * (1 - observed / min(times["accelerator"], times["cpu"])),
                saved_vs_joint_percent=100 * (1 - observed / times["joint"]))


def replay(data):
    """Choose on case one. Report every later case, including failed checks."""
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("Expected a calibration case")
    accelerator = data.get("accelerator")
    first, *others = data["cases"]
    calibration = audit(first, accelerator)
    if not calibration["valid"]:
        raise ValueError(f"Invalid calibration case {calibration['errors']}")
    forecasts = {key: _forecast(first, accelerator, measured) for key, measured in
                 (("measured", True), ("isolated", False))}
    used = set(first["seeds"])
    holdouts = []
    for case in others:
        check = audit(case, accelerator)
        if check["valid"]:
            if used.intersection(case["seeds"]):
                check["errors"].append("Reused seed")
            if check["scenario"] != calibration["scenario"]:
                check["errors"].append("Changed workload or environment")
            if check["errors"]:
                check.update(valid=False, fastest=None)
        seeds = case.get("seeds") if isinstance(case, dict) else None
        if isinstance(seeds, list):
            used.update(s for s in seeds if type(s) is int)
        scores = {name: _score(f, check) for name, f in forecasts.items()}
        holdouts.append(dict(seeds=seeds, audit=check, **scores))
    summary = {}
    for name in forecasts:
        rows = [case[name] for case in holdouts]
        if rows and all(rows):
            summary[name] = dict(median_gap_percent=median(r["gap_percent"] for r in rows),
                                 worst_gap_percent=max(r["gap_percent"] for r in rows),
                                 median_abs_error_s=median(abs(r["prediction_error_s"]) for r in rows),
                                 median_saved_vs_single_percent=median(r["saved_vs_single_percent"] for r in rows),
                                 median_saved_vs_joint_percent=median(r["saved_vs_joint_percent"] for r in rows))
    result = dict(calibration=calibration, calibration_wall_s=sum(calibration["wall_s"].values()),
                  forecasts=forecasts, holdouts=holdouts, summary=summary,
                  valid=all(case["audit"]["valid"] for case in holdouts))
    if "executions" in data:
        if not result["valid"] or not others or len(data["executions"]) != len(others):
            raise ValueError("Archive requires one successful repeat for each valid holdout")
        result["repeats"] = [_verify_repeat(e, i, case, forecasts["measured"], accelerator, row["audit"])
                             for i, (e, case, row) in enumerate(zip(data["executions"], others, holdouts), 2)]
    return result


def _verify_repeat(execution, number, case, forecast, accelerator, control):
    """Check the archive of first-attempt repeats independently of its success flags."""
    wall, label = execution["makespan_seconds"], forecast["placement"]
    if (not label or execution["case_number"] != number or execution["seeds"] != case["seeds"]
            or execution["selected"] != forecast["plan"]["selected"] or execution["placement"] != label
            or execution["quality_ok"] is not True or execution["failed_tasks"] != []
            or execution["retries"] != 0 or execution["failed_attempts"] != 0 or len(execution["tasks"]) != 2
            or type(wall) not in (float, int) or not 0 < wall < float("inf")):
        raise ValueError("Invalid archived execution summary")
    starts, ends, differences = [], [], []
    for index, (name, device) in enumerate(zip(TASKS, PLACEMENTS[label])):
        task = execution["tasks"][index]
        if (task["task"] != name or task["resources"] != list(resources(accelerator)[device])
                or task["quality_ok"] is not True or task["retries"] != 0 or len(task["attempts"]) != 1):
            raise ValueError("Execution differs from planned assignment")
        attempt = task["attempts"][0]
        start, end = task["start_seconds"], task["end_seconds"]
        result = attempt["result"]
        row = result["run"]
        if (not 0 <= start < end <= wall or attempt["attempt"] != 1 or attempt["failure"] is not None
                or attempt["error_type"] is not None or attempt["quality_ok"] is not True
                or (start, end, end - start) != (attempt["start_seconds"], attempt["end_seconds"],
                                                attempt["elapsed_seconds"])
                or row["device"] != device or row["end_s"] - row["start_s"] > end - start):
            raise ValueError("Invalid archived execution attempt")
        check = check_repeat(case, index, row)
        if not check["quality_ok"] or result != dict(run=row, **check):
            raise ValueError(f"Repeat quality check failed {check['errors']}")
        differences.append(check["max_abs_difference"])
        starts.append(row["start_s"])
        ends.append(row["end_s"])
    overlap = max(0., min(ends) - max(starts))
    if (max(ends) - min(starts) > wall or (label in ("split", "reverse") and not overlap)
            or (label not in ("split", "reverse") and ends[0] > starts[1])):
        raise ValueError("Archived process windows conflict with the placement")
    times = control["wall_s"]
    return dict(case_number=number, placement=label, wall_s=wall, overlap_s=overlap,
                max_abs_difference=max(differences), gap_percent=100 * (wall / min(times.values()) - 1),
                saved_vs_single_percent=100 * (1 - wall / min(times["accelerator"], times["cpu"])))


def execute_case(data, review, args):
    """Repeat the selected placement on a held-out pair with controls for quality."""
    if not review["valid"] or not 2 <= args.execute_case <= len(data["cases"]):
        raise ValueError("Choose a validated held-out case, numbered from 2")
    case = data["cases"][args.execute_case - 1]
    forecast = review["forecasts"]["measured"]
    if forecast["placement"] is None:
        raise ValueError("No matching control for the chosen placement")
    settings = review["calibration"]["scenario"]
    args.accelerator, args.cpu_threads, args.epochs = data["accelerator"], data["cpu_threads"], data["epochs"]
    fixed = dict(batch_size=2, max_length=64, lr=.0001, lora_rank=8, alpha=16)
    if (args.accelerator not in ("mps", "cuda:0") or type(args.epochs) is not int or args.epochs < 1
            or type(args.cpu_threads) is not int or args.cpu_threads < 1
            or args.epochs * 32 != settings["contract"]["steps"]
            or any(settings["contract"][k] != v for k, v in fixed.items())
            or any(w["microbatch_size"] != 1 or w["cpu_threads"] != args.cpu_threads
                   or w["host_sha256"] != _digest(_identity())
                   for w in settings["workers"])):
        raise ValueError("Execution needs original local measurements on this host with matching settings")
    if prepare(args.corpus, args.run_dir) != data["fixture_sha256"]:
        raise ValueError("Fixture differs from calibration")
    devices = {v: k for k, v in resources(args.accelerator).items()}

    def run(task, group, attempt):
        index = TASKS.index(task)
        row = launch(args, args.run_dir, case["seeds"][index], devices[group], f"planned-{attempt}", origin)
        row["report"] = read_report(args.run_dir, row)
        return dict(run=row, **check_repeat(case, index, row))

    origin = time.perf_counter()
    report = execute_plan(forecast["plan"], run, max_retries=args.max_retries)
    return dict(case_number=args.execute_case, seeds=case["seeds"], placement=forecast["placement"], **report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).with_name("experiment-m5.json"))
    p.add_argument("--output", type=Path)
    p.add_argument("--execute-case", type=int, help="Re-run the selected placement on local case 2 or later")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--max-retries", type=int, default=0)
    args = p.parse_args(argv)
    if args.output is not None and (args.output.exists() or not args.output.parent.is_dir()):
        p.error("Use a new output file inside an existing directory")
    if args.execute_case is not None and (not args.run_dir or not args.model_dir or not args.model_dir.is_dir()
                                         or not args.output or args.max_retries < 0):
        p.error("Execution requires --run-dir, --output, --model-dir and nonnegative retries")
    try:
        data = _load(args.input)
        result = replay(data)
        if args.execute_case is not None:
            result["execution"] = execute_case(data, result, args)
        if args.output:
            write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        p.error(str(exc))
    for key, forecast in result["forecasts"].items():
        print(key, forecast["placement"], round(forecast["predicted_s"], 3), result["summary"].get(key))
    for repeat in result.get("repeats", []):
        print("archived", repeat)
    if "execution" in result:
        run = result["execution"]
        print("executed", run["seeds"], run["makespan_seconds"], "failures", run["failed_tasks"])
    if not result["valid"] or not result.get("execution", {}).get("quality_ok", True):
        raise SystemExit("Invalid controls or unsuccessful execution. Inspect the report.")


if __name__ == "__main__":
    main()
