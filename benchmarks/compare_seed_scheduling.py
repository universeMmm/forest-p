"""Measure complete two-seed schedules with installed forest-p[hf] on MPS and CPU."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.compare_local_series import DIFFS, MODELS, _check_row
from benchmarks.compare_qwen_cluster import _integer, _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "seed-scheduling-v1"
SCRIPTS = [ROOT / "examples" / (k + ".py") for k in (*MODELS, "schedule_seeds")]
SERIES = ["series-cpu", "series-accelerator"]
CONTROLS = [*SERIES, "parallel", "joint"]
MANUAL = [*CONTROLS, "joint-shared"]


def _sources():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in SCRIPTS}


def _schedule():
    for name in MODELS:
        yield name, "control", [47101, 47102], CONTROLS
        yield name, "pending", [47111, 47112], ["auto", "confirm", *SERIES]
        yield name, "control", [47121, 47122], CONTROLS[::-1]
        yield name, "control", [47131, 47132], SERIES
        yield name, "test", [47211, 47212], [*MANUAL, "auto"]
        yield name, "test", [47221, 47222], [*MANUAL, "auto"][::-1]


def _check_result(row, name, seed, devices):
    token = name == "masked_gpt"
    m = row["metrics"]
    _require(row["quality_ok"] is True and row["seed"] == seed and row["devices"] == devices
             and row["steps"] == row["optimizer_steps"] == m["steps"] == m["optimizer_steps"] == 4
             and row["valid_tokens"] == (122 if token else None), "Wrong seed, device or step count")
    _require(m["quality_ok"] is True and len(m["losses"]) == len(m["allocations"]) == 4
             and m["max_scheduler_difference"] is None and m["normalization"] == ("tokens" if token else "samples")
             and m["token_counts"] == ([32, 31, 30, 29] if token else [None]*4), "Incorrect quality evidence")
    for split in m["allocations"]:
        _require(len(split) == len(devices) and all(type(v) is int and v > 0 for v in split)
                 and sum(split) == (5 if token else 7), "Incorrect batch split")
    for key in DIFFS:
        _number(m[key], key)
        _require(m[key] <= 1.e-5, "Reference discrepancy")
    for loss in (*m["losses"], m["validation"]):
        _number(loss, "loss")
    if len(devices) == 1:
        _check_row(row, name, seed, devices[0], False)


def _selected_devices(data):
    arm, p = data["mode"], data["plan"]
    joint = [["mps", "cpu"]] * 2
    if arm.startswith("joint"):
        return joint
    if arm == "parallel":
        return [["mps"], ["cpu"]]
    if arm in SERIES:
        return [["cpu" if arm == SERIES[0] else "mps"]] * 2
    if arm == "confirm":
        return [[data["confirmation"]["spec"]["resource"]]] * 2
    choice = p["plans"][p["selected"]]
    if p["selected"] == "series":
        return [[choice["resource"]]] * 2
    placements = {r["task"]: r["resources"] for r in choice["schedule"]}
    return [sorted(placements[k], reverse=True) for k in ("a", "b")]


def _check_run(item, name, seeds, arm, package):
    data = item["data"]
    _require(data["recipe"] == name and data["seeds"] == seeds and data["mode"] == arm
             and data["threads"] == 1 and data["installed"] is True and data["trainer_version"] == package,
             "Wrong command, worker count or installed package")
    report, shared = data["report"], data["joint_shared"]
    _require((shared is not None) == (arm == "joint-shared") == (report is None)
             and (data["plan"] is not None) == (arm in ("auto", "confirm")), "Unexpected execution path")
    _number(item["wall_s"], "CLI", positive=True)
    elapsed = (shared or report)["makespan_seconds"]
    _number(elapsed, "makespan", positive=True)
    _require(elapsed <= item["wall_s"], "Process cannot finish before training")
    if shared:
        rows = shared["rows"]
    else:
        selected = (data["plan"]["selected"] if arm == "auto" else
                    "series" if arm in SERIES or arm == "confirm" else "assigned")
        _require(report["selected"] == selected and selected and report["quality_ok"] is True
                 and not report["failed_tasks"] and report["failed_attempts"] == report["retries"] == 0
                 and report["history"]["status"] == "recorded", "Incomplete or unexpected dispatch")
        tasks = sorted(report["tasks"], key=lambda t: t["task"])
        _require([t["task"] for t in tasks] == ["a", "b"], "Wrong task set")
        overlap = max(t["start_seconds"] for t in tasks) < min(t["end_seconds"] for t in tasks)
        if arm == "parallel":
            _require(overlap and report["history"]["batches"] == 1, "No observed overlap")
        if arm == "joint" or selected == "series":
            _require(not overlap and tasks[0]["end_seconds"] <= tasks[1]["start_seconds"]
                     and report["history"]["batches"] == (1 if selected == "series" else 2),
                     "Incorrect serial order or history batch count")
        if arm == "confirm":
            _require(data["confirmation"] and data["confirmation"] == report["confirmation"], "Wrong confirmation")
        rows = []
        for t in tasks:
            _require(t["quality_ok"] is True and 0 <= t["start_seconds"] < t["end_seconds"] <= elapsed
                     and len(t["attempts"]) == 1 and t["attempts"][0]["quality_ok"] is True, "Failed task or timing")
            attempt = t["attempts"][0]
            row = attempt["result"]
            _require(attempt["attempt"] == 1 and attempt["failure"] is attempt["error_type"] is None
                     and attempt["start_seconds"] == t["start_seconds"] and attempt["end_seconds"] == t["end_seconds"]
                     and isclose(attempt["elapsed_seconds"], t["end_seconds"]-t["start_seconds"], abs_tol=1.e-9)
                     and row.get("run_seconds", 0.) <= attempt["elapsed_seconds"], "Inconsistent attempt")
            _require(sorted(row["devices"]) == t["resources"], "Worker did not use assigned resources")
            rows.append(row)
    _require(len(rows) == len(seeds) == 2, "Missing result")
    for row, seed, devices in zip(rows, seeds, _selected_devices(data)):
        _check_result(row, name, seed, devices)
    return rows


def _elapsed(item):
    d = item["data"]
    return (d["report"] or d["joint_shared"])["makespan_seconds"]


def _check_plan(data, prices, source):
    plan = data["plan"]
    history = plan["history"].copy()
    seal = history.pop("seal")
    raw = json.dumps(dict(plan, history=history), sort_keys=True, separators=(",", ":"), allow_nan=False)
    _require(sha256(raw.encode()).hexdigest() == seal and plan["requested"] == "auto"
             and history["status"] == "hit" and plan["min_gain"] == .05, "Modified history plan")
    candidates = history["series_candidates"]
    _require(len(candidates) == 2 and history["series"] in candidates, "Missing series candidate")
    eligible, pending = [], []
    selected = plan["selected"]
    price = plan["plans"][selected]["makespan_seconds"] if selected else None
    for row, device in zip(candidates, ("cpu", "mps")):
        stable = []
        for elapsed in prices[device]:
            if stable:
                distance = abs(elapsed - median(stable))
                limit = median(stable) * .15
                if distance > limit and not isclose(distance, limit, rel_tol=1.e-12):
                    stable.clear()
            stable.append(elapsed)
        _require(row["spec"] == dict(tasks=["a", "b"], resource=device, base=source)
                 and row["samples"] == len(stable) and row["needed"] == max(0, 2-len(stable))
                 and row["low_seconds"] == min(stable) and row["high_seconds"] == max(stable)
                 and row["seconds"] == median(stable), "History differs from paid controls")
        if len(stable) > 1:
            _require(row["rejection"] is None, "Stable series unavailable")
            eligible.append(row)
        else:
            _require(row["rejection"] in ("insufficient_samples", "timing_changed"), "Wrong pending reason")
            seconds = stable[0]
            bounds = [seconds*.85, seconds*1.15]
            if price is None or (bounds[1] < price*.95 and not isclose(bounds[1], price*.95, rel_tol=1.e-12)):
                pending.append(dict(spec=row["spec"], reason=row["rejection"], sample_seconds=seconds,
                                    compatible_seconds=bounds, selected=selected, selected_seconds=price))
    _require(data["confirmation"] == min(pending, key=lambda r: r["sample_seconds"], default=None),
             "Incorrect confirmation advice")
    best = min(eligible, key=lambda row: row["seconds"], default=None)
    if best:
        _require(history["series"] == best and plan["plans"]["series"] == dict(
            best["spec"], makespan_seconds=best["seconds"], method="measured_series"), "Incorrect series price")
    else:
        _require(plan["plans"]["series"] is None and selected != "series", "Unqualified series")
    return history["snapshot"]


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["sources"] == _sources(), "Incorrect scripts or protocol")
    for key in ("trainer_version", "torch", "transformers"):
        _require(isinstance(data[key], str) and data[key].strip(), "Missing package version")
    prep = data["preparation"]
    for key in ("files", "bytes"):
        _integer(prep["receipt"][key], key)
    _number(prep["wall_s"], "preparation", positive=True)
    _number(prep["receipt"]["seconds"], "bytecode generation", positive=True)
    _require(prep["wall_s"] >= prep["receipt"]["seconds"], "Preparation time mismatch")
    _require(len(data["cases"]) == len(list(_schedule())), "Incomplete experiment")
    costs, prices, snapshots, pending = {}, {}, {}, {}
    observed, gaps, worker_gaps, validation = [], [], [], []
    for case, (name, phase, seeds, order) in zip(data["cases"], _schedule()):
        runs = case["runs"]
        _require((case["recipe"], case["phase"], case["seeds"], case["order"]) == (name, phase, seeds, order)
                 and set(runs) == set(order), "Different arms or order")
        prior = prices.setdefault(name, {"cpu": [], "mps": []})
        source = data["sources"][name + ".py"]
        rows = {}
        for arm in order:
            item = runs[arm]
            rows[arm] = _check_run(item, name, seeds, arm, data["trainer_version"])
            observed.extend(rows[arm])
            if phase == "control":
                costs[name] = costs.get(name, 0.) + item["wall_s"]
                if arm in SERIES:
                    prior[rows[arm][0]["devices"][0]].append(_elapsed(item))
            elif arm in ("confirm", "auto"):
                snapshot = _check_plan(item["data"], prior, source)
                _require(snapshot == snapshots.setdefault((name, phase), snapshot), "Different starting histories")
        for i in range(2):
            metrics = [r[i]["metrics"] for r in rows.values()]
            vals = [m["validation"] for m in metrics]
            validation.append(max(vals)-min(vals))
            _require(validation[-1] <= 1.e-5, "Validation mismatch")
            cpu = [r[i]["metrics"] for r in rows.values() if r[i]["devices"] == ["cpu"]]
            _require(all(m == cpu[0] for m in cpu), "CPU results differ")
        if phase == "pending":
            confirm, auto = runs["confirm"], runs["auto"]
            follow = case["after_confirm"]
            after = follow["data"]
            _number(follow["wall_s"], "inspection", positive=True)
            _require(after["installed"] is True and after["recipe"] == name and after["seeds"] == seeds
                     and after["mode"] == "inspect" and after["trainer_version"] == data["trainer_version"]
                     and after["threads"] == 1 and after["report"] is after["joint_shared"] is None,
                     "Missing confirmation inspection")
            updated = {k: list(v) for k, v in prior.items()}
            device = rows["confirm"][0]["devices"][0]
            updated[device].append(_elapsed(confirm))
            _require(_check_plan(after, updated, source) != snapshots[name, phase], "No confirmation recorded")
            pending[name] = dict(device=device, before=auto["data"]["plan"]["selected"],
                                 after=after["plan"]["selected"], initial_collection_s=costs[name],
                                 saving_percent=100*(1-confirm["wall_s"]/auto["wall_s"]))
        elif phase == "test":
            best = min(runs[k]["wall_s"] for k in MANUAL)
            gaps.append(100*(runs["auto"]["wall_s"]/best-1))
            worker_gaps.append(100*(_elapsed(runs["auto"])/min(_elapsed(runs[k]) for k in MANUAL)-1))
    return dict(jobs=len(observed), workflows=sum(len(c["runs"]) for c in data["cases"]),
                max_differences={k: max(r["metrics"][k] for r in observed) for k in DIFFS},
                max_validation_gap=max(validation), manual_collection_seconds=costs, pending=pending,
                auto_vs_best_wall_percent=dict(median=median(gaps), worst=max(gaps)),
                auto_vs_best_dispatch_percent=dict(median=median(worker_gaps), worst=max(worker_gaps)))


def _launch(client, env, name, seeds, arm, history):
    command = [sys.executable, "-s", "-B", "schedule_seeds.py", name, "--seeds", *map(str, seeds),
               "--history-dir", str(history), "--accelerator", "mps", "--mode", arm]
    start = perf_counter()
    raw = subprocess.check_output(command, cwd=client, env=env, timeout=180)
    wall = perf_counter() - start
    return dict(wall_s=wall, data=json.loads(raw))


def _measure(root):
    from benchmarks.run_probe_payback import _prepare_imports
    env, preparation = _prepare_imports(root / "prepared")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=preparation, sources=_sources(), cases=[])
    client = root / "client"
    client.mkdir()
    _require(not client.resolve().is_relative_to(ROOT), "Use a temporary directory outside the project")
    for script in SCRIPTS:
        shutil.copyfile(script, client / script.name)
    for name, phase, seeds, order in _schedule():
        controls = root / (name + "-controls")
        case = dict(recipe=name, phase=phase, seeds=seeds, order=order, runs={})
        for arm in order:
            history = controls
            if phase != "control":
                history = root / f"{name}-{seeds[0]}-{arm}"
                shutil.copytree(controls, history)
            item = _launch(client, env, name, seeds, arm, history)
            case["runs"][arm] = item
            rows = _check_run(item, name, seeds, arm, data["trainer_version"])
            print(name, phase, seeds[0], arm, [r["devices"] for r in rows],
                  round(item["wall_s"], 4), file=sys.stderr, flush=True)
            if arm == "confirm":
                case["after_confirm"] = _launch(client, env, name, seeds, "inspect", history)
        data["cases"].append(case)
    _require(all(p.read_bytes() == (client / p.name).read_bytes() for p in SCRIPTS), "Modified scripts")
    data.update(summary=_summary(data), passed=True)
    return check(data)


def check(data):
    result = _summary(data)
    _require(data["passed"] is True and data["summary"] == result, "Inconsistent summary")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        data = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="forest-scheduling-") as folder:
            data = _measure(Path(folder))
        write_json_atomic(args.output, data, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
