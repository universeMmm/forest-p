"""Start with empty histories, train every submitted pair once and account for every launch."""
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

from benchmarks.compare_local_series import DIFFS
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "series-start-v1"
SCRIPTS = (ROOT / "examples/start_series.py", ROOT / "examples/variable_decoder.py")
DEVICES = ("cpu", "mps")
LEARN = ("learn-cpu", "learn-mps")
ARMS = DEVICES + LEARN
BATCHES = 6
TOLERANCE = 2.e-4
PROFILES = {
    "short": dict(steps=16, batch_size=5, lengths=[8, 16, 12], microbatch_size=3),
    "long": dict(steps=16, batch_size=32, lengths=[160, 224, 192, 256], microbatch_size=32),
}


def _sources():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in SCRIPTS}


def _schedule():
    for idx, profile in enumerate(PROFILES):
        for i in range(BATCHES):
            start = 48101 + 100*idx + 2*i
            order = list(ARMS if (idx+i) % 2 == 0 else ARMS[::-1])
            if i % 4 in (2, 3):
                order = order[2:] + order[:2]
            yield dict(profile=profile, seeds=[start, start+1], remaining=BATCHES-i, order=order)


def _devices(arm):
    return list(reversed(DEVICES)) if arm == "learn-mps" else list(DEVICES)


def _workload(profile, sources):
    config = PROFILES[profile].copy()
    micro = config.pop("microbatch_size")
    return dict(config=config, microbatch_size=micro, sources=sources, devices=list(DEVICES),
                threads=1, launch="fresh-pair")


def _stable(previous):
    # Independently reconstruct the surviving suffix from actual dispatch
    # seconds, never from command wall time or the other policy's observations.
    window = []
    for seconds in previous:
        if window:
            center = median(window)
            delta = abs(seconds-center)
            if delta > .15*center and not isclose(delta, .15*center, rel_tol=1.e-12):
                window.clear()
        window.append(seconds)
        window = window[-5:]
    return window


def _expected(devices, prices, remaining):
    """Independent decision rule for this protocol's two series and no other prices."""
    windows = {key: _stable(prices[key]) for key in devices}
    eligible = [key for key in devices if len(windows[key]) >= 2]
    selected = min(eligible, key=lambda k: median(windows[k]), default=None)
    pending = [key for key in devices if len(windows[key]) == 1]
    fast = min(pending, key=lambda k: windows[k][0], default=None)
    missing = [key for key in devices if not windows[key]]
    if selected:
        if remaining >= 2 and fast:
            high = 1.15 * windows[fast][0]
            cutoff = .95 * median(windows[selected])
            if high < cutoff and not isclose(high, cutoff, rel_tol=1.e-12):
                return "confirm", fast, selected, "gain_margin"
        return "execute", selected, selected, "qualified_plan"
    if not fast:
        return "first", missing[0], None, "declaration_order"
    if remaining >= 3 and missing:
        return "compare", missing[0], None, "unmeasured_alternative"
    return "confirm", fast, None, "pending_measurement"


def _check_plan(data, prices, base):
    plan = data["plan"]
    h = plan["history"].copy()
    seal = h.pop("seal")
    raw = json.dumps(dict(plan, history=h), sort_keys=True, separators=(",", ":"), allow_nan=False)
    _require(sha256(raw.encode()).hexdigest() == seal, "Modified plan")
    _hash(h["context"], "history context")
    _hash(h["snapshot"], "history snapshot")
    devices, remaining = data["devices"], data["remaining"]
    action, device, winner, reason = _expected(devices, prices, remaining)
    selected = "series" if winner else None
    _require(plan["requested"] == "auto" and plan["selected"] == plan["fastest"] == selected
             and plan["min_gain"] == .05 and h["max_concurrent"] == 1 and not h["observations"]
             and h["status"] == ("hit" if any(prices.values()) else "miss"), "Wrong plan or history")
    rows = h["series_candidates"]
    _require(len(rows) == 2 and h["series"] in rows, "Missing series")
    specs = {}
    for key, row in zip(devices, rows):
        spec = dict(tasks=["a", "b"], resource=key, base=base)
        specs[key] = spec
        times = _stable(prices[key])
        n = len(times)
        _require(row["spec"] == spec and row["samples"] == n and row["needed"] == max(0, 2-n)
                 and row["low_seconds"] == min(times, default=None) and row["high_seconds"] == max(times, default=None)
                 and row["seconds"] == (median(times) if n else None)
                 and row["rejection"] == ("missing_series" if not n else "insufficient_samples" if n == 1 else None),
                 "History is not supported by this arm's earlier batches")
    price = median(_stable(prices[winner])) if winner else None
    choice = dict(specs[winner], makespan_seconds=price, method="measured_series") if winner else None
    _require(plan["plans"]["series"] == choice and h["series"]["spec"] == specs[winner or devices[0]],
             "Incorrect winning series")
    decision = dict(action=action, spec=specs[device], reason=reason, selected=selected, remaining=remaining)
    report = data["report"]
    _require(data["decision"] == report["series_start"] == decision, "Dispatch disagrees with decision")
    if action == "confirm":
        first = prices[device][-1]
        _require(report["confirmation"] == dict(spec=specs[device], reason="insufficient_samples",
                 sample_seconds=first, compatible_seconds=[first*.85, first*1.15],
                 selected=selected, selected_seconds=price), "Incorrect confirmation")
    else:
        _require("confirmation" not in report, "Unexpected confirmation")
    return device


def _check_result(row, seed, device, config):
    steps, size = config["steps"], config["batch_size"]
    targets = []
    for step in range(steps):
        width = config["lengths"][step % len(config["lengths"])]
        targets.append(sum(width - (i+step) % min(width, 7) for i in range(size)))
    metrics = row["metrics"]
    _require(row["seed"] == seed and row["devices"] == [device] and row["resumed_from_step"] == 0
             and row["quality_ok"] is metrics["quality_ok"] is True
             and row["steps"] == row["optimizer_steps"] == metrics["steps"] == metrics["optimizer_steps"] == steps
             and row["valid_tokens"] == sum(targets) and metrics["token_counts"] == targets
             and metrics["normalization"] == "tokens" and metrics["allocations"] == [[size]] * steps
             and metrics["max_scheduler_difference"] is None and len(metrics["losses"]) == steps,
             "Unexpected device, seed, batch, update or target count")
    for v in (metrics["validation"], *metrics["losses"]):
        _number(v, "loss")
    for k in DIFFS:
        _number(metrics[k], k)
        _require(metrics[k] <= TOLERANCE, "Quality gate failed")
    s = row["selection"]
    a = s["explanation"]["actual"]
    for v in (row["run_seconds"], row["check_seconds"], a["training_seconds"], a["elapsed_seconds"]):
        _number(v, "worker clock", positive=True)
    _number(s["calibration_seconds"], "selection")
    _require(s["source"] == "manual" and s["explanation"]["execution"]["mode"] == "inline"
             and [r["device"] for r in s["roster"]] == ["mps", "cpu"]
             and s["selected_ranks"] == [int(device == "cpu")] and not s["candidates"]
             and s["plan"]["completed_candidates"] == 0 and s["cache_written"] is False
             and a["steps"] == steps and a["training_seconds"] + row["check_seconds"] <= a["elapsed_seconds"]
             and a["elapsed_seconds"] + s["calibration_seconds"] <= row["run_seconds"], "Bad worker timing or probe")


def _check_run(item, case, arm, package, sources, prices):
    d = item["data"]
    shape = case["profile"]
    learning = arm in LEARN
    seeds = case["seeds"]
    _require(d["mode"] == ("learn" if learning else "fixed") and d["installed"] is True
             and d["trainer_version"] == package and d["environment"] == "local-v1"
             and d["workload"] == _workload(shape, sources) and d["devices"] == _devices(arm)
             and d["seeds"] == seeds and d["remaining"] == case["remaining"]
             and d["fixed"] == (None if learning else arm), "Wrong job or installed version")
    report = d["report"]
    _require(report and report["selected"] == "series" and report["quality_ok"] is True
             and report["retries"] == report["failed_attempts"] == 0 and not report["failed_tasks"]
             and report["history"] == dict(status="recorded", batches=1), "Incomplete series")
    if learning:
        device = _check_plan(d, prices, sources["variable_decoder.py"])
    else:
        _require(d["decision"] is d["plan"] is None and "series_start" not in report
                 and "confirmation" not in report, "Unexpected fixed decision")
        device = arm
    series, tasks = report["series"], report["tasks"]
    elapsed = report["makespan_seconds"]
    _number(item["wall_s"], "wall time", positive=True)
    _number(elapsed, "series time", positive=True)
    _require(item["wall_s"] >= elapsed and series["failure"] is series["error_type"] is None
             and [t["task"] for t in tasks] == ["a", "b"] and tasks[0]["end_seconds"] <= tasks[1]["start_seconds"]
             and series["startup_seconds"] == tasks[0]["start_seconds"]
             and isclose(series["cleanup_seconds"], elapsed-tasks[1]["end_seconds"], abs_tol=1.e-9),
             "Incorrect series order or clocks")
    rows = []
    for seed, t in zip(seeds, tasks):
        _require(t["quality_ok"] is True and t["resources"] == [device] and t["retries"] == 0
                 and 0 <= t["start_seconds"] < t["end_seconds"] <= elapsed and len(t["attempts"]) == 1,
                 "Unexpected task")
        a = t["attempts"][0]
        r = a["result"]
        _require(a["attempt"] == 1 and a["quality_ok"] is True and a["failure"] is a["error_type"] is None
                 and a["start_seconds"] == t["start_seconds"] and a["end_seconds"] == t["end_seconds"]
                 and isclose(a["elapsed_seconds"], t["end_seconds"]-t["start_seconds"], abs_tol=1.e-9)
                 and r["run_seconds"] <= a["elapsed_seconds"], "Inconsistent attempt")
        _check_result(r, seed, device, PROFILES[shape])
        rows.append(r)
    return device, rows


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["sources"] == _sources(), "Different protocol or sources")
    for k in ("trainer_version", "torch", "transformers"):
        _require(isinstance(data[k], str) and data[k].strip(), "Missing environment")
    prep = data["preparation"]
    for k in ("bytes", "files"):
        _integer(prep["receipt"][k], k)
    _number(prep["wall_s"], "shared preparation", positive=True)
    _number(prep["receipt"]["seconds"], "bytecode", positive=True)
    _require(prep["wall_s"] >= prep["receipt"]["seconds"], "Incorrect preparation time")
    _require(len(data["cases"]) == len(PROFILES)*BATCHES, "Incomplete series study")
    prices, totals, contexts, steps = {}, {}, {}, {}
    observed, gaps, validation, individual = [], [], [], []
    for case, expected in zip(data["cases"], _schedule()):
        runs = case["runs"]
        _require(set(runs) == set(ARMS) and all(case[k] == v for k, v in expected.items()), "Incorrect design")
        shape = case["profile"]
        total = totals.setdefault(shape, dict.fromkeys(ARMS, 0.))
        policy = steps.setdefault(shape, {k: [] for k in LEARN})
        results = {}
        for arm in case["order"]:
            item = runs[arm]
            d = item["data"]
            previous = prices.setdefault((shape, arm), {k: [] for k in DEVICES})
            used, rows = _check_run(item, case, arm, data["trainer_version"], data["sources"], previous)
            previous[used].append(d["report"]["makespan_seconds"])
            results[arm] = rows
            observed.extend(rows)
            total[arm] += item["wall_s"]
            if arm in LEARN:
                context = d["plan"]["history"]["context"]
                _require(context == contexts.setdefault(shape, context), "History context changed")
                policy[arm].append(dict(action=d["decision"]["action"], device=used))
                best = min(runs[k]["wall_s"] for k in DEVICES)
                individual.append(100*(item["wall_s"]/best-1))
        for i in range(2):
            vals = [pair[i]["metrics"]["validation"] for pair in results.values()]
            validation.append(max(vals)-min(vals))
            _require(validation[-1] <= TOLERANCE, "Validation mismatch")
            for pair in results.values():
                if pair[i]["devices"] == ["cpu"]:
                    _require(pair[i]["metrics"] == results["cpu"][i]["metrics"], "CPU repeat changed")
    _require(len(set(contexts.values())) == len(PROFILES), "Different configurations shared history")
    by_profile = {}
    for name, total in totals.items():
        best = min(DEVICES, key=total.get)
        relative = {k: 100*(total[k]/total[best]-1) for k in LEARN}
        gaps.extend(relative.values())
        by_profile[name] = dict(wall_s=total, fastest_fixed=best, decisions=steps[name], gap_percent=relative)
    return dict(workflows=len(data["cases"])*len(ARMS), jobs=len(observed), profiles=by_profile,
                max_differences={k: max(r["metrics"][k] for r in observed) for k in DIFFS},
                max_validation_gap=max(validation), cumulative_gap_percent=dict(median=median(gaps), worst=max(gaps)),
                batch_gap_percent=dict(median=median(individual), worst=max(individual)))


def check(data):
    expected = _summary(data)
    _require(data["passed"] is True and data["summary"] == expected, "Summary does not match runs")
    return data


def _launch(client, env, case, arm, history):
    cfg = PROFILES[case["profile"]]
    mode = ["learn"] if arm in LEARN else ["fixed", "--fixed", arm]
    command = [sys.executable, "-s", "-B", "start_series.py", "--mode", *mode, "--devices", *_devices(arm),
               "--history-dir", str(history), "--remaining", str(case["remaining"]),
               "--seeds", *map(str, case["seeds"]), "--steps", str(cfg["steps"]),
               "--batch-size", str(cfg["batch_size"]), "--microbatch-size", str(cfg["microbatch_size"]),
               "--lengths", *map(str, cfg["lengths"])]
    start = perf_counter()
    child = subprocess.run(command, cwd=client, env=env, stdout=subprocess.PIPE, timeout=300)
    wall = perf_counter() - start
    return dict(wall_s=wall, data=json.loads(child.stdout)), child.returncode


def _measure(root, output):
    from benchmarks.run_probe_payback import _prepare_imports

    env, preparation = _prepare_imports(root / "prepared")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    client = root / "client"
    client.mkdir()
    _require(not client.resolve().is_relative_to(ROOT), "Use a temporary directory outside this project")
    for script in SCRIPTS:
        shutil.copyfile(script, client / script.name)
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=preparation, sources=_sources(),
                cases=[], passed=False)
    try:
        for case in _schedule():
            case["runs"] = {}
            data["cases"].append(case)
            for arm in case["order"]:
                history = root / (case["profile"] + "-" + arm)
                item, code = _launch(client, env, case, arm, history)
                case["runs"][arm] = item
                _require(code == 0 and item["data"]["installed"], "Failed or uninstalled client")
                decision = item["data"]["decision"]
                print(case["profile"], case["seeds"][0], arm, decision["action"] if decision else "fixed",
                      item["data"]["report"]["tasks"][0]["resources"][0], round(item["wall_s"], 4),
                      file=sys.stderr, flush=True)
        _require(all(p.read_bytes() == (client / p.name).read_bytes() for p in SCRIPTS), "Modified scripts")
        data["summary"] = _summary(data)
    except (Exception, KeyboardInterrupt) as exc:
        # Keep the completed prefix, including a failing client's structured report, for diagnosis.
        data["failure"] = type(exc).__name__
        write_json_atomic(output, data, overwrite=False, indent=2, trailing_newline=True)
        raise
    data["passed"] = True
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New JSON file. A failed run retains a partial report.")
    mode.add_argument("--check", type=Path, help="Replay a complete report without importing torch.")
    args = parser.parse_args()
    if args.check:
        data = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="forest-start-") as folder:
            data = _measure(Path(folder), args.output)
        write_json_atomic(args.output, data, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
