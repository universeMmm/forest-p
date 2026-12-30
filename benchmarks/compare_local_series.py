"""Price independent seeds in fresh and shared interpreters using installed forest-p[hf].

Use --output on a Mac with MPS or --check for a standard-library-only replay.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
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

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "local-series-v1"
MODELS = ("forecast", "masked_gpt")
DEVICES = ("mps", "cpu")
MODES = ("cpu", "mps", "default", "history")
ARMS = ("fresh_cpu", "shared_cpu", "shared_mps", "fresh_mps", "fresh_default",
        "shared_default", "shared_history", "fresh_history")
DIFFS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")
SCRIPTS = [ROOT / "examples" / (k + ".py") for k in (*MODELS, "local_series")]

_CHILD = """
from time import perf_counter
entered = perf_counter()
import sys, json
from importlib.metadata import version
from pathlib import Path
import local_series
args = local_series.parse()
if args.recipe == 'forecast':
    import forecast as recipe
else:
    import masked_gpt as recipe
import forest_p
import torch
ready = perf_counter()
rows = local_series.run(recipe, args)
end = perf_counter()
print(json.dumps(dict(entered=entered, imports_s=ready-entered, series_s=end-ready, rows=rows,
    recipe=args.recipe, threads=torch.get_num_threads(), package=version('forest-p'),
    installed=Path(forest_p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())), allow_nan=False))
"""


def _sources():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in SCRIPTS}


def _schedule():
    for name in MODELS:
        yield name, "control", [46001, 46002, 46003], ["shared_cpu", "shared_mps"]
        yield name, "control", [46004, 46005, 46006], ["shared_mps", "shared_cpu"]
        yield name, "test", [46111, 46112, 46113], list(ARMS)
        yield name, "test", [46121, 46122, 46123], list(reversed(ARMS))


def _launch(client, env, name, seeds, mode, history):
    command = [sys.executable, "-s", "-B", "-c", _CHILD, name, "--seeds", *map(str, seeds)]
    if mode in DEVICES:
        command.extend(["--device", mode])
    if history:
        command.extend(["--history-dir", str(history)])
    if mode == "history":
        command.extend(["--local-fallback", "interval", "--probe-budget-seconds", "0"])
    start = perf_counter()
    raw = subprocess.check_output(command, env=env, cwd=client, timeout=180)
    wall = perf_counter() - start
    item = json.loads(raw)
    item.update(wall_s=wall, interpreter_s=item.pop("entered") - start)
    return item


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
        runs = {}
        for arm in order:
            strategy, mode = arm.split("_")
            history = controls if phase == "control" else None
            if mode == "history":
                # Independent snapshots exclude other arms and held-out blocks.
                # Feedback within an arm remains available to its next seed.
                history = root / f"{name}-{seeds[0]}-{strategy}"
                shutil.copytree(controls, history)
            batches = [seeds] if strategy == "shared" else [[s] for s in seeds]
            sessions = [_launch(client, env, name, batch, mode, history) for batch in batches]
            runs[arm] = sessions
            _check_arm(sessions, phase, name, seeds, arm, data["trainer_version"])
            print(name, seeds[0], arm, [row["devices"][0] for row in _rows(sessions)],
                  round(_wall(sessions), 4), file=sys.stderr, flush=True)
        data["cases"].append(dict(recipe=name, phase=phase, seeds=seeds, order=order, runs=runs))
    _require(all(p.read_bytes() == (client / p.name).read_bytes() for p in SCRIPTS), "Modified client scripts")
    data.update(summary=_summary(data), passed=True)
    return check(data)


def _rows(sessions):
    return [r for s in sessions for r in s["rows"]]


def _wall(sessions):
    return sum(s["wall_s"] for s in sessions)


def _check_row(row, name, seed, mode, priced):
    s, m = row["selection"], row["metrics"]
    token = name == "masked_gpt"
    _require(row["seed"] == seed and row["resumed_from_step"] == 0 and row["valid_tokens"] == (122 if token else None)
             and row["steps"] == row["optimizer_steps"] == m["steps"] == m["optimizer_steps"] == 4,
             "Wrong job, step count or token total")
    _require(m["quality_ok"] is True and len(m["losses"]) == 4 and m["max_scheduler_difference"] is None
             and m["normalization"] == ("tokens" if token else "samples")
             and m["token_counts"] == ([32, 31, 30, 29] if token else [None]*4), "Incorrect quality evidence")
    for value in (*m["losses"], m["validation"]):
        _number(value, "loss")
    for key in DIFFS:
        _number(m[key], key)
        _require(m[key] <= 1.e-5, "Reference discrepancy")
    for key in ("run_seconds", "check_seconds"):
        _number(row[key], key, positive=True)
    _number(s["calibration_seconds"], "selection")
    actual = s["explanation"]["actual"]
    _number(actual["training_seconds"], "updates", positive=True)
    _number(actual["elapsed_seconds"], "worker", positive=True)
    _require(s["explanation"]["execution"]["mode"] == "inline" and actual["steps"] == 4
             and actual["training_seconds"] + row["check_seconds"] <= actual["elapsed_seconds"]
             and actual["elapsed_seconds"] + s["calibration_seconds"] <= row["run_seconds"],
             "Inconsistent worker clocks")
    ranks = s["selected_ranks"]
    _require([r["device"] for r in s["roster"]] == list(DEVICES)
             and len(ranks) == 1 and type(ranks[0]) is int and ranks[0] in (0, 1)
             and row["devices"] == [DEVICES[ranks[0]]] and s["plan"]["completed_candidates"] == 0
             and s["cache_written"] is False and not s["candidates"], "Wrong device or unexpected probe")
    if mode == "history":
        detail = s["plan"]["local_fallback"]
        _require(s["plan"]["budget_seconds"] == 0 and detail["requested"] == "interval"
                 and s["source"] in ("history", "budget") and detail["default_ranks"] == [0],
                 "Incorrect history configuration")
        recommendation = s["history"]["recommended_ranks"] if s["source"] == "history" else detail["selected_ranks"]
        _require(recommendation == ranks, "Incorrect history device")
    else:
        device = "mps" if mode == "default" else mode
        _require(row["devices"] == [device] and s["source"] == ("budget" if mode == "default" else "manual"),
                 "Wrong manual or default decision")
    if priced:
        _hash(s["history_key"], "history key")
        _require(s["history_write"] == dict(status="recorded", reason="committed", full_calibration=False),
                 "Expected recorded timing")
    else:
        _require("history_key" not in s and "history_write" not in s, "Unexpected history")


def _check_arm(sessions, phase, name, seeds, arm, package):
    strategy, mode = arm.split("_")
    batches = [seeds] if strategy == "shared" else [[s] for s in seeds]
    _require(len(sessions) == len(batches), "Unexpected process count")
    for session, batch in zip(sessions, batches):
        _require(session["recipe"] == name and session["package"] == package and session["threads"] == 1
                 and session["installed"] is True and len(session["rows"]) == len(batch), "Wrong process context")
        for field in ("wall_s", "interpreter_s", "imports_s", "series_s"):
            _number(session[field], field, positive=True)
        _require(session["interpreter_s"] + session["imports_s"] + session["series_s"] <= session["wall_s"],
                 "Inconsistent process clocks")
        for row, seed in zip(session["rows"], batch):
            _check_row(row, name, seed, mode, phase == "control" or mode == "history")
        _require(sum(r["run_seconds"] for r in session["rows"]) <= session["series_s"], "Incomplete series time")


def _check_history(sessions, controls):
    # The first decision for each scope only knows the four manual processes.
    # An interval fallback can be revoked but never counts as a manual control.
    seen = set()
    for session in sessions:
        for index, row in enumerate(session["rows"]):
            scope = bool(index)
            s = row["selection"]
            key, samples = controls[scope]
            _require(s["history_key"] == key, "Timing scope mismatch")
            if scope not in seen:
                observed = s["history"]["observations"]
                _require(len(observed) == 2, "Missing manual history")
                for rank, item in enumerate(observed):
                    times = samples[rank]
                    _require(item["ranks"] == [rank] and item["runs"] == len(times) and not item["failures"]
                             and item["median_seconds"] == median(times), "Unmatched history prices")
                seen.add(scope)
            detail = s["plan"]["local_fallback"]
            if detail["controls"]:
                _require(len(detail["controls"]) == 2, "Incomplete fallback evidence")
                for rank, item in enumerate(detail["controls"]):
                    prices = samples[rank]
                    _require(item["ranks"] == [rank] and item["runs"] == len(prices)
                             and item["max_seconds"] == max(prices) and item["min_seconds"] == min(prices)
                             and item["last_seconds"] == prices[-2:], "Invalid manual timing interval")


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
    observed, controls, costs = [], {}, {}
    paired = {k: [] for k in MODES}
    gaps = {k: [] for k in ("default", "history")}
    series_costs = {}
    for case, (name, phase, seeds, order) in zip(data["cases"], _schedule()):
        runs = case["runs"]
        _require((case["recipe"], case["phase"], case["seeds"], case["order"]) == (name, phase, seeds, order)
                 and set(runs) == set(order), "Incorrect arms or order")
        keys = controls.setdefault(name, {})
        for arm in order:
            sessions = runs[arm]
            _check_arm(sessions, phase, name, seeds, arm, data["trainer_version"])
            observed.extend(_rows(sessions))
            if phase == "control":
                costs[name] = costs.get(name, 0.) + _wall(sessions)
                for i, row in enumerate(_rows(sessions)):
                    s = row["selection"]
                    key, prices = keys.setdefault(bool(i), (s["history_key"], [[], []]))
                    _require(s["history_key"] == key, "Control timing scope mismatch")
                    prices[s["selected_ranks"][0]].append(s["explanation"]["actual"]["elapsed_seconds"])
            elif arm.endswith("_history"):
                _check_history(sessions, keys)
        for i in range(len(seeds)):
            rows = [_rows(group)[i] for group in runs.values()]
            vals = [r["metrics"]["validation"] for r in rows]
            _require(max(vals) - min(vals) <= 1.e-5, "Validation mismatch")
            cpu = [r["metrics"] for r in rows if r["devices"] == ["cpu"]]
            _require(all(m == cpu[0] for m in cpu), "Different CPU results for identical seeds")
        if phase == "test":
            wall = {k: _wall(v) for k, v in runs.items()}
            for mode in MODES:
                paired[mode].append(100 * (1 - wall["shared_" + mode] / wall["fresh_" + mode]))
            best = min(wall["shared_cpu"], wall["shared_mps"])
            for mode in gaps:
                gaps[mode].append(100 * (wall["shared_" + mode] / best - 1))
            totals = series_costs.setdefault(name, {mode: 0. for mode in MODES})
            for mode in totals:
                totals[mode] += wall["shared_" + mode]
    _require(len({key for scopes in controls.values() for key, _ in scopes.values()}) == len(MODELS)*2,
             "Different timing contexts must not share history")
    return dict(jobs=len(observed), max_differences={k: max(r["metrics"][k] for r in observed) for k in DIFFS},
                shared_saving_percent={k: dict(median=median(v), worst=min(v)) for k, v in paired.items()},
                vs_best_shared_percent={k: dict(median=median(v), worst=max(v)) for k, v in gaps.items()},
                shared_seconds=series_costs, manual_collection_seconds=costs)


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
        with TemporaryDirectory(prefix="forest-series-") as folder:
            data = _measure(Path(folder))
        write_json_atomic(args.output, data, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
