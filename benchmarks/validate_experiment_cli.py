"""Cold-process two-seed wall times and independent weight reloads for the installed CLI."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_installation import check_installation
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.report import effect, write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_cli import _digest, _loads

RECIPE = ROOT / "examples" / "forecast.py"
FIXED = ("cpu", "parallel", "accelerator", "joint")
ARMS = (*FIXED, "learn")
STEPS = 12
GAPS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")
TOL = .0002


def _blocks():
    yield [5401, 5402], list(FIXED)
    yield [5403, 5404], list(reversed(FIXED))
    for i in range(6):
        order = ARMS[i % 5:] + ARMS[:i % 5]
        yield [5411+i*2, 5412+i*2], list(reversed(order) if i % 2 else order)


def _collect(directory, index, mode, seeds, accelerator):
    import torch
    from examples import forecast
    from forest_p._cli_experiments import summarize

    stem = f"{index}-{mode}"
    history = "evidence" if index < 2 or mode == "learn" else f"control-{stem}"
    receipt = directory / (stem + ".json")
    models = directory / (stem + "-models")
    args = [sys.executable, "-IB", "-m", "forest_p", "experiments", str(RECIPE),
            "--workload", "forecast-12-v1", "--interchangeable", "--history-dir", history,
            "--accelerator", accelerator, "--seeds", *map(str, seeds), "--run", mode,
            "--export", "weights", "--export-dir", str(models), "--output", str(receipt), "--steps", str(STEPS)]
    if mode == "learn":
        args.extend(("--remaining", str(8-index)))
    start = perf_counter()
    child = subprocess.run(args, cwd=directory, stdin=subprocess.DEVNULL, capture_output=True, timeout=240,
                           env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1"))
    seconds = perf_counter() - start
    if child.returncode:
        failures = _load(receipt)["report"]["failed_tasks"] if receipt.exists() else []
        raise RuntimeError(f"{stem} {failures} {child.stderr.decode(errors='replace')[-800:]}")
    data = _load(receipt)
    _require(_loads(child.stdout) == data, "Printed result differs from receipt")
    summary = summarize(data, models)
    report = data["report"]
    tasks = {item["task"]: item["attempts"][0]["result"] for item in report["tasks"]}
    rows = []
    for key, item in zip(("a", "b"), summary["tasks"], strict=True):
        _require(item["export_verified"] is True, "Export verification failed")
        model = forecast.make_job().model_factory()
        model.load_state_dict(torch.load(models / f'seed-{item["seed"]}.pt', map_location="cpu", weights_only=True),
                              strict=True)
        with torch.no_grad():
            score = forecast.validate(model.eval())
        metrics = tasks[key]["metrics"]
        rows.append(dict(seed=item["seed"], devices=item["devices"], check=metrics["check"], validation=item["validation"],
                         loss=metrics["final_loss"], reload=score, export_sha256=item["export"]["sha256"]))
    plan = data["plan"]
    advice = None
    if plan:
        candidates = plan["history"].get("series_candidates", [plan["history"]["series"]])
        advice = dict(action=data["advice"]["action"], reason=data["advice"]["reason"],
                      selected=plan["selected"], remaining=data["advice"]["remaining"],
                      prices={k: v["makespan_seconds"] for k, v in plan["plans"].items() if v},
                      series=[dict(device=c["spec"]["resource"], n=c["samples"], rejection=c["rejection"])
                              for c in candidates])
    return dict(workload=data["workload"], version=data["trainer_version"], advice=advice, tasks=rows,
                seconds=seconds, elapsed=data["elapsed_seconds"], makespan=report["makespan_seconds"],
                selected=summary["selected"], history=report["history"]["status"], receipt_sha256=data["sha256"])


def evaluate(data):
    _require(data["protocol"] == "experiment-cli-v1" and data["accelerator"] in ("mps", "cuda:0")
             and data["recipe_sha256"] == sha256(RECIPE.read_bytes()).hexdigest(), "Wrong protocol or script")
    _hash(data["wheel_sha256"], "wheel")
    accelerator = data["accelerator"]
    workload = data["blocks"][0]["runs"]["cpu"]["workload"]
    _hash(workload, "workload")
    diffs, delays, fastest, automatic, vs_serial, winners, actions = [], [], [], [], [], [], []
    collection = 0.
    expected = dict(cpu=[["cpu"]]*2, accelerator=[[accelerator]]*2, parallel=[[accelerator], ["cpu"]],
                    joint=[[accelerator, "cpu"]]*2)
    for i, (block, (seeds, order)) in enumerate(zip(data["blocks"], _blocks(), strict=True)):
        runs = block["runs"]
        _require(block["seeds"] == seeds and block["order"] == order and set(runs) == set(order), "Bad block")
        for mode, row in runs.items():
            _hash(row["receipt_sha256"], "execution")
            _require(row["workload"] == workload and row["version"] == data["version"]
                     and 0 < row["makespan"] <= row["elapsed"] <= row["seconds"]
                     and row["history"] == "recorded", "Inconsistent command or history")
            _number(row["seconds"], "wall time", positive=True)
            devices = [item["devices"] for item in row["tasks"]]
            if mode != "learn":
                _require(devices == expected[mode] and row["advice"] is None
                         and row["selected"] == ("series" if mode in ("cpu", "accelerator") else "assigned"),
                         "Manual assignment changed")
            else:
                advice = row["advice"]
                action = advice["action"]
                _require(action in ("execute", "first", "compare", "confirm") and advice["remaining"] == 8-i,
                         "Missing advice or wrong horizon")
                if action == "execute":
                    _require(advice["selected"] == row["selected"] and row["selected"] in advice["prices"],
                             "Executed a different plan")
                else:
                    _require(row["selected"] == "series", "A learning action must run one series")
                if row["selected"] == "series":
                    _require(devices in (expected["cpu"], expected["accelerator"]), "Invalid series")
                elif row["selected"] == "joint":
                    _require(devices == expected["joint"], "Invalid joint group")
                elif row["selected"] == "independent":
                    _require(devices == expected["parallel"], "Unknown placement")
                actions.append([action, row["selected"], devices])
            for pos, (item, seed) in enumerate(zip(row["tasks"], seeds, strict=True)):
                check = item["check"]
                _require(item["seed"] == seed and check["quality_ok"] is True
                         and check["steps"] == check["optimizer_steps"] == STEPS
                         and check["normalization"] == "samples", "Different workload")
                _hash(item["export_sha256"], "weights")
                for key in GAPS:
                    _number(check[key], key)
                    diffs.append(check[key])
                for key in ("loss", "validation", "reload"):
                    _number(item[key], key)
                    diffs.append(abs(item[key]-runs["cpu"]["tasks"][pos][key]))
                diffs.append(abs(item["reload"]-item["validation"]))
        if i < 2:
            collection += sum(row["seconds"] for row in runs.values())
            continue
        best = min(FIXED, key=lambda mode: runs[mode]["seconds"])
        winners.append(best)
        fastest.append(runs[best]["seconds"])
        automatic.append(runs["learn"]["seconds"])
        delays.append(automatic[-1]/fastest[-1])
        vs_serial.append(automatic[-1]/min(runs["cpu"]["seconds"], runs["accelerator"]["seconds"]))
    _require(max(diffs) <= TOL, "Reference or reload difference exceeds limit")
    return dict(submissions=38, trainings=76, max_gap=max(diffs), winners=winners, choices=actions,
                median_gap_pct=100*(median(delays)-1), worst_gap_pct=100*(max(delays)-1),
                vs_fastest_serial_median_pct=100*(median(vs_serial)-1), geometric_gap=effect(delays),
                fastest_total_s=sum(fastest), chosen_total_s=sum(automatic), collection_s=collection,
                chosen_including_collection_s=collection+sum(automatic))


def verify(data, wheel=None):
    _require(data.get("passed") is True and data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}),
             "Incomplete or edited receipt")
    if wheel is not None:
        _require(data["wheel_sha256"] == sha256(wheel.read_bytes()).hexdigest(), "Different wheel")
    result = evaluate(data)
    _require(result == data["summary"], "Summary does not reproduce")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--wheel", type=Path)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--output", type=Path)
    options.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.check:
        print(json.dumps(verify(_load(args.check), args.wheel)))
        return
    if not args.wheel or args.output.exists():
        p.error("Supply --wheel and a new --output")
    install = check_installation(args.wheel, skip_replay=True)
    data = dict(protocol="experiment-cli-v1", accelerator=args.accelerator, wheel_sha256=install["wheel"]["sha256"],
                version=install["version"], recipe_sha256=sha256(RECIPE.read_bytes()).hexdigest(), blocks=[])
    try:
        with TemporaryDirectory() as directory:
            for i, (seeds, order) in enumerate(_blocks()):
                block = dict(seeds=seeds, order=order, runs={})
                data["blocks"].append(block)
                for mode in order:
                    row = _collect(Path(directory), i, mode, seeds, args.accelerator)
                    block["runs"][mode] = row
                    print(i, mode, round(row["seconds"], 3), row["selected"], file=sys.stderr, flush=True)
        data["summary"] = evaluate(data)
        data["passed"] = True
        data["sha256"] = _digest(data)
        print(json.dumps(verify(data, args.wheel)))
    except Exception as exc:
        data.update(passed=False, error=type(exc).__name__)
        data.pop("sha256", None)
        raise
    finally:
        write_json_atomic(args.output, data, indent=2, overwrite=False)


if __name__ == "__main__":
    main()
