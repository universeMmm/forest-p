"""Collect or replay a dev51 cold-start adapter delivery study without invoking workers."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_p.experiments import ExperimentHistory, batch_confirmation
from examples.qwen_deliver import PLACEMENTS, SPLIT, TASKS, WORKLOAD, choose, schedule, sources
from benchmarks.check_qwen_mac_queue import ENGINE, WEIGHTS, _timing, _waves, public_plan
from benchmarks.check_qwen_macs import (FIXTURE, HOSTS, VERSIONS, WORKERS, _hash, _integer,
                                        _number, _require, _sources)
from benchmarks.qwen_delivery import training_only, verify_export
from benchmarks.qwen_mac_worker import LABEL, VERSION, write
from benchmarks.qwen_queue_quality import compare_seed
from benchmarks.summarize_qwen_trials import TOLERANCE, _load

DEFAULT = Path(__file__).with_name("qwen-cold-dev51.json")


def _projection(plan):
    if plan is None:
        return None
    return dict(**public_plan(plan), coverage=plan["history"]["coverage"],
                fallback=plan["history"]["fallback"])


def collect(root, reload_path):
    manifest = _load(root / "manifest.json")
    meta = manifest["workers"]
    hosts = meta.pop("hosts")
    _require(len(hosts) == len(set(hosts)) == 2, "Expected two distinct Macs")
    for host in hosts:
        _hash(host, "host identity")
    aliases = dict(zip(hosts, HOSTS))
    rows = manifest["schedule"]
    first = rows[0]["first_seed"]
    _integer(first, "start seed", 0)
    _require(rows == schedule(first), "Invalid schedule")
    trials = []
    for row in rows:
        group = root / str(row["first_seed"])
        requests = []
        for mode in row["order"]:
            folder = group / mode
            request = _load(folder / "request.json")
            request["plan"] = _projection(request["plan"])
            for task in request["execution"]["tasks"]:
                result = task["attempts"][0]["result"]
                _integer(result["seed"], "seed", 0)
                output = folder / f"seed-{result['seed']}"
                report = result["report"]
                _require(report == _load(output / "report.json"), "Receipt changed after delivery")
                verify_export(report, output / "adapter")
                for worker in report["workers"]:
                    worker["host_sha256"] = aliases[worker["host_sha256"]]
            requests.append(request)
        trials.append(dict(requests=requests, quality=_load(group / "quality.json")))
    return dict(kind="qwen-cold-dev51", inputs=meta, controller=manifest["sources"],
                preflight=_load(root / f"{first}-preflight.json"), trials=trials, reload=_load(reload_path))


def _inputs(data, check_sources):
    meta = data["inputs"]
    _require(data["kind"] == "qwen-cold-dev51" and meta.keys() == {"engine", "versions", "files"}
             and meta["engine"] == ENGINE and meta["versions"] == {**VERSIONS, "forest-p": VERSION},
             "Unexpected worker version or engine")
    files = meta["files"]
    _require(files.keys() == set(WORKERS) | FIXTURE.keys() and all(files[k] == v for k, v in FIXTURE.items())
             and data["controller"].keys() == sources().keys(), "Unexpected source or input set")
    for k, digest in [*files.items(), *data["controller"].items()]:
        _hash(digest, k)
    if check_sources:
        _require(data["controller"] == sources() and files == {**_sources(WORKERS), **FIXTURE},
                 "Source files differ from this study")
    pre = data["preflight"]
    _number(pre["wall_seconds"], "preflight", positive=True)
    _require(pre["kind"] == "qwen-preflight-v1" and pre["passed"] is True and pre["physical_hosts_checked"] is True
             and pre["ssh_tunnel"] is True and pre["transport"] == "TCPStore" and pre["weights"] == WEIGHTS
             and pre["checkpoint"]["enabled"] is False, "Incorrect preflight")
    seed = pre["contract"]["seed"]
    _integer(seed, "seed", 0)
    return schedule(seed)


def _replay_plan(history, request, row, mode):
    first = row["first_seed"]
    _require(request["peer"] is True and request["requested"] == mode
             and request["remaining"] == row["remaining"] and request["first_seed"] == first,
             "Wrong order, peer, horizon or seed")
    decision, plan = choose(history, True, mode, row["remaining"])
    _require(request["decision"] == decision and request["plan"] == _projection(plan),
             "Cannot reproduce the decision from preceding learning requests")
    report = request["execution"]
    execute = decision["action"] == "execute"
    selected = plan["selected"] if execute else "assigned"
    _require(report["selected"] == selected and report["quality_ok"] is True and not report["failed_tasks"]
             and report["failed_attempts"] == report["retries"] == 0, "Failed or retried delivery")
    if execute:
        mapping = {r["task"]: r["resources"] for r in plan["plans"][selected]["schedule"]}
    else:
        mapping = {k: list(v) for k, v in PLACEMENTS[decision["chosen"]].items()}
    action = decision["action"]
    advice = batch_confirmation(plan, SPLIT) if action == "confirm" else None
    fallback = None
    if action in ("first", "local"):
        hint = plan["history"]["fallback"]
        fallback = dict(name=hint["suggested"], reason=hint["reason"])
    _require(report.get("confirmation") == advice and report.get("fallback") == fallback,
             "Wrong confirmation or fallback")
    return mapping, _waves(decision["chosen"], plan if execute else None)


def _request(history, request, row, mode, runs, exports):
    mapping, waves = _replay_plan(history, request, row, mode)
    first = row["first_seed"]
    report = request["execution"]
    span = report["makespan_seconds"]
    _number(span, "makespan", positive=True)
    _number(request["seconds"], "request duration", positive=True)
    _require(span <= request["seconds"], "Total time shorter than execution")
    tasks = {t["task"]: t for t in report["tasks"]}
    _require(len(report["tasks"]) == len(tasks) == 2 and tasks.keys() == set(TASKS), "Incorrect task set")
    for i, name in enumerate(TASKS):
        task = tasks[name]
        result = _timing(task, span)
        seed = first + i
        raw = result["report"]
        label = LABEL[tuple(mapping[name])]
        _require(task["resources"] == mapping[name] and result["label"] == label
                 and result["seed"] == raw["contract"]["seed"] == seed, "Misrouted delivery")
        _require([w["host_sha256"] for w in raw["workers"]] == [HOSTS["ab".index(v)] for v in mapping[name]],
                 "Wrong worker identity")
        verify_export(raw)
        runs[seed].append((label, training_only(raw)))
        exports[f"{first}/{mode}/seed-{seed}/adapter"] = raw
    overlap = min(t["end_seconds"] for t in tasks.values()) - max(t["start_seconds"] for t in tasks.values())
    if len(waves) == 1:
        _require(overlap > 0 and mapping == {"first": ["a"], "second": ["b"]}, "Missing real overlap")
    else:
        _require(tasks[waves[0][0]]["end_seconds"] <= tasks[waves[1][0]]["start_seconds"],
                 "Expected serial execution")
    # Only the learning path can feed the next decision. Replay dev51's actual
    # aggregation from measured start/end times, with fresh temporary clocks.
    evidence = report["history"]
    _require(evidence["status"] == "recorded" and evidence["batches"] == len(waves)
             and len(evidence["outcomes"]) == len(waves), "Invalid history receipt")
    for wave, outcome in zip(waves, evidence["outcomes"]):
        _require(outcome["assignments"] == {k: mapping[k] for k in wave} and outcome["accepted"] is True
                 and outcome["reason"] is None and not outcome["failures"], "Rejected history evidence")
    if mode == "learn":
        replay = deepcopy(report)
        history._save(history._key(), replay, waves, None, explain=True)
        _require(replay["history"] == evidence, "Different history outcome")
    return max(overlap, 0.)


def _reload(proof, exports):
    _require(proof["kind"] == "qwen-deliveries-v1" and proof["device"] in ("cpu", "mps")
             and proof["versions"] == {k: VERSIONS[k] for k in ("torch", "peft", "transformers")}
             and proof["count"] == len(proof["deliveries"]) == len(exports)
             and proof["tolerance"] == TOLERANCE, "Incomplete reload verification")
    remaining = exports.copy()
    gaps = []
    for entry in proof["deliveries"]:
        path = entry["path"]
        _require(path in remaining, "Repeated or unrecognized adapter path")
        report = remaining.pop(path)
        export = report["adapter_export"]
        _require(entry["seed"] == report["contract"]["seed"]
                 and proof["frozen_sha256"] == report["contract"]["frozen_sha256"]
                 and entry["adapter_sha256"] == report["workers"][0]["adapter_sha256"]
                 and entry["sha256"] == export["sha256"] and entry["config_sha256"] == export["config_sha256"],
                 "Reloaded weights do not match the delivered model")
        _number(entry["validation_loss"], "reloaded loss")
        gap = abs(entry["validation_loss"] - report["validation_loss"])
        _require(entry["reported_loss"] == report["validation_loss"] and gap == entry["gap"]
                 and gap <= TOLERANCE and entry["validation_tokens"] == report["validation_tokens"],
                 "Invalid validation result after loading")
        gaps.append(gap)
    _require(not remaining and proof["max_gap"] == max(gaps), "Reload coverage or maximum gap changed")
    return dict(count=len(gaps), device=proof["device"], max_gap=max(gaps))


def _summary(rows):
    totals = {mode: sum(row["seconds"][mode] for row in rows) for mode in ("learn", *PLACEMENTS)}
    best_single = min(totals["local"], totals["remote"])
    gaps = []
    for row in rows:
        times = row["seconds"]
        best = min(PLACEMENTS, key=times.get)
        row["best"] = best
        row["gap_percent"] = 100 * (times["learn"] / times[best] - 1)
        gaps.append(row["gap_percent"])
    return dict(rounds=rows, totals=totals, gap_percent=100 * (totals["learn"] / min(totals[m] for m in PLACEMENTS) - 1),
                saved_vs_best_fixed_single_percent=100 * (1 - totals["learn"] / best_single),
                saved_vs_joint_percent=100 * (1 - totals["learn"] / totals["joint"]),
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                max_delta={k: max(row["delta"][k] for row in rows) for k in rows[0]["delta"]})


def verify(data, *, check_sources=False):
    order = _inputs(data, check_sources)
    rows, exports = [], {}
    with TemporaryDirectory() as folder:
        history = ExperimentHistory(folder, WORKLOAD, "cold-replay")
        for row, trial in zip(order, data["trials"], strict=True):
            first = row["first_seed"]
            runs = {first: [], first + 1: []}
            entry = dict(first_seed=first, seconds={}, overlap={})
            for mode, record in zip(row["order"], trial["requests"], strict=True):
                overlap = _request(history, record, row, mode, runs, exports)
                entry["seconds"][mode] = record["seconds"]
                if overlap > 0:
                    entry["overlap"][mode] = overlap
                if mode == "learn":
                    entry["decision"] = record["decision"]
            quality = {str(seed): compare_seed(samples) for seed, samples in runs.items()}
            _require(quality == trial["quality"], "Quality summary differs from controls")
            if not rows:
                contract = dict(runs[first][0][1]["contract"])
                for field in ("trainable_parameters", "initial_adapter_sha256", "frozen_sha256"):
                    contract.pop(field)
                _require(data["preflight"]["contract"] == dict(contract, devices=["mps", "mps"], mode="physical"),
                         "Different preflight inputs")
            entry["delta"] = {k: max(q[k] for q in quality.values()) for k in quality[str(first)]}
            rows.append(entry)
    result = _summary(rows)
    result["reload"] = _reload(data["reload"], exports)
    result["bytes_per_adapter"] = sorted({r["adapter_export"]["bytes"] for r in exports.values()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT)
    p.add_argument("--collect", type=Path)
    p.add_argument("--reload", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--check-sources", action="store_true")
    args = p.parse_args()
    if len({bool(args.collect), bool(args.reload), bool(args.output)}) != 1:
        p.error("Use --collect, --reload and --output together")
    data = collect(args.collect, args.reload) if args.collect else _load(args.input)
    result = verify(data, check_sources=args.check_sources)
    if args.collect:
        write(args.output, data)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
