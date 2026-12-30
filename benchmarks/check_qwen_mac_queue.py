"""Publish and replay the dev51 two-Mac Qwen queue study without training."""
import argparse
from copy import deepcopy
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest_p.experiments import ExperimentHistory
from benchmarks.check_qwen_macs import (FIXTURE, HOSTS, VERSIONS, WORKERS, _hash,
                                        _integer, _number, _require, _sources)
from benchmarks.qwen_mac_worker import LABEL, VERSION, write
from benchmarks.qwen_queue_quality import compare_seed
from benchmarks.summarize_qwen_trials import _load
from examples.qwen_mac_queue import DRIVER, PLACEMENTS, SOURCES, TASKS, decide, rounds

DEFAULT = Path(__file__).with_name("qwen-mac-queue-dev51.json")
ENGINE = "196ea5a0fecaee9cbbebb763fb9c21d842c846e62af7a8cc457ad790e597a2e0"
WEIGHTS = dict(bytes=988097824, files=1, tensors=290,
               sha256="898bd10295f0b90d8c2074234dd0c41ca21cb08fcdee69f34887ca1c5224f200")


def public_plan(plan):
    """Drop wall-clock timestamps, environment keys and local history identifiers."""
    if plan is None:
        return None
    return dict(selected=plan["selected"], fastest=plan["fastest"], reason=plan["reason"],
                min_gain=plan["min_gain"], plans=plan["plans"],
                observations=plan["history"]["observations"], status=plan["history"]["status"])


def _read_request(folder, aliases):
    record = _load(folder / "request.json")
    record["plan"] = public_plan(record["plan"])
    for task in record["execution"]["tasks"]:
        result = task["attempts"][0]["result"]
        raw = result["report"]
        _integer(result["seed"], "seed", 0)
        _require(result["label"] in LABEL.values(), "Unknown placement")
        name = f"{result['seed']}-{result['label']}.json"
        _require(raw == _load(folder / name), "Worker result changed after execution")
        for worker in raw["workers"]:
            worker["host_sha256"] = aliases[worker["host_sha256"]]
    return record


def collect(root, absence=None):
    meta = _load(root / "workers.json")
    hosts = meta.pop("hosts")
    _require(len(hosts) == len(set(hosts)) == 2, "Expected two distinct worker identities")
    for value in hosts:
        _hash(value, "worker identity")
    aliases = dict(zip(hosts, HOSTS))
    schedule = _load(root / "schedule.json")
    seed = schedule[0]["first_seed"]
    _require(schedule == rounds(seed), "Changed order or seeds")
    output = []
    for row in schedule:
        group = root / str(row["first_seed"])
        requests = [_read_request(group / mode, aliases) for mode in row["order"]]
        output.append(dict(requests=requests, quality=_load(group / "quality.json")))
    return dict(kind="qwen-mac-queue-dev51", inputs=meta, controller=_load(root / "sources.json"),
                replay_driver=_sources([DRIVER])[DRIVER],
                absence=_read_request(absence, aliases) if absence else None,
                preflight=_load(root / f"{seed}-preflight.json"), trials=output)


def _inputs(data, check_sources):
    _require(data["kind"] == "qwen-mac-queue-dev51", "Unexpected archive type")
    meta = data["inputs"]
    _require(meta.keys() == {"engine", "versions", "files"} and meta["engine"] == ENGINE
             and meta["versions"] == {**VERSIONS, "forest-p": VERSION}, "Wrong worker environment")
    files = meta["files"]
    _require(files.keys() == set(WORKERS) | FIXTURE.keys() and all(files[k] == v for k, v in FIXTURE.items())
             and set(data["controller"]) == set(SOURCES), "Wrong script or input set")
    for name, value in [*files.items(), *data["controller"].items()]:
        _hash(value, name)
    _hash(data["replay_driver"], "replay driver")
    if check_sources:
        replay = {**data["controller"], DRIVER: data["replay_driver"]}
        _require(files == {**_sources(WORKERS), **FIXTURE} and replay == _sources(SOURCES),
                 "Source files differ from this study")
    pre = data["preflight"]
    _number(pre["wall_seconds"], "preflight time", positive=True)
    _require(pre["kind"] == "qwen-preflight-v1" and pre["passed"] is True and pre["ssh_tunnel"] is True
             and pre["physical_hosts_checked"] is True and pre["transport"] == "TCPStore"
             and pre["checkpoint"]["enabled"] is False and pre["weights"] == WEIGHTS, "Invalid preflight")
    seed = pre["contract"]["seed"]
    _integer(seed, "seed", 0)
    return rounds(seed)


def _timing(task, span):
    _require(task["quality_ok"] is True and task["retries"] == 0 and len(task["attempts"]) == 1,
             "Unsuccessful or retried task")
    attempt = task["attempts"][0]
    _require(attempt["attempt"] == 1 and attempt["failure"] is None and attempt["error_type"] is None
             and attempt["quality_ok"] is True, "Failed attempt")
    start, end = task["start_seconds"], task["end_seconds"]
    _number(start, "start")
    _number(end, "end", positive=True)
    _require(0 <= start < end <= span and attempt["start_seconds"] == start and attempt["end_seconds"] == end
             and attempt["elapsed_seconds"] == end - start, "Impossible attempt interval")
    result = attempt["result"]
    _require(result["quality_ok"] is True and result["report"]["wall_seconds"] <= end - start,
             "Worker time exceeds outer time")
    return result


def _waves(mode, plan):
    if not plan or not plan["selected"]:
        return [list(TASKS)] if mode == "split" else [[name] for name in TASKS]
    schedule = plan["plans"][plan["selected"]]["schedule"]
    if max(t["start_seconds"] for t in schedule) < min(t["end_seconds"] for t in schedule):
        return [list(TASKS)]
    return [[t["task"]] for t in sorted(schedule, key=lambda t: t["start_seconds"])]


def _check_request(history, row, seed, mode, runs, prior, *, peer=True):
    _require(row["first_seed"] == seed and row["requested"] == mode and row["peer"] is peer,
             "Wrong seed, order or helper")
    decision, plan = decide(history, peer, mode)
    mapping = {k: list(v) for k, v in decision["assignments"].items()}
    _require(row["assignments"] == mapping and row["chosen"] == decision["chosen"]
             and row["reason"] == decision["reason"] and row["plan"] == public_plan(plan),
             "Choice or forecast differs from replay of the first two rounds")
    report = row["execution"]
    _number(row["seconds"], "request duration", positive=True)
    _number(report["makespan_seconds"], "execution duration", positive=True)
    _require(report["makespan_seconds"] <= row["seconds"] and report["quality_ok"] is True
             and report["failed_tasks"] == [] and report["failed_attempts"] == report["retries"] == 0
             and report["selected"] == ((plan and plan["selected"]) or "assigned"), "Execution mismatch")
    tasks = {t["task"]: t for t in report["tasks"]}
    _require(len(report["tasks"]) == 2 and set(tasks) == set(TASKS), "Expected two distinct tasks")
    for offset, name in enumerate(TASKS):
        task = tasks[name]
        result = _timing(task, report["makespan_seconds"])
        group = tuple(mapping[name])
        receipt = result["report"]
        _require(task["resources"] == mapping[name] and LABEL[group] == result["label"]
                 and result["seed"] == receipt["contract"]["seed"] == seed + offset, "Misrouted task")
        _require([w["host_sha256"] for w in receipt["workers"]] == [HOSTS["ab".index(v)] for v in group],
                 "Worker does not match assigned host")
        runs[seed + offset].append((result["label"], receipt))
    waves = _waves(mode, plan)
    overlap = min(t["end_seconds"] for t in tasks.values()) - max(t["start_seconds"] for t in tasks.values())
    if len(waves) == 1:
        _require(overlap > 0 and mapping == {"first": ["a"], "second": ["b"]}, "No actual split overlap")
    else:
        _require(tasks[waves[0][0]]["end_seconds"] <= tasks[waves[1][0]]["start_seconds"],
                 "Expected serial execution")
    evidence = report["history"]
    _require(evidence["status"] == "recorded" and evidence["batches"] == len(waves)
             and len(evidence["outcomes"]) == len(waves), "Missing history receipt")
    for wave, outcome in zip(waves, evidence["outcomes"]):
        _require(outcome["assignments"] == {k: mapping[k] for k in wave} and outcome["accepted"] is True
                 and outcome["reason"] is None and not outcome["failures"], "History rejected a batch")
    if prior:
        # Replay recorded durations using dev51's actual aggregation and stability
        # rules. Only the two prior rounds may update the temporary history.
        copy = deepcopy(report)
        history._save(history._key(), copy, waves, None, explain=True)
        _require(copy["history"] == evidence, "Cannot reproduce history write")
    return max(0., overlap)


def _summary(entries):
    prior = [r for r in entries if r["prior"]]
    held = [r for r in entries if not r["prior"]]
    cost = sum(sum(r["seconds"].values()) for r in prior)
    savings = []
    for row in held:
        t = row["seconds"]
        best = min(PLACEMENTS, key=t.get)
        single = min(t["local"], t["remote"])
        savings.append(single - t["auto"])
        row.update(best=best, gap_percent=100 * (t["auto"] / t[best] - 1),
                   vs_single_percent=100 * (1 - t["auto"] / single),
                   split_vs_single_percent=100 * (1 - t["split"] / single),
                   vs_joint_percent=100 * (1 - t["auto"] / t["joint"]))
    mean_saving = sum(savings) / len(held)
    gaps = [r["gap_percent"] for r in held]
    return dict(rounds=entries, requests=sum(len(r["seconds"]) for r in entries),
                prior_cost_seconds=cost, mean_saving_seconds=mean_saving,
                projected_break_even=ceil(cost / mean_saving) if mean_saving > 0 else None,
                medians={mode: median(r["seconds"][mode] for r in held) for mode in (*PLACEMENTS, "auto")},
                median_gap_percent=median(gaps), worst_gap_percent=max(gaps),
                median_savings_vs_single_percent=median(r["vs_single_percent"] for r in held),
                median_split_savings_vs_single_percent=median(r["split_vs_single_percent"] for r in held),
                median_savings_vs_joint_percent=median(r["vs_joint_percent"] for r in held),
                max_delta={k: max(r["delta"][k] for r in entries) for k in entries[0]["delta"]})


def _split_only(trials, folder):
    """Counterfactual replay with only actual parallel receipts, in original order."""
    history = ExperimentHistory(folder, "qwen-lora-32x2", "split-only")
    steps = []
    for trial in trials[:2]:
        row = next(r for r in trial["requests"] if r["requested"] == "split")
        copy = deepcopy(row["execution"])
        history._save(history._key(), copy, [list(TASKS)], None)
        decision, plan = decide(history, True, "auto")
        obs, = plan["history"]["observations"]
        steps.append(dict(seconds=row["seconds"], samples=obs["samples"], rejection=obs["rejection"],
                          chosen=decision["chosen"], selected=plan["selected"]))
    return dict(replay=steps, cost_seconds=sum(r["seconds"] for r in steps),
                missing_helper=decide(history, False, "auto")[0]["chosen"])


def verify(data, *, check_sources=False):
    schedule = _inputs(data, check_sources)
    entries = []
    absence = None
    with TemporaryDirectory() as folder:
        history = ExperimentHistory(folder, "qwen-lora-32x2", "public-replay")
        for trial, entry in zip(data["trials"], schedule, strict=True):
            first = entry["first_seed"]
            runs = {first: [], first + 1: []}
            summary = dict(first_seed=first, prior=entry["prior"], seconds={}, overlap={})
            for row, mode in zip(trial["requests"], entry["order"], strict=True):
                overlap = _check_request(history, row, first, mode, runs, entry["prior"])
                summary["seconds"][mode] = row["seconds"]
                if overlap > 0:
                    summary["overlap"][mode] = overlap
                if mode == "auto":
                    summary["chosen"] = row["chosen"]
                    plan = row["plan"]
                    summary["predicted_seconds"] = (plan["plans"][plan["selected"]]["makespan_seconds"]
                                                    if plan["selected"] else None)
            quality = {str(seed): compare_seed(receipts) for seed, receipts in runs.items()}
            _require(quality == trial["quality"], "Published quality differences are inconsistent")
            if not entries:
                contract = dict(runs[first][0][1]["contract"])
                for name in ("trainable_parameters", "initial_adapter_sha256", "frozen_sha256"):
                    contract.pop(name)
                _require(data["preflight"]["contract"] == dict(contract, devices=["mps", "mps"], mode="physical"),
                         "Preflight used a different recipe")
            summary["delta"] = {k: max(q[k] for q in quality.values()) for k in quality[str(first)]}
            entries.append(summary)
            if len(entries) == 3 and data.get("absence") is not None:
                # Additional run with the SSH master closed. Compare the same
                # seeds but keep it out of all performance aggregates.
                extra = data["absence"]
                _check_request(history, extra, first, "auto", runs, False, peer=False)
                _require(extra["chosen"] == "local", "Missing helper should leave only the local worker")
                absence = dict(first_seed=first, seconds=extra["seconds"], chosen=extra["chosen"],
                               quality={str(seed): compare_seed(rows) for seed, rows in runs.items()})
        split_only = _split_only(data["trials"], Path(folder) / "split-only")
    return {**_summary(entries), "same_driver": data["replay_driver"] == data["controller"][DRIVER],
            "split_only": split_only, "absence": absence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--absence", type=Path, help="Extra auto request with helper absent, first held-out pair")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if bool(args.collect) != bool(args.output):
        parser.error("--collect and --output must be used together")
    if args.absence and not args.collect:
        parser.error("--absence needs --collect")
    data = collect(args.collect, args.absence) if args.collect else _load(args.input)
    summary = verify(data, check_sources=args.check_sources)
    if args.collect:
        write(args.output, data)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
