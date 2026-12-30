"""Replay dev52 dual SSH loss and explicit recovery. Only collect trusted checkpoints with torch."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import (FIXTURE, HOSTS, VERSIONS, WORKERS, _hash, _integer, _number, _require,
                                        _sources)
from benchmarks.check_qwen_ssh import ENGINE, _audit, _commits
from benchmarks.qwen_cluster import _digest, _json
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_link_state import EXACT, _history
from benchmarks.qwen_reconnect_quality import verify_runs
from benchmarks.qwen_ssh_session import VERSION, _load, _saved_state, generations, write
from benchmarks.reload_qwen_link import RECONNECT_PHASES, verify_reloads
from benchmarks.run_qwen_reconnect import SOURCES, order


ARCHIVE = Path(__file__).with_name("qwen-reconnect-dev52.json")
ROUTES = ("same", "shrink")
PAIR = ("exit_codes cut master_lost detected_seconds stop_seconds exit_seconds confirmed_seconds "
        "peer_observed groups_gone before after report_published adapter_published")
SINGLE = "pair resume shrink export exit_codes seconds before after cut report_published adapter_published"


def _fields(row, names):
    _require(isinstance(row, dict) and row.keys() == set(names.split()), "Unexpected receipt fields")


def _collect_branch(root, label, workers):
    resumed, single = label != "reference", label == "shrink"
    done = root / ("restart" if resumed else "job")
    job = done / ("single" if single else "pair")
    expected = workers["hosts"][:1 if single else 2]
    _require(_load(done / "workers.json") == dict(workers, hosts=expected), "Different launch environment")
    report = _load(job / "report.json")
    verify_export(report, job / "adapter")
    _require([w["host_sha256"] for w in report["workers"]] == expected, "Different host or rank")
    for rank, worker in enumerate(report["workers"]):
        worker["host_sha256"] = HOSTS[rank]
    command = _load(job / "command.json")
    snapshots = root / "checkpoints"
    _require(generations(snapshots) == command["after"], "Checkpoints changed after exit")
    result = dict(command=command, completed=_load(done / "completed.json"), report=report,
                  split=_audit(snapshots, 16, "fault"), final=_audit(snapshots, 32, label))
    if resumed:
        fault = root / "fault"
        _require(_load(fault / "workers.json") == workers and _saved_state(snapshots) == {"status": "verified"},
                 "Wrong interrupted pair or unverified recovery journal")
        _require(not any(os.path.lexists(fault / name) for name in
                         ("completed.json", "single", "pair/report.json", "pair/adapter"))
                 and not any(os.path.lexists(root / ("denied-" + name)) for name in ("pair", "single", "missing")),
                 "Unexpected output from interrupted or refused run")
        # Never copy the recovery journal, logs, worker identifiers or local paths.
        result.update(lost=_load(fault / "pair/command.json"), refusal=_load(root / "refusal.json"),
                      rechecked=_load(done / "rechecked.json"))
    return result


def collect(folder):
    roots = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: int(p.name))
    _require(len(roots) == 3, "Expected three seed directories")
    workers = _load(roots[0] / "reference/job/workers.json")
    hosts = workers["hosts"]
    _require(isinstance(hosts, list) and len(hosts) == 2 and hosts[0] != hosts[1], "Need two distinct hosts")
    for host in hosts:
        _hash(host, "host identity")
    inputs = {k: v for k, v in workers.items() if k != "hosts"}
    trials = []
    sources = _load(roots[0] / "manifest.json")["sources"]
    for root in roots:
        plan = _load(root / "manifest.json")
        _fields(plan, "seed order sources")
        _require(str(plan["seed"]) == root.name and plan.pop("sources") == sources, "Different trial inputs")
        for label in ("reference", *ROUTES):
            plan[label] = _collect_branch(root / label, label, workers)
        trials.append(plan)
    data = dict(kind="qwen-reconnect-dev52", inputs=inputs, sources=sources, trials=trials)
    encoded = _json(data)
    _require(all(h not in encoded for h in hosts), "Unredacted host identifier")
    return data


def _inventory(rows, steps):
    _commits(rows, steps)
    for row in rows:
        _fields(row, "step expected sha256 bytes intact")


def _interruption(branch):
    lost, refusal, check = (branch[k] for k in ("lost", "refusal", "rechecked"))
    _fields(lost, PAIR)
    cut = lost["cut"]
    _fields(cut, "committed seconds master_exit observer_exit")
    _require(_json(cut) == _json(dict(committed=16, seconds=cut["seconds"], master_exit=0, observer_exit=0))
             and _json(lost["exit_codes"]) == "[-15,255]" and lost["before"] == []
             and lost["master_lost"] is lost["peer_observed"] is True
             and lost["groups_gone"] is lost["report_published"] is lost["adapter_published"] is False,
             "Expected an unconfirmed dual SSH interruption without delivery")
    _inventory(lost["after"], [8, 16])
    _require(_json(refusal) == _json(dict(pair=3, single=3, missing=3, unchanged=True)), "Unsafe retry")
    _fields(check, "hosts_match groups_gone inventory_sha256 seconds")
    command = branch["command"]
    _require(check["groups_gone"] is check["hosts_match"] is True
             and check["inventory_sha256"] == _digest(lost["after"])
             and _json(lost["after"]) == _json(command["before"]) == _json(command["after"][:2]),
             "Unconfirmed exit or changed checkpoint inventory")
    start = cut["seconds"]
    for value in (start, lost["detected_seconds"], lost["stop_seconds"], lost["exit_seconds"],
                  lost["confirmed_seconds"], check["seconds"]):
        _number(value, "interruption clock", positive=True)
    _require(start <= lost["detected_seconds"] <= lost["stop_seconds"] - 1
             and lost["stop_seconds"] <= lost["exit_seconds"] <= lost["confirmed_seconds"],
             "Impossible failure timeline")
    # Only the two local commands have exited here. The remote group is
    # confirmed absent later, during the explicit retry.
    return dict(stop_s=lost["exit_seconds"] - start, pending_s=lost["confirmed_seconds"] - start,
                recheck_s=check["seconds"])


def _checkpoint(branch, label, seed, step):
    report = branch["report"]
    row = branch["split" if step == 16 else "final"]
    _fields(row, "sha256 seed step adapter content history_sha256 prefix_sha256 valid_tokens")
    entry = branch["command"]["after"][step // 8 - 1]
    _integer(row["step"], "checkpoint step")
    _integer(row["seed"], "checkpoint seed", 0)
    _integer(row["valid_tokens"], "checkpoint tokens")
    _require(row["step"] == step and row["seed"] == seed and row["sha256"] == entry["sha256"]
             and set(row["content"]) == set(EXACT), "Wrong state receipt")
    for digest in (row["adapter"], *row["content"].values()):
        _hash(digest, "checkpoint content")
    history = _history(report["history"][:step], "fault" if step == 16 else label)
    _require(all(row[k] == v for k, v in history.items()), "Different checkpoint history")
    if step == 32:
        _require(row["adapter"] == report["workers"][0]["adapter_sha256"]
                 and row["sha256"] == report["recovery"]["checkpoint_sha256"]
                 and entry["bytes"] == report["recovery"]["checkpoint_bytes"], "Wrong final checkpoint")


def _public_report(report, single):
    # The training report is the only record copied from the worker. Restrict
    # its schema so new diagnostic fields cannot silently enter a public run.
    _fields(report, "adapter_export byte_scope contract history optimizer_steps physical_hosts_checked "
            "recovery time_scope training_seconds transport valid_tokens validation_before "
            "validation_before_seconds validation_loss validation_seconds validation_tokens workers "
            "wall_seconds" + ("" if single else " ssh_tunnel"))
    _fields(report["contract"], "alpha batch_size config_sha256 devices dtype frozen_sha256 initial_adapter_sha256 "
            "lora_rank lr max_length mode model peft seed steps targets train_sha256 trainable_parameters "
            "transformers validation_sha256")
    _fields(report["recovery"], "checkpoint_bytes checkpoint_sha256 executed_steps interval omit_frozen "
            "resumed_from_step retired_samples_by_rank")
    _fields(report["adapter_export"], "bytes config_sha256 parameter_count sha256 tensor_count")
    for worker in report["workers"]:
        _fields(worker, "adapter_sha256 cpu_threads device frozen_sha256 gradient_store_seconds gradient_upload_bytes "
                "host_sha256 microbatch_size node_rank rank resumed_from_step samples starts torch trainer_init_seconds "
                "trajectory_sha256 weight_store_seconds weights_download_bytes")
    for row in report["history"]:
        _fields(row, "allocations loss valid_tokens")


def _success(branch, label, seed, recheck_s=0, *, recovery_fields="lost refusal rechecked"):
    resumed, single = label != "reference", label == "shrink"
    _fields(branch, "command completed report split final" + (" " + recovery_fields if resumed else ""))
    cmd, done, report = (branch[k] for k in ("command", "completed", "report"))
    _public_report(report, single)
    _fields(cmd, SINGLE if single else PAIR)
    _inventory(cmd["after"], [8, 16, 24, 32])
    _require(cmd["cut"] is None and cmd["report_published"] is cmd["adapter_published"] is True
             and (resumed or cmd["before"] == []), "Invalid successful launch")
    if single:
        _require(_json(cmd["exit_codes"]) == "[0]" and cmd["pair"] is False
                 and cmd["shrink"] is cmd["resume"] is cmd["export"] is True, "Wrong single launch")
        duration = elapsed = cmd["seconds"]
    else:
        _require(_json(cmd["exit_codes"]) == "[0,0]" and cmd["detected_seconds"] is cmd["stop_seconds"] is None
                 and cmd["master_lost"] is cmd["peer_observed"] is cmd["groups_gone"] is False, "Wrong pair launch")
        duration, elapsed = cmd["exit_seconds"], cmd["confirmed_seconds"]
    _fields(done, "phase automatic seconds resumed_from_step validation_loss")
    _integer(done["resumed_from_step"], "resume cursor", 0)
    _require(done["automatic"] is False and done["phase"] == ("single" if single else "pair")
             and done["resumed_from_step"] == (16 if resumed else 0)
             and done["validation_loss"] == report["validation_loss"], "Invalid explicit completion")
    for value in (duration, elapsed, done["seconds"]):
        _number(value, "completion clock", positive=True)
    _require(report["wall_seconds"] <= duration <= elapsed and elapsed + recheck_s <= done["seconds"],
             "Missing recheck, launch or shutdown time")
    for step in (16, 32):
        _checkpoint(branch, label, seed, step)
    return dict(completed_s=done["seconds"], trainer_s=elapsed)


def _trial(trial):
    _fields(trial, "seed order reference same shrink")
    seed, ref = trial["seed"], trial["reference"]
    _integer(seed, "seed", 0)
    _require(trial["order"] == order(seed) and ref["report"]["contract"]["seed"] == seed,
             "Different seed or execution order")
    result = dict(seed=seed, reference_s=_success(ref, "reference", seed)["completed_s"])
    for label in ROUTES:
        branch = trial[label]
        timings = _interruption(branch)
        timings.update(_success(branch, label, seed, timings["recheck_s"]))
        # Independent torch.save serializations may differ. Compare all
        # logical state digests including AdamW and each rank's RNG.
        for key in (("split", "final") if label == "same" else ("split",)):
            _require(dict(ref[key], sha256=None) == dict(branch[key], sha256=None),
                     "Different committed state")
        quality = verify_runs(ref["report"], branch["report"], HOSTS, single=label == "shrink")
        result[label] = dict(**timings, quality=quality)
    return result


def verify(data, *, check_sources=False, reloads=()):
    try:
        _fields(data, "kind inputs sources trials")
        trials, inputs, sources = data["trials"], data["inputs"], data["sources"]
        _require(data["kind"] == "qwen-reconnect-dev52" and len(trials) == 3, "Expected three controls")
        seeds = [trial["seed"] for trial in trials]
        _require(seeds == list(range(seeds[0], seeds[0] + 3)), "Different or duplicate seeds")
        _fields(inputs, "versions engine files")
        files = inputs["files"]
        _require(inputs["versions"] == {**VERSIONS, "forest-p": VERSION} and inputs["engine"] == ENGINE
                 and set(files) == set(WORKERS) | set(FIXTURE) and all(files[k] == h for k, h in FIXTURE.items())
                 and set(sources) == set(SOURCES), "Different study inputs")
        for digest in (*files.values(), *sources.values()):
            _hash(digest, "source")
        if check_sources:
            _require(files == {**_sources(WORKERS), **FIXTURE} and sources == _sources(SOURCES),
                     "Different measured scripts")
        rows = [_trial(t) for t in trials]
        devices = {}
        if reloads:
            reports = {t["seed"]: {k: t[k]["report"] for k in RECONNECT_PHASES} for t in trials}
            for receipt in reloads:
                verify_reloads(receipt, reports, reconnect=True)
                device = receipt["device"]
                _require(device not in devices, "Duplicate reload device")
                devices[device] = dict(count=receipt["count"], max_gap=receipt["max_gap"])
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed reconnect evidence") from exc
    times = dict(reference_s=median(r["reference_s"] for r in rows))
    for label in ROUTES:
        times[label] = {k: median(r[label][k] for r in rows) for k in rows[0][label] if k.endswith("_s")}
    quality = [r[label]["quality"] for r in rows for label in ROUTES]
    result = dict(trials=rows, median=times, max_step_loss_gap=max(q["max_step_loss_gap"] for q in quality),
                  max_validation_gap=max(q["validation_gap"] for q in quality))
    if devices:
        result["reloads"] = devices
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path, default=ARCHIVE)
    mode.add_argument("--collect", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--reload", action="append", default=[], type=Path,
                        help="Verify a CPU or MPS reload receipt. Repeat for both devices.")
    args = parser.parse_args()
    if bool(args.collect) != bool(args.output):
        parser.error("Use --collect and --output together")
    evidence = collect(args.collect) if args.collect else _load(args.input)
    result = verify(evidence, check_sources=args.check_sources, reloads=[_load(path) for path in args.reload])
    if args.output:
        write(args.output, evidence)
    print(json.dumps(result, allow_nan=False, indent=2))
