"""Offline replay of physical dev51 Qwen checkpoint, link-loss and peer-exit controls."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import (FIXTURE, HOSTS, VERSIONS, WORKERS, _frames, _hash, _integer,
                                        _number, _require, _sources)
from benchmarks.qwen_cluster import _verify_end
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_link_quality import _phase, verify_quality
from benchmarks.qwen_link_state import verify_states
from benchmarks.qwen_mac_worker import VERSION, _load, write
from benchmarks.reload_qwen_link import verify_reloads
from benchmarks.run_qwen_link import PHASES, SOURCES
from benchmarks.run_qwen_peer_exit import FAST_SOURCES
from examples.qwen_recover import generations

DEFAULT = Path(__file__).with_name("qwen-link-dev51.json")
ENGINE = "196ea5a0fecaee9cbbebb763fb9c21d842c846e62af7a8cc457ad790e597a2e0"
BASELINE = "dd819c38ecddc38fbb5b8582e286fcf5dbb379b282d4bc3e347e6e82c30769bb"
DRIVER = "examples/qwen_recover.py"
WEIGHTS = dict(bytes=988097824, files=1, tensors=290,
               sha256="898bd10295f0b90d8c2074234dd0c41ca21cb08fcdee69f34887ca1c5224f200")
ORDERS = [list(PHASES), ["fault", "strict", "shrink", "repeat", "same", "damaged", "reference"]]
SUCCESS = ("reference", "same", "shrink", "repeat", "damaged")


def _read(root, aliases, names):
    jobs = {}
    for name in names:
        path = root / "jobs" / name
        cmd = _load(path / "command.json")
        _require(cmd["report_published"] is (path / "report.json").is_file()
                 and cmd["adapter_published"] is (path / "adapter").is_dir(), "Artifact status changed")
        if name not in ("strict", "repeat"):
            _require(generations(root / name) == cmd["after"], "Retained checkpoint files changed")
        jobs[name] = dict(command=cmd)
        if name == "fault":
            peer = (path / "peer.log").read_text(errors="replace")
            local = (path / "root.log").read_text(errors="replace")
            jobs[name]["failure"] = dict(network_error="DistNetworkError" in peer,
                                         timeouts=local.count("timed out after 20000ms"),
                                         ack_timeout="DistStoreError" in local and "/ack1" in local)
        if name in SUCCESS:
            report = _load(path / "report.json")
            for worker in report["workers"]:
                worker["host_sha256"] = aliases[worker["host_sha256"]]
            if name != "repeat":
                verify_export(report, path / "adapter")
            jobs[name]["report"] = report
    return jobs


def collect(root, fast, reload_path):
    meta = _load(root / "manifest.json")
    extra = _load(fast / "manifest.json")
    _require(meta["workers"] == extra["workers"] and meta["seeds"] == extra["seeds"], "Different workers or seeds")
    inputs = meta["workers"]
    hosts = inputs.pop("hosts")
    _require(len(hosts) == len(set(hosts)) == 2, "Expected two different hostnames")
    for host in hosts:
        _hash(host, "host")
    aliases = dict(zip(hosts, HOSTS))
    trials = []
    for seed in meta["seeds"]:
        _integer(seed, "seed", 0)
        folder = root / str(seed)
        trials.append(dict(seed=seed, order=_load(folder / "order.json"), jobs=_read(folder, aliases, PHASES),
                           fast=_read(fast / str(seed), aliases, ("fault", "shrink")),
                           states=_load(folder / "state.json")))
    return dict(kind="qwen-link-dev51", inputs=inputs, baseline=meta["sources"], controller=extra["sources"],
                preflight=_load(root / f"{meta['seeds'][0]}-preflight.json"), trials=trials,
                reload=_load(reload_path))


def _inputs(data, check_sources):
    inputs = data["inputs"]
    files = inputs["files"]
    _require(data["kind"] == "qwen-link-dev51" and inputs.keys() == {"engine", "files", "versions"}
             and inputs["engine"] == ENGINE and inputs["versions"] == {**VERSIONS, "forest-p": VERSION},
             "Unexpected environment")
    _require(files.keys() == set(WORKERS) | FIXTURE.keys() and all(files[k] == v for k, v in FIXTURE.items())
             and set(data["controller"]) == set(FAST_SOURCES) and set(data["baseline"]) == set(SOURCES),
             "Unexpected inputs")
    for group in (files, data["baseline"], data["controller"]):
        for key, value in group.items():
            _hash(value, key)
    for key in SOURCES:
        _require(data["baseline"][key] == data["controller"][key]
                 or (key == DRIVER and data["baseline"][key] == BASELINE), "Changed baseline code")
    if check_sources:
        _require(files == {**_sources(WORKERS), **FIXTURE} and data["controller"] == _sources(FAST_SOURCES),
                 "Different source files")
    pre = data["preflight"]
    _number(pre["wall_seconds"], "preflight", positive=True)
    _require(pre["kind"] == "qwen-preflight-v1" and pre["passed"] is pre["ssh_tunnel"] is True
             and pre["physical_hosts_checked"] is True and pre["transport"] == "TCPStore"
             and pre["checkpoint"]["enabled"] is False and pre["weights"] == WEIGHTS, "Incorrect preflight")
    first = pre["contract"]["seed"]
    _integer(first, "seed", 0)
    _require([t["seed"] for t in data["trials"]] == list(range(first, first + 3)), "Expected three seeds")
    return pre


def _generations(rows, steps):
    _require([r["step"] for r in rows] == steps, "Wrong checkpoint boundaries")
    for row in rows:
        _integer(row["step"], "step")
        _integer(row["bytes"], "bytes")
        _hash(row["sha256"], "checkpoint")
        _hash(row["expected"], "name digest")
        _require(row["intact"] is (row["expected"] == row["sha256"]), "Digest and status disagree")
        _require(row["intact"] or row["bytes"] == 128, "Unexpected damage")


def _command(job, name, fast):
    cmd = job["command"]
    ok = name in SUCCESS
    pair = name in ("reference", "fault", "same", "damaged")
    _require(cmd["pair"] is pair and cmd["resume"] is (name not in ("reference", "fault"))
             and cmd["shrink"] is (name == "shrink") and cmd["export"] is (name != "repeat"),
             "Wrong launch mode")
    _number(cmd["seconds"], "outer time", positive=True)
    codes = cmd["exit_codes"]
    _require(len(codes) == (2 if pair else 1) and all(type(c) is int and (c == 0) == ok for c in codes)
             and cmd["report_published"] is ok and cmd["adapter_published"] is (ok and name != "repeat")
             and ("report" in job) == ok, "Unexpected exit or publication")
    _require((cmd["cut"] is not None) == (name == "fault") and ("peer_failure" in cmd) == (fast and name == "fault"),
             "Unexpected fault control")
    if not ok:
        return
    report = job["report"]
    _number(report["wall_seconds"], "worker time", positive=True)
    _require(report["wall_seconds"] <= cmd["seconds"], "Missing worker time")
    state = report["recovery"]
    end = cmd["after"][-1]
    _require(end["step"] == 32 and end["bytes"] == state["checkpoint_bytes"]
             and end["sha256"] == state["checkpoint_sha256"], "Wrong final generation")
    if name != "repeat":
        verify_export(report)


def _interruption(job, fast):
    cmd = job["command"]
    after, cut, failure = cmd["after"], cmd["cut"], job["failure"]
    _generations(after, [8, 16])
    _integer(cut["closed"], "closed endpoints")
    for field in ("observed_seconds", "disconnected_seconds"):
        _number(cut[field], field, positive=True)
    when = cut["disconnected_seconds"]
    _require(not cmd["before"] and all(g["intact"] for g in after) and cut["step"] == 16
             and cut["closed"] >= 2 and when - cut["observed_seconds"] >= .45
             and when < cmd["seconds"] and failure["network_error"] is True, "Unproven disconnect")
    _integer(failure["timeouts"], "timeouts", 0)
    _require(type(failure["ack_timeout"]) is bool, "Missing acknowledgement diagnostic")
    if fast:
        notice = cmd["peer_failure"]
        _require(notice and notice["exit_code"] == cmd["exit_codes"][1] and 0 < notice["exit_code"] < 255
                 and when <= notice["observed_seconds"] <= notice["requested_seconds"] - 1
                 and notice["requested_seconds"] < cmd["seconds"], "No confirmed early exit")
    return cmd["seconds"] - when


def _chain(jobs, fast):
    _require(jobs.keys() == ({"fault", "shrink"} if fast else set(PHASES)), "Wrong trial phases")
    for name, job in jobs.items():
        _command(job, name, fast)
    delay = _interruption(jobs["fault"], fast)
    saved = jobs["fault"]["command"]["after"]
    for name in ("shrink",) if fast else ("reference", "same", "shrink"):
        cmd = jobs[name]["command"]
        _generations(cmd["after"], [8, 16, 24, 32])
        _require(all(g["intact"] for g in cmd["after"]), "Corrupt published state")
        if name == "reference":
            _require(not cmd["before"], "Reference started from a checkpoint")
        else:
            _require(cmd["before"] == saved == cmd["after"][:2], "Different restart copy")
    if fast:
        return delay
    strict = jobs["strict"]["command"]
    _require(strict["before"] == strict["after"] == saved and strict["topology_rejected"] is True,
             "Implicit shrink or wrong rejection")
    repeat = jobs["repeat"]["command"]
    _require(repeat["before"] == repeat["after"] == jobs["shrink"]["command"]["after"],
             "Repeat changed checkpoints")
    damaged = jobs["damaged"]["command"]
    before, after = damaged["before"], damaged["after"]
    _generations(before, [8, 16])
    _generations(after, [8, 16, 16, 24, 32])
    _require(before == after[:2] and before[0] == saved[0] and before[1]["expected"] == saved[1]["sha256"]
             and not before[1]["intact"] and all(g["intact"] for g in after[2:]), "Invalid corruption test")
    return delay


def _damage(report, ref):
    state = report["recovery"]
    _require(state["resumed_from_step"] == 8 and state["executed_steps"] == 24 and state["omit_frozen"] is True
             and state["interval"] == 8 and not state["retired_samples_by_rank"], "Wrong fallback cursor")
    for field in ("contract", "history", "validation_before", "validation_loss", "optimizer_steps", "valid_tokens",
                  "validation_tokens", "adapter_export", "byte_scope", "time_scope", "physical_hosts_checked",
                  "ssh_tunnel", "transport"):
        _require(report[field] == ref[field], "Damaged checkpoint recovery differs from reference")
    _verify_end(report["contract"], report["workers"], report["history"], cursor=8)
    for worker, target in zip(report["workers"], ref["workers"], strict=True):
        for k in ("host_sha256", "node_rank", "device", "torch", "microbatch_size", "cpu_threads",
                  "adapter_sha256", "trajectory_sha256"):
            _require(worker[k] == target[k], "Wrong worker after fallback")
    _frames(dict(report, optimizer_steps=24), "pair")


def _trial(trial, index):
    jobs, fast, seed = trial["jobs"], trial["fast"], trial["seed"]
    _require(trial["order"] == ORDERS[index % 2], "Different trial order")
    delay = _chain(jobs, False)
    early = _chain(fast, True)
    reports = {k: jobs[k]["report"] for k in ("reference", "same", "shrink", "repeat")}
    quality = verify_quality(reports, seed, HOSTS)
    state = verify_states(trial["states"], reports)
    fault = jobs["fault"]["command"]["after"][-1]
    _require(state["phases"]["fault"]["checkpoint_sha256"] == fault["sha256"]
             and state["phases"]["fault"]["checkpoint_bytes"] == fault["bytes"], "Different interrupted checkpoint")
    _damage(jobs["damaged"]["report"], reports["reference"])
    other = dict(reports, shrink=fast["shrink"]["report"])
    # File metadata can differ. Compare the tensors and trajectory from two independent restarts.
    original, restarted = reports["shrink"], other["shrink"]
    for key in ("contract", "history", "validation_loss", "adapter_export"):
        _require(original[key] == restarted[key], "Supervised recovery produced different output")
    _phase(other, "shrink", HOSTS)
    reports["damaged"] = jobs["damaged"]["report"]
    delays = dict(default_seconds=delay, supervised_seconds=early, saved_seconds=delay - early,
                  saved_percent=100 * (1 - early / delay))
    timings = {k: jobs[k]["command"]["seconds"] for k in PHASES}
    summary = dict(seed=seed, timings=timings, stopped=delays, quality=quality["shrink"],
                   normal_failure=jobs["fault"]["failure"], supervised_failure=fast["fault"]["failure"],
                   supervised_takeover=fast["shrink"]["command"]["seconds"])
    return summary, reports


def verify(data, *, check_sources=False):
    pre = _inputs(data, check_sources)
    rows, reports = [], {}
    for i, trial in enumerate(data["trials"]):
        result, current = _trial(trial, i)
        if i == 0:
            contract = dict(current["reference"]["contract"])
            for k in ("initial_adapter_sha256", "trainable_parameters", "frozen_sha256"):
                contract.pop(k)
            _require(pre["contract"] == contract, "Preflight contract changed")
        rows.append(result)
        reports[trial["seed"]] = current
    reloads = verify_reloads(data["reload"], reports)
    return dict(trials=rows, same_topology_exact=True, completed_replay_updates=0, damaged_restart_step=8,
                stopped_medians={k: median(r["stopped"][k] for r in rows) for k in rows[0]["stopped"]},
                worst_supervised_seconds=max(r["stopped"]["supervised_seconds"] for r in rows),
                command_medians={k: median(r["timings"][k] for r in rows) for k in PHASES},
                max_shrink_step_delta=max(r["quality"]["max_step_loss_gap"] for r in rows),
                max_shrink_validation_delta=max(r["quality"]["validation_gap"] for r in rows),
                reloaded=reloads["count"], max_reload_gap=reloads["max_gap"],
                same_controller=data["baseline"][DRIVER] == data["controller"][DRIVER])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT)
    for key in ("collect", "supervised", "reload", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--check-sources", action="store_true")
    args = p.parse_args()
    if len({bool(x) for x in (args.collect, args.supervised, args.reload, args.output)}) != 1:
        p.error("Use --collect, --supervised, --reload and --output together")
    data = collect(args.collect, args.supervised, args.reload) if args.collect else _load(args.input)
    result = verify(data, check_sources=args.check_sources)
    if args.collect:
        write(args.output, data)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
