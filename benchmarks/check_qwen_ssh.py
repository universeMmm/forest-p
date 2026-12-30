"""Verify dev52 SSH handover evidence offline. --collect also reads trusted checkpoints with torch."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import (FIXTURE, HOSTS, VERSIONS, WORKERS, _hash, _integer, _number, _require,
                                        _sources)
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_link_state import EXACT, _adapter, _content, _history, _optimizer
from benchmarks.qwen_ssh_quality import verify_runs
from benchmarks.qwen_ssh_session import VERSION, _load, can_take_over, generations, write
from benchmarks.run_qwen_ssh import SOURCES


ARCHIVE = Path(__file__).with_name("qwen-ssh-dev52.json")
ENGINE = "0cbd034ed6bc5bb80c8ac4fb1df2af5196e71dcbb5cdaebdc5cc6dd6cfc6c6cc"


def _audit(folder, step, phase):
    import torch
    torch.set_num_threads(2)
    path, = folder.glob(f"forest-p-v1-*/{step:020d}-*.pt")
    state = torch.load(path, weights_only=True, map_location="cpu")
    config = state["config"]
    ranks = 1 if phase == "shrink" else 2
    _require(state["cursor"] == step and config["omit_frozen"] is True and config["frozen_base"] is True
             and config["normalization"] == "tokens" and config["dynamic"] is False and config["batch_size"] == 2
             and path.parent.name == "forest-p-v1-" + config["key"] and len(state["rng"]) == ranks
             and len(state["initial_topology"]) == 2 and config["topology"] == state["initial_topology"][:ranks],
             "Unexpected checkpoint contents")
    adapter, names = _adapter(torch, state)
    _optimizer(torch, state, names)
    digests = {key: _digest(_content(torch, state[key])) for key in EXACT}
    return dict(sha256=path.stem.split("-")[-1], seed=config["seed"], step=step, adapter=adapter,
                content=digests, **_history(state["history"], phase))


def collect(folder):
    trials = []
    for base in sorted(folder.iterdir()):
        if not base.is_dir():
            continue
        plan = _load(base / "manifest.json")
        ref, fault = base / "reference", base / "fault"
        control, broken, restart = ref / "pair", fault / "pair", fault / "single"
        inputs = _load(ref / "workers.json")
        _require(inputs == _load(fault / "workers.json"), "Different environments")
        hosts = inputs.pop("hosts")
        _require(len(hosts) == 2 and hosts[0] != hosts[1], "Need two distinct hosts")
        aliases = dict(zip(hosts, HOSTS))
        reference, shrink = (_load(p / "report.json") for p in (control, restart))
        _require(not (broken / "report.json").exists() and not (broken / "adapter").exists(),
                 "Unexpected failed output")
        for report, path in [(reference, control), (shrink, restart)]:
            verify_export(report, path / "adapter")
            for worker in report["workers"]:
                worker["host_sha256"] = aliases[worker["host_sha256"]]
        ctrl, lost, resumed = (_load(p / "command.json") for p in (control, broken, restart))
        saved, recovered = base / "reference-checkpoints", base / "loss-checkpoints"
        _require(generations(saved) == ctrl["after"] and generations(recovered) == resumed["after"],
                 "Checkpoints changed after exit")
        audit = dict(control=_audit(saved, 16, "fault"), lost=_audit(recovered, 16, "fault"),
                     reference=_audit(saved, 32, "reference"), shrink=_audit(recovered, 32, "shrink"))
        trials.append(dict(**plan, inputs=inputs, ctrl=ctrl, lost=lost, resumed=resumed, audit=audit,
                           reference=reference, shrink=shrink, uninterrupted=_load(ref / "completed.json"),
                           interrupted=_load(fault / "completed.json")))
    return dict(kind="qwen-ssh-dev52", trials=trials)


def _commits(rows, expected):
    _require([r["step"] for r in rows] == expected, "Invalid generation sequence")
    for row in rows:
        _integer(row["step"], "step")
        _integer(row["bytes"], "bytes")
        _hash(row["sha256"], "generation")
        _require(row["intact"] is True and row["expected"] == row["sha256"], "Invalid generation digest")


def _completed(receipt, report, phase, cursor):
    _number(receipt["seconds"], "clock", positive=True)
    _integer(receipt["resumed_from_step"], "cursor", 0)
    _require(receipt["automatic"] is (phase == "single") and receipt["phase"] == phase
             and receipt["resumed_from_step"] == cursor and receipt["validation_loss"] == report["validation_loss"],
             "Invalid completion receipt")


def _states(trial):
    states = trial["audit"]
    for phase, task, idx in [("control","ctrl",1), ("lost","lost",1), ("reference","ctrl",3), ("shrink","resumed",3)]:
        row = states[phase]
        step = (idx + 1) * 8
        _integer(row["step"], "step")
        _require(row["sha256"] == trial[task]["after"][idx]["sha256"] and row["seed"] == trial["seed"]
                 and row["step"] == step and set(row["content"]) == set(EXACT), "Wrong state receipt")
        _hash(row["adapter"], "adapter")
        for digest in row["content"].values():
            _hash(digest, "state")
        target = trial[phase] if step == 32 else trial["reference"]
        history = _history(target["history"][:step], phase if step == 32 else "fault")
        _require(all(row[k] == v for k, v in history.items()), "Different checkpoint history")
        if step == 32:
            _require(row["adapter"] == target["workers"][0]["adapter_sha256"]
                     and row["sha256"] == target["recovery"]["checkpoint_sha256"]
                     and target["recovery"]["checkpoint_bytes"] == trial[task]["after"][idx]["bytes"],
                     "Checkpoint disagrees with training")
    _require(dict(states["control"], sha256=None) == dict(states["lost"], sha256=None),
             "Different committed state at the interruption")

def _trial(trial):
    seed = trial["seed"]
    _integer(seed, "seed", 0)
    order = ["fault", "reference"] if seed % 2 else ["reference", "fault"]
    _require(trial["order"] == order and trial["reference"]["contract"]["seed"] == seed,
             "Wrong seed or execution order")
    ctrl, lost, resumed = (trial[k] for k in ("ctrl", "lost", "resumed"))
    _require(ctrl["before"] == lost["before"] == [] and lost["after"] == resumed["before"]
             and resumed["before"] == resumed["after"][:2], "Resume changed the committed prefix")
    _commits(ctrl["after"], [8, 16, 24, 32])
    _commits(lost["after"], [8, 16])
    _commits(resumed["after"], [8, 16, 24, 32])
    _require(ctrl["exit_codes"] == [0, 0] and ctrl["cut"] is None and ctrl["master_lost"] is False
             and resumed["exit_codes"] == [0] and resumed["pair"] is False
             and resumed["shrink"] is resumed["resume"] is resumed["export"] is True
             and resumed["cut"] is None, "Incorrect launch mode")
    for cmd in (ctrl, resumed):
        _require(cmd["adapter_published"] is cmd["report_published"] is True, "Missing delivery")
    _require(lost["master_lost"] is lost["peer_observed"] is lost["groups_gone"] is True
             and lost["report_published"] is lost["adapter_published"] is False
             and lost["exit_codes"] == [-15, 255] and can_take_over(lost), "Unconfirmed failure")
    cut = lost["cut"]
    _require(cut["committed"] == 16 and cut["master_exit"] == 0, "Wrong controlled SSH interruption")
    start = cut["seconds"]
    for val in (start, lost["detected_seconds"], lost["stop_seconds"], lost["exit_seconds"],
                lost["confirmed_seconds"], resumed["seconds"], ctrl["exit_seconds"], ctrl["confirmed_seconds"]):
        _number(val, "elapsed time", positive=True)
    _require(start <= lost["detected_seconds"] <= lost["stop_seconds"] - 1
             < lost["stop_seconds"] <= lost["exit_seconds"] <= lost["confirmed_seconds"],
             "Invalid failure timeline")
    normal, takeover = trial["uninterrupted"], trial["interrupted"]
    ref, shrink = trial["reference"], trial["shrink"]
    _completed(normal, ref, "pair", 0)
    _completed(takeover, shrink, "single", 16)
    _require(ref["wall_seconds"] <= ctrl["exit_seconds"] <= ctrl["confirmed_seconds"] <= normal["seconds"]
             and shrink["wall_seconds"] <= resumed["seconds"]
             and lost["confirmed_seconds"] + resumed["seconds"] <= takeover["seconds"],
             "Missing startup, shutdown or recovery time")
    quality = verify_runs(ref, shrink, HOSTS)
    _states(trial)
    return dict(seed=seed, control_s=normal["seconds"], interrupted_s=takeover["seconds"],
                detect_s=lost["detected_seconds"]-start, confirmed_s=lost["confirmed_seconds"]-start,
                resumed_s=resumed["seconds"], quality=quality)


def verify(data, *, check_sources=False):
    trials = data["trials"]
    _require(data["kind"] == "qwen-ssh-dev52" and len(trials) == 3, "Expected three controls")
    seeds = [trial["seed"] for trial in trials]
    _require(seeds == list(range(seeds[0], seeds[0] + 3)), "Different or duplicate seeds")
    inputs = trials[0]["inputs"]
    files, sources = inputs["files"], trials[0]["sources"]
    _require(inputs["versions"] == {**VERSIONS, "forest-p": VERSION} and inputs["engine"] == ENGINE
             and set(files) == set(WORKERS) | set(FIXTURE) and all(files[k] == h for k, h in FIXTURE.items())
             and set(sources) == set(SOURCES) and all(t["inputs"] == inputs and t["sources"] == sources
                                                     for t in trials), "Different study inputs")
    for digest in (*files.values(), *sources.values()):
        _hash(digest, "source")
    if check_sources:
        current = _sources(SOURCES)
        # The original two scripts predate the reconnect journal. Match the
        # entire historic pair or the entire current pair, never a mixture.
        old = {"benchmarks/qwen_ssh_session.py": "benchmarks/fixtures/qwen_ssh_session_dev52.txt",
               "examples/qwen_ssh.py": "benchmarks/fixtures/qwen_ssh_example_dev52.txt"}
        if sources != current:
            frozen = _sources(old.values())
            current.update({key: frozen[name] for key, name in old.items()})
        _require(files == {**_sources(WORKERS), **FIXTURE} and sources == current,
                 "Different measured scripts")
    rows = [_trial(t) for t in trials]
    timings = {k: median(t[k] for t in rows) for k in rows[0] if k.endswith("_s")}
    return dict(trials=rows, median=timings, worst_confirmation_s=max(t["confirmed_s"] for t in rows),
                max_step_loss_gap=max(t["quality"]["max_step_loss_gap"] for t in rows),
                max_validation_gap=max(t["quality"]["validation_gap"] for t in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if bool(args.collect) != bool(args.output):
        parser.error("Use --collect and --output together")
    evidence = collect(args.collect) if args.collect else _load(args.input)
    result = verify(evidence, check_sources=args.check_sources)
    if args.output:
        write(args.output, evidence)
    print(json.dumps(result, allow_nan=False, indent=2))
