"""Replay the dev53 two-Mac study offline. --collect requires trusted local artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import FIXTURE, HOSTS, WORKERS, _sources
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_root_quality import collect_shrink, verify_trial
from benchmarks.reload_qwen_root import SEEDS, VERSIONS, verify as verify_reload
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


ARCHIVE = Path(__file__).with_name("qwen-root-dev53.json")
KIND = "qwen-root-dev53"
WHEEL_SHA = "a01840ec58fa42ee42b1aa943cb4a65fc1b7670608013e6e9b3d32dad64dbaeb"
ENGINE = "6fe2de504541d45bfa55cf249cf7b473a0870636cd38147962b66c42723983b6"
CONTROLLER = ("benchmarks/run_qwen_root.py", "benchmarks/qwen_ssh_session.py", "benchmarks/qwen_mac_worker.py",
              "benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py", "benchmarks/run_qwen_link.py",
              "benchmarks/qwen_link.py", "benchmarks/qwen_delivery.py", "benchmarks/qwen_queue_quality.py",
              "examples/qwen_recover.py", "examples/qwen_resume_root.py")
PAIRS = ("reference", "fault", "same")


def read_trial(folder, seed, aliases):
    """Recompute the state audit on the trusted host before replacing both physical host IDs."""
    from benchmarks.check_qwen_link import _read
    from benchmarks.qwen_link_state import inspect_states

    root = folder / str(seed)
    jobs = _read(root, aliases, PAIRS)
    jobs["shrink"] = collect_shrink(root / "jobs/shrink", root / "shrink")
    return dict(seed=seed, order=_load(root / "order.json"), jobs=jobs, states=inspect_states(root),
                exits={k: _load(root / "jobs" / k / "exit.json") for k in PAIRS},
                copies=_load(root / "copies.json"))


def collect(folder):
    manifest = _load(folder / "manifest.json")
    _require(_load(folder / "completed.json") == dict(manifest_sha256=_digest(manifest), seeds=list(SEEDS))
             and manifest["seeds"] == list(SEEDS), "Incomplete series")
    workers = manifest["workers"]
    aliases = dict(zip(workers.pop("hosts"), HOSTS, strict=True))
    _require(len(aliases) == 2, "Need two separate machines")
    for host in aliases:
        _hash(host, "physical host")
    trials = [read_trial(folder, s, aliases) for s in SEEDS]
    preflight = {k: _load(folder / "preflight" / (k + ".json")) for k in ("command", "exit", "report")}
    data = dict(kind=KIND, inputs=workers, sources=manifest["sources"], trials=trials, preflight=preflight)
    public = json.dumps(data, allow_nan=False)
    _require(all(key not in public for key in aliases), "Private host ID in receipt")
    return dict(data, sha256=_digest(data))


def _exit(row):
    _require(set(row) == {"groups_gone", "host_matched", "seconds"}
             and row["groups_gone"] is row["host_matched"] is True, "Unconfirmed exit")
    _number(row["seconds"], "exit check seconds", positive=True)
    return row["seconds"]


def _inputs(data, check_sources, wheel):
    inputs = data["inputs"]
    _require(set(inputs) == {"engine", "files", "versions", "wheel_sha256"}
             and inputs["versions"] == VERSIONS and inputs["wheel_sha256"] == WHEEL_SHA
             and inputs["engine"] == ENGINE, "Incorrect environment")
    if wheel:
        _require(sha256(wheel.read_bytes()).hexdigest() == WHEEL_SHA, "Different dev53 wheel")
        with ZipFile(wheel) as z:
            modules = {Path(n).name: sha256(z.read(n)).hexdigest()
                       for n in z.namelist() if n.startswith("forest_p/") and n.endswith(".py")}
        _require(_digest(modules) == ENGINE, "Wheel does not match both workers")
    files = inputs["files"]
    _require(set(files) == set(WORKERS) | FIXTURE.keys() and all(files[k] == v for k, v in FIXTURE.items())
             and set(data["sources"]) == set(CONTROLLER), "Missing source or input")
    for k, v in {**files, **data["sources"]}.items():
        _hash(v, k)
    if check_sources:
        _require(files == {**_sources(WORKERS), **FIXTURE}
                 and data["sources"] == _sources(CONTROLLER), "Source files changed")

    pre = data["preflight"]
    cmd, report = pre["command"], pre["report"]
    _exit(pre["exit"])
    _number(cmd["seconds"], "preflight command", positive=True)
    _number(report["wall_seconds"], "preflight wall time", positive=True)
    expected = dict(pair=True, resume=False, shrink=False, export=False, exit_codes=[0, 0],
                    seconds=cmd["seconds"], before=[], after=[], cut=None,
                    report_published=True, adapter_published=False)
    prefix = data["trials"][0]["jobs"]["reference"]["report"]["contract"]
    contract = {k: v for k, v in prefix.items() if k not in (
        "initial_adapter_sha256", "frozen_sha256", "trainable_parameters")}
    weights = dict(sha256="898bd10295f0b90d8c2074234dd0c41ca21cb08fcdee69f34887ca1c5224f200",
                   bytes=988097824, files=1, tensors=290)
    target = dict(kind="qwen-preflight-v1", checkpoint=dict(enabled=True, interval=8, resume=False,
                  allow_shrink=False), contract=contract, passed=True, physical_hosts_checked=True,
                  transport="TCPStore", ssh_tunnel=True, wall_seconds=report["wall_seconds"], weights=weights)
    _require(_digest(cmd) == _digest(expected) and _digest(report) == _digest(target)
             and report["wall_seconds"] <= cmd["seconds"], "Incorrect physical preflight")


def _trial(trial):
    row = verify_trial(trial, HOSTS)
    _require(set(trial["exits"]) == set(PAIRS) and set(trial["copies"]) == {"same", "shrink"},
             "Missing process check or copy")
    checked = {k: _exit(v) for k, v in trial["exits"].items()}
    for value in trial["copies"].values():
        _number(value, "branch copy seconds", positive=True)
    times = row["timings"]
    # Compare only the two measured restart commands with equal amounts of work.
    # They execute sequentially on separate copies and alternate order.
    return dict(**row, copies=trial["copies"], group_check_seconds=checked["fault"],
                saved_seconds=times["same"] - times["shrink"],
                saved_percent=100 * (times["same"] - times["shrink"]) / times["same"])


def verify(data, *, check_sources=False, wheel=None, reloads=()):
    try:
        _require(set(data) == {"kind", "inputs", "sources", "trials", "preflight", "sha256"}
                 and data["kind"] == KIND and data["sha256"] ==
                 _digest({k: v for k, v in data.items() if k != "sha256"}), "Invalid study or checksum")
        trials = data["trials"]
        _require(isinstance(trials, list) and [t["seed"] for t in trials] == list(SEEDS),
                 "Expected three distinct ordered seeds")
        _inputs(data, check_sources, wheel)
        rows = [_trial(t) for t in trials]
        devices = {}
        for raw in reloads:
            checked = verify_reload(raw, trials)
            device = checked["device"]
            _require(device not in devices, "Repeated reload device")
            devices[device] = dict(count=checked["count"], max_gap=checked["max_gap"])
        _require(not reloads or set(devices) == {"cpu", "mps"}, "Supply both CPU and MPS reloads")
        stats = dict(median_seconds={k: median(r["timings"][k] for r in rows)
                                    for k in ("reference", "fault", "same", "shrink")},
                     median_stopped_seconds=median(r["stopped_seconds"] for r in rows),
                     median_peer_exit_seconds=median(r["peer_exit_seconds"] for r in rows),
                     median_group_check_seconds=median(r["group_check_seconds"] for r in rows),
                     median_saved_seconds=median(r["saved_seconds"] for r in rows),
                     median_saved_percent=median(r["saved_percent"] for r in rows),
                     least_saved_percent=min(r["saved_percent"] for r in rows),
                     root_faster=sum(r["saved_seconds"] > 0 for r in rows),
                     max_step_loss_gap=max(r["shrink"]["max_step_loss_gap"] for r in rows),
                     max_validation_gap=max(r["shrink"]["validation_gap"] for r in rows))
        return dict(kind=KIND, wheel_verified=bool(wheel), sources_checked=check_sources,
                    tolerance=TOLERANCE, trials=rows, summary=stats, reloads=devices)
    except (AttributeError, KeyError, TypeError, IndexError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Malformed physical restart study") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--reload", type=Path, action="append", default=[])
    args = parser.parse_args()
    if bool(args.collect) != bool(args.output):
        parser.error("Use --collect with a new --output")
    if args.collect:
        import torch
        torch.set_num_threads(2)
        data = collect(args.collect)
    else:
        data = _load(args.archive or ARCHIVE)
    result = verify(data, check_sources=args.check_sources, wheel=args.wheel,
                    reloads=[_load(p) for p in args.reload])
    if args.collect:
        write_json_atomic(args.output, data, overwrite=False, trailing_newline=True, indent=2)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
