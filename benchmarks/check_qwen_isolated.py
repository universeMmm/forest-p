"""Replay isolated Qwen branches offline. Only collect trusted local snapshots with torch."""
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
from benchmarks.check_qwen_reconnect import (_collect_branch, _fields, _interruption, _success)
from benchmarks.check_qwen_ssh import ENGINE, _audit
from benchmarks.qwen_cluster import _digest, _json
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_link_state import GENERATION
from benchmarks.qwen_reconnect_quality import verify_runs
from benchmarks.qwen_ssh_session import JOURNAL, VERSION, _load, generations, write
from benchmarks.reload_qwen_link import RECONNECT_PHASES, verify_reloads
from benchmarks.run_qwen_isolated import SOURCES, order


ARCHIVE = Path(__file__).with_name("qwen-isolated-dev52.json")
KIND = "qwen-isolated-dev52"
# The fixed worker recipe has two free-form text fields. Keep diagnostics
# and local paths out of these even when all three reports agree on them.
BYTE_SCOPE = ("Peer Store values during optimizer steps, including frame metadata. "
              "Excludes initialization, control traffic outside step frames and network headers. "
              "Null means unobserved. No physical bandwidth estimate.")
TIME_SCOPE = ("Rank 0 training includes updates and synchronization. Wall time includes launch, "
              "waiting for peers, model setup, hashing, validation and worker exit, "
              "excluding interpreter startup and final output publication. "
              "Includes any checkpoint and export operations from this launch. "
              "Training covers only newly executed steps and their commits.")


def _independent(source, copied):
    """Check file identities locally. Never publish paths, device numbers or inodes."""
    names = []
    seen = set()
    for folder in (source, copied):
        namespaces = list(folder.glob("forest-p-v1-*"))
        _require(not folder.is_symlink() and len(namespaces) == 1 and not namespaces[0].is_symlink(),
                 "Unexpected checkpoint directory")
        namespace = namespaces[0]
        paths = sorted(namespace.glob("*.pt"))
        _require(len(paths) == 4, "Missing or duplicate generation")
        for step, path in zip((8, 16, 24, 32), paths, strict=True):
            match = GENERATION.fullmatch(path.name)
            _require(match and int(match[1]) == step and not path.is_symlink() and path.is_file(),
                     "Invalid checkpoint name or type")
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            _require(identity not in seen and stat.st_nlink == 1, "Shared checkpoint file")
            seen.add(identity)
        names.append([p.relative_to(folder) for p in paths[:2]])
    _require(names[0] == names[1], "Copied checkpoint names changed")


def _collect_isolated(root, workers):
    done = root / "shrink/restart"
    job, snapshots = done / "single", done / "checkpoints"
    _require(not any(os.path.lexists(p) for p in
                     (done / "rechecked.json", done / "pair", snapshots / JOURNAL, root / "shrink/fault")),
             "Unexpected remote launch or recovery journal in isolated branch")
    _independent(root / "same/checkpoints", snapshots)
    hosts = workers["hosts"][:1]
    _require(_load(done / "workers.json") == dict(workers, hosts=hosts), "Different local environment")
    report = _load(job / "report.json")
    verify_export(report, job / "adapter")
    _require([w["host_sha256"] for w in report["workers"]] == hosts, "Wrong local training host")
    report["workers"][0]["host_sha256"] = HOSTS[0]
    command = _load(job / "command.json")
    _require(generations(snapshots) == command["after"], "Different isolated checkpoint inventory")
    return dict(command=command, completed=_load(done / "completed.json"), report=report,
                split=_audit(snapshots, 16, "fault"), final=_audit(snapshots, 32, "shrink"),
                branch=_load(done / "branch.json"))


def collect(folder):
    roots = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: int(p.name))
    _require(len(roots) == 3, "Expected three seed directories")
    workers = _load(roots[0] / "reference/job/workers.json")
    hosts = workers["hosts"]
    _require(isinstance(hosts, list) and len(hosts) == 2 and hosts[0] != hosts[1], "Need distinct hosts")
    for host in hosts:
        _hash(host, "host identity")
    sources = _load(roots[0] / "manifest.json")["sources"]
    trials = []
    for root in roots:
        plan = _load(root / "manifest.json")
        _fields(plan, "seed order sources")
        _require(str(plan["seed"]) == root.name and plan.pop("sources") == sources, "Different trial inputs")
        plan["reference"] = _collect_branch(root / "reference", "reference", workers)
        plan["same"] = _collect_branch(root / "same", "same", workers)
        plan["shrink"] = _collect_isolated(root, workers)
        plan["isolation"] = _load(root / "isolation.json")
        trials.append(plan)
    data = dict(kind=KIND, inputs={k: v for k, v in workers.items() if k != "hosts"},
                sources=sources, trials=trials)
    encoded = _json(data)
    _require(all(h not in encoded for h in hosts), "Unredacted host identifier")
    return data


def _isolation(trial):
    seed, source, local, observation = (trial[k] for k in ("seed", "same", "shrink", "isolation"))
    rows = source["lost"]["after"]
    branch = local["branch"]
    prepare, offline = branch["prepare_seconds"], observation["offline_seconds"]
    _number(prepare, "isolation preparation", positive=True)
    _number(offline, "offline CLI duration", positive=True)
    expected = dict(kind="qwen-isolated-v1", seed=seed, peer_exit="unknown", original_status="pending",
                    source_unchanged=True, independent_files=True, local_group_gone=True,
                    inventory_sha256=_digest(rows), source_step=16, source_sha256=rows[-1]["sha256"],
                    prepare_seconds=prepare)
    _require(_json(branch) == _json(expected), "Unexpected or unbound isolated branch")
    _require(_json(observation) == _json(dict(offline_seconds=offline, before_reconnect=True,
                                              source_unchanged=True, pending_after=True,
                                              denied_without_consent=True, no_ssh=True)),
             "Isolation or consent not established")
    command = local["command"]
    _require(_json(command["before"]) == _json(command["after"][:2]) == _json(rows)
             and _json(source["split"]) == _json(local["split"]), "Isolated prefix differs from original")
    # Only the original pair reconnects. Its later exit verification does
    # not apply to this earlier, intentionally offline invocation.
    metrics = _success(local, "shrink", seed, recovery_fields="branch")
    _require(prepare + metrics["trainer_s"] <= metrics["completed_s"] <= offline,
             "Offline timing omits preparation or training")
    return dict(**metrics, prepare_s=prepare, offline_s=offline)


def _trial(trial):
    _fields(trial, "seed order reference same shrink isolation")
    seed, ref, same = trial["seed"], trial["reference"], trial["same"]
    _integer(seed, "seed", 0)
    _require(_json(trial["order"]) == _json(order(seed)) and ref["report"]["contract"]["seed"] == seed,
             "Different seed or execution order")
    _require(ref["report"]["time_scope"] == TIME_SCOPE and ref["report"]["byte_scope"] == BYTE_SCOPE,
             "Unexpected public timing or transport description")
    reference_s = _success(ref, "reference", seed)["completed_s"]
    pair = _interruption(same)
    pair.update(_success(same, "same", seed, pair["recheck_s"]))
    for key in ("split", "final"):
        # Serializations from independent launches can differ, unlike the
        # exact step-16 copy checked separately in _isolation.
        _require(dict(ref[key], sha256=None) == dict(same[key], sha256=None), "Different committed pair state")
    local = _isolation(trial)
    pair["quality"] = verify_runs(ref["report"], same["report"], HOSTS, single=False)
    local["quality"] = verify_runs(ref["report"], trial["shrink"]["report"], HOSTS, single=True)
    return dict(seed=seed, reference_s=reference_s, same=pair, shrink=local)


def verify(data, *, check_sources=False, reloads=()):
    try:
        _fields(data, "kind inputs sources trials")
        trials, inputs, sources = data["trials"], data["inputs"], data["sources"]
        _require(data["kind"] == KIND and len(trials) == 3, "Expected three isolated trials")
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
        raise ValueError("Malformed isolation evidence") from exc
    times = dict(reference_s=median(r["reference_s"] for r in rows))
    for label in ("same", "shrink"):
        times[label] = {k: median(r[label][k] for r in rows) for k in rows[0][label] if k.endswith("_s")}
    quality = [r[label]["quality"] for r in rows for label in ("same", "shrink")]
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
    result = verify(evidence, check_sources=args.check_sources, reloads=[_load(p) for p in args.reload])
    if args.output:
        write(args.output, evidence)
    print(json.dumps(result, allow_nan=False, indent=2))
