"""Exercise the installed dev53 root CLI with disposable, physical two-Mac Qwen jobs.

Disconnect only the test TCPStore stream, leaving the authenticated master open.
This creates new jobs and new branches. It never resumes a user-supplied job.
See QWEN_ROOT.md before running the experiment.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
from time import perf_counter, sleep
from zipfile import ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import VERSIONS, _sources
from benchmarks.qwen_cluster import _digest, _identity
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_mac_worker import (ROOT, SCRIPT, WORKER, _load, _wait_for_listener,
                                         connected, files, flags, require, write)
from benchmarks.qwen_ssh_session import (_ALIVE, _INSPECT, _LEADER, group_present, launch,
                                          peer_group, socket_id, tunnel, unchanged)
from benchmarks.run_qwen_link import Interrupt, branch
from examples.qwen_recover import configure, generations, peer_failure, settings


VERSION = "0.5.0.dev53"
SEEDS = (96001, 96002, 96003)
ORDERS = (("reference", "fault", "same", "shrink"), ("fault", "shrink", "same", "reference"))
RECIPE = "examples/qwen_resume_root.py"
SOURCES = ("benchmarks/run_qwen_root.py", "benchmarks/qwen_ssh_session.py", "benchmarks/qwen_mac_worker.py",
           "benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py", "benchmarks/run_qwen_link.py",
           "benchmarks/qwen_link.py", "benchmarks/qwen_delivery.py", "benchmarks/qwen_queue_quality.py",
           "examples/qwen_recover.py", RECIPE)


def remote(args, command):
    unchanged(args)
    setup = ('set -eu; umask 077; cd "$HOME/.forest-p/dev53/qwen/t1"; '
             'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 '
             'HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false; ')
    return [*args.ssh, "-n", args.host, setup + command]


def inspect(args):
    """Both imports must match the supplied wheel's actual Python module contents."""
    hashes = files(args)
    with ZipFile(args.wheel) as z:
        modules = {Path(name).name: sha256(z.read(name)).hexdigest()
                   for name in z.namelist() if name.startswith("forest_p/") and name.endswith(".py")}
    local = json.loads(subprocess.check_output([args.worker_python, "-IB", "-c", _INSPECT], timeout=40))
    lines = "".join(f"{h}  {p}\n" for p, h in hashes.items())
    cmd = f"printf %s {shlex.quote(lines)} | shasum -a 256 -c - >/dev/null; "
    cmd += f"exec {WORKER} -IB -c " + shlex.quote(_INSPECT)
    other = json.loads(subprocess.check_output(remote(args, cmd), timeout=45))
    unchanged(args)
    hosts = [local.pop("host"), other.pop("host")]
    require(hosts[0] == _digest(_identity()) and hosts[0] != hosts[1], "Expected two distinct hosts")
    require(local == other and local["engine"] == _digest(modules)
            and local["versions"] == {**VERSIONS, "forest-p": VERSION}, "Wrong dev53 worker or dependencies")
    return dict(**local, hosts=hosts, files=hashes, wheel_sha256=sha256(args.wheel.read_bytes()).hexdigest())


def verify_exit(args, local_group, peer_log, prefix, expected, timeout=45):
    """Only a positive exit check on the same helper can release the interrupted job."""
    group = peer_group(peer_log, prefix)
    require(group is not None, "Missing helper process group")
    command = shlex.join([WORKER, "-IB", "-c", _ALIVE, str(group)])
    start = perf_counter()
    while True:
        if perf_counter() - start >= timeout:
            raise TimeoutError("Unconfirmed process groups. Stop before recovery.")
        reply = subprocess.check_output(remote(args, "exec " + command), timeout=10).splitlines()
        unchanged(args)
        require(len(reply) == 2 and reply[0] == expected.encode()
                and reply[1] in (b"present", b"absent"), "Helper identity or status not confirmed")
        if reply[1] == b"absent" and not group_present(local_group):
            return dict(groups_gone=True, host_matched=True, seconds=perf_counter() - start)
        sleep(.25)


def pair(args, folder, checkpoint, hosts, phase):
    preflight, resume = phase == "preflight", phase == "same"
    fault = Interrupt() if phase == "fault" else None
    folder.mkdir(parents=True, exist_ok=False)
    prefix = "root" + secrets.token_hex(12)
    output, adapter, peerlog = folder / "report.json", folder / "adapter", folder / "peer.log"
    before = generations(checkpoint)

    def options(rank):
        opts = flags(args, args.seed, rank, prefix, pair=True, preflight=preflight)
        opts[opts.index("--timeout") + 1] = "20"
        opts += ["--checkpoint-dir", "unused-" + prefix if rank else str(checkpoint),
                 "--checkpoint-interval", "8"]
        if resume:
            opts.append("--resume")
        if not rank:
            opts += ["--output", str(output)]
            if not preflight:
                opts += ["--save-adapter", str(adapter)]
        return opts

    local = [args.worker_python, "-IB", ROOT / SCRIPT, *options(0)]
    helper = remote(args, "exec " + shlex.join([WORKER, "-IB", "-c", _LEADER, prefix, "-IB", SCRIPT, *options(1)]))
    start = perf_counter()
    cut = notice = None
    with (fault.channel(args) if fault else tunnel(args)) as link, launch(local, folder / "root.log") as root:
        _wait_for_listener(root, args.port)
        unchanged(args)
        with launch(helper, peerlog) as peer:
            while True:
                codes = [root.poll(), peer.poll()]
                elapsed = perf_counter() - start
                if all(code is not None for code in codes):
                    break
                if elapsed > 210:
                    raise TimeoutError("Training deadline exceeded. Check both Macs before retrying.")
                if fault and cut is None and codes == [None, None]:
                    cut = fault.check(link, checkpoint, start)
                if cut:
                    notice = peer_failure(root, codes, elapsed, notice)
                sleep(.02)
    seconds = perf_counter() - start
    after = generations(checkpoint)
    command = dict(pair=True, resume=resume, shrink=False, export=not preflight, exit_codes=codes,
                   seconds=seconds, before=before, after=after, cut=cut,
                   report_published=output.exists(), adapter_published=adapter.exists())
    if fault:
        command["peer_failure"] = notice
    write(folder / "command.json", command)
    require(connected(args) and codes[1] != 255, "SSH session lost. Do not restart unconfirmed jobs.")
    checked = verify_exit(args, root.pid, peerlog, prefix, hosts[1])
    require(after == generations(checkpoint), "Checkpoints changed during process checks")
    write(folder / "exit.json", checked)
    if fault:
        require(cut and cut["closed"] and notice and notice["requested_seconds"] is not None
                and codes[0] != 0 and 0 < codes[1] < 255 and not output.exists() and not adapter.exists()
                and "DistNetworkError" in peerlog.read_text(errors="replace")
                and [r["step"] for r in after] == [8, 16] and all(r["intact"] for r in after),
                "Expected one isolated training-link failure and two intact snapshots")
    else:
        require(codes == [0, 0], f"Inspect private {phase} logs")
        report = _load(output)
        require(report["contract"]["seed"] == args.seed and report["physical_hosts_checked"]
                and report["ssh_tunnel"] and report["wall_seconds"] <= seconds, "Incorrect pair receipt")
        if preflight:
            require(report["passed"] and not after and report["weights"]["sha256"] ==
                    "898bd10295f0b90d8c2074234dd0c41ca21cb08fcdee69f34887ca1c5224f200", "Wrong Qwen base")
        else:
            require([w["host_sha256"] for w in report["workers"]] == hosts
                    and report["recovery"]["resumed_from_step"] == (16 if resume else 0), "Unexpected workers")
            verify_export(report, adapter)
    return command


def shrink(args, folder, checkpoint):
    """Use the production CLI. No ad-hoc trainer or SSH worker for this suffix."""
    folder.mkdir(parents=True, exist_ok=False)
    before = generations(checkpoint)
    adapter, output = folder / "adapter", folder / "report.json"
    env = dict(os.environ, FOREST_QWEN_MODEL=str(args.model_dir), FOREST_QWEN_FIXTURE=str(args.fixture),
               FOREST_QWEN_SEED=str(args.seed))
    cmd = [args.worker_python, "-IB", "-m", "forest_p", "resume-root", ROOT / RECIPE,
           "--device", "mps", "--host", _identity(), "--checkpoint-dir", checkpoint,
           "--checkpoint-interval", "8", "--omit-frozen", "--require-check",
           "--output", output, "--export-adapter", adapter]
    with (folder / "root.log").open("xb") as log:
        start = perf_counter()
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=env, stdout=subprocess.PIPE,
                              stderr=log, timeout=210)
        seconds = perf_counter() - start
    command = dict(pair=False, resume=True, shrink=True, export=True, exit_codes=[proc.returncode],
                   seconds=seconds, before=before, after=generations(checkpoint), cut=None,
                   report_published=output.exists(), adapter_published=adapter.exists())
    write(folder / "command.json", command)
    require(proc.returncode == 0 and json.loads(proc.stdout) == _load(output), "CLI recovery failed")
    return command


def copy_prefix(root, phase, saved):
    source = root / "fault"
    require(phase in ("same", "shrink") and not source.is_symlink()
            and not os.path.lexists(source / ".forest-p-ssh.json")
            and _load(root / "jobs/fault/exit.json").get("groups_gone") is True
            and [r["step"] for r in saved] == [8, 16] and all(r["intact"] for r in saved)
            and generations(source) == saved, "Refusing an unconfirmed or changed branch")
    start = perf_counter()
    require(branch(root, phase) == saved and generations(source) == saved, "Wrong branch")
    return perf_counter() - start


def trial(args, root, hosts):
    order = ORDERS[1 - args.seed % 2]
    root.mkdir()
    write(root / "order.json", list(order))
    saved = None
    copies = {}
    for phase in order:
        if phase in ("same", "shrink"):
            copies[phase] = copy_prefix(root, phase, saved)
        folder, state = root / "jobs" / phase, root / phase
        result = (shrink(args, folder, state) if phase == "shrink"
                  else pair(args, folder, state, hosts, phase))
        if phase == "fault":
            saved = result["after"]
        print(f"{args.seed} {phase} {result['seconds']:.3f}s exits={result['exit_codes']}", flush=True)
    require(generations(root / "fault") == saved, "Fault prefix changed")
    write(root / "copies.json", copies)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    settings(parser)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.set_defaults(seed=SEEDS[0])
    args = parser.parse_args()
    if args.seed != SEEDS[0]:
        parser.error("Use the fixed three-seed protocol starting at 96001")
    configure(args)
    require(connected(args), "Open the dedicated authenticated SSH master first")
    args.master_id = socket_id(args.socket)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    meta = inspect(args)
    manifest = dict(workers=meta, sources=_sources(SOURCES), seeds=list(SEEDS))
    write(root / "manifest.json", manifest)
    pair(args, root / "preflight", root / "unused", meta["hosts"], "preflight")
    print("Validated both workers and physical Qwen preflight", flush=True)
    for seed in SEEDS:
        args.seed = seed
        trial(args, root / str(seed), meta["hosts"])
    require(manifest["sources"] == _sources(SOURCES) and meta == inspect(args), "Changed study inputs")
    write(root / "completed.json", dict(manifest_sha256=_digest(manifest), seeds=list(SEEDS)))


if __name__ == "__main__":
    main()
