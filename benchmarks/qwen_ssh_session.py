"""Guard a two-Mac Qwen launch across the loss of its SSH master (dev52)."""
from contextlib import contextmanager
from copy import copy
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
from time import perf_counter, sleep

from benchmarks.qwen_mac_worker import (ROOT, SCRIPT, WORKER, _load, _wait_for_listener,
                                         connected, endpoint, files, flags, require, write)
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from examples.qwen_recover import generations, run_job


VERSION = "0.5.0.dev52"
_INSPECT = """
import json, socket, sys, forest_p
from importlib.metadata import version
from pathlib import Path
from hashlib import sha256
folder = Path(forest_p.__file__).resolve().parent
if not folder.is_relative_to(sys.prefix):
    raise ValueError("Unexpected installation")
def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
print(json.dumps(dict(
    versions={k:version(k) for k in ('forest-p','torch','transformers','peft','safetensors')},
    engine=digest({p.name:sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.py')}),
    host=digest(socket.gethostname().casefold().rstrip('.')))))
"""
# Give the helper and its spawned trainers their own group, even without a tty.
_LEADER = """
import os,sys
if os.getpgrp() != os.getpid():
    os.setpgid(0,0)
print('forest-p-group', sys.argv[1], os.getpgrp(), flush=True)
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
"""
_ALIVE = """
import hashlib,json,os,socket,sys
print(hashlib.sha256(json.dumps(socket.gethostname().casefold().rstrip('.')).encode()).hexdigest())
try:
    os.killpg(int(sys.argv[1]), 0)
except ProcessLookupError:
    print("absent")
else:
    print("present")
"""


def remote(args, command):
    setup = ('set -eu; umask 077; cd "$HOME/.forest-p/dev52/qwen/t1"; '
             'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 '
             'HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false; ')
    return [*args.ssh, "-n", args.host, setup + command]


def socket_id(path):
    stat = path.stat()
    require(path.is_socket() and not path.is_symlink(), "Expected a private SSH master socket")
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns


def unchanged(args, *, allow_missing=False):
    try:
        actual = socket_id(args.socket)
    except FileNotFoundError:
        if allow_missing:
            return False
        raise
    require(actual == args.master_id, "The SSH master was replaced during the launch")
    return True


def observer_for(args):
    other = copy(args)
    other.socket = args.observer_socket
    require(other.socket is not None and not other.socket.samefile(args.socket),
            "Automatic takeover needs a separate authenticated observer connection")
    endpoint(other)
    other.master_id = socket_id(other.socket)
    return other


def inspect_workers(args, observer=None, *, single=False):
    hashes = files(args)
    local = json.loads(subprocess.check_output([args.worker_python, "-IB", "-c", _INSPECT], timeout=20))
    require(local["versions"]["forest-p"] == VERSION, "Install dev52 in the training environment")
    hosts = [local.pop("host")]
    for peer in ([] if single else [args] if observer is None else [args, observer]):
        lines = "".join(f"{h}  {f}\n" for f, h in hashes.items())
        cmd = f"printf %s {shlex.quote(lines)} | shasum -a 256 -c - >/dev/null; "
        cmd += f"exec {WORKER} -IB -c " + shlex.quote(_INSPECT)
        result = json.loads(subprocess.check_output(remote(peer, cmd), timeout=25))
        host = result.pop("host")
        require(result == local and host != hosts[0], "Mismatch in worker or engine identity")
        if peer is args:
            hosts.append(host)
        else:
            require(host == hosts[1], "Observer does not reach the same Mac")
            observer.expected_host = host
        unchanged(peer)
    return dict(**local, files=hashes, hosts=hosts)


def peer_group(log, prefix):
    with log.open("rb") as stream:
        for line in stream:
            match = re.fullmatch(rb"forest-p-group " + re.escape(prefix.encode()) + rb" ([1-9][0-9]*)\r?\n", line)
            if match and int(match[1]) > 1:
                return int(match[1])
    return None


def group_present(group, observer=None):
    require(type(group) is int and group > 1, "Missing training process group")
    if observer is None:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return False
        return True
    cmd = shlex.join([WORKER, "-IB", "-c", _ALIVE, str(group)])
    # Only a positive absence response counts. An observer error aborts recovery.
    unchanged(observer)
    result = subprocess.check_output(remote(observer, "exec " + cmd), timeout=6).splitlines()
    unchanged(observer)
    require(len(result) == 2 and result[0] == observer.expected_host.encode()
            and result[1] in (b"absent", b"present"), "Unconfirmed helper status")
    return result[1] == b"present"


def await_exit(local, peer, observer, timeout=60):
    deadline = perf_counter() + timeout
    while group_present(local) or group_present(peer, observer):
        if perf_counter() >= deadline:
            raise TimeoutError("Training processes still active. Check both Macs before restarting.")
        sleep(.25)


@contextmanager
def launch(command, log):
    with log.open("xb") as stream, subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


@contextmanager
def tunnel(args):
    rule = f"127.0.0.1:{args.port}:127.0.0.1:{args.port}"
    def request(action):
        unchanged(args)
        subprocess.run([*args.ssh, "-O", action, "-R", rule, args.host], check=True, timeout=10)
    request("forward")
    try:
        yield
    finally:
        # The forwarding belongs to the training master. Its death removes it.
        if unchanged(args, allow_missing=True) and connected(args):
            request("cancel")


def can_take_over(receipt):
    codes = receipt["exit_codes"]
    rows = receipt["after"]
    return (receipt["master_lost"] and receipt["peer_observed"] and receipt["groups_gone"]
            and len(codes) == 2 and type(codes[0]) is int and codes[0] != 0 and codes[1] == 255
            and not receipt["report_published"] and not receipt["adapter_published"]
            and any(row["intact"] for row in rows))


class ObservationPending(RuntimeError):
    """Launchers stopped without enough evidence to restart safely."""


JOURNAL = ".forest-p-ssh.json"


def _store_state(folder, **state):
    """Atomic private metadata. A crash must not expose a partial replacement."""
    path = folder / JOURNAL
    value = dict(kind="forest-p-ssh-guard-v1", **state)
    write_json_atomic(path, dict(value, checksum=_digest(value)), indent=2, trailing_newline=True)


def _saved_state(folder):
    path = folder / JOURNAL
    if not os.path.lexists(path):
        return None
    require(not path.is_symlink() and path.is_file(), "Invalid SSH recovery journal")
    data = _load(path)
    require(isinstance(data, dict), "Invalid SSH recovery journal")
    checksum = data.pop("checksum", None)
    require(checksum == _digest(data) and data.pop("kind", None) == "forest-p-ssh-guard-v1",
            "Damaged SSH recovery journal")
    require(data.get("status") in ("starting", "watching", "pending", "verified"),
            "Unknown SSH recovery status")
    return data


def _attempt(args, folder, local):
    stat = args.checkpoint_dir.stat()
    return dict(seed=args.seed, directory=[stat.st_dev, stat.st_ino],
                workers=_digest(_load(folder.parent / "workers.json")),
                output=str(folder.resolve()), local_group=local)


def _verified(folder):
    # Keep the marker so a completed recheck no longer exposes local process IDs.
    _store_state(folder, status="verified")


def recheck_pending(args):
    """Called under the directory lock, even for an explicit single-device retry."""
    folder = args.checkpoint_dir
    state = _saved_state(folder)
    if state is None or state["status"] == "verified":
        return None
    if not args.resume or state["status"] != "pending":
        raise ObservationPending("The previous SSH launch has no complete failure receipt. "
                                 "Check both Macs before recovering from a verified backup.")
    stat = folder.stat()
    require(state["seed"] == args.seed and state["directory"] == [stat.st_dev, stat.st_ino],
            "Pending recovery belongs to a different seed or directory")
    pair = Path(state["output"])
    def check_output():
        require(pair.is_dir() and not pair.is_symlink()
                and not any(os.path.lexists(pair / name) for name in ("report.json", "adapter"))
                and not os.path.lexists(pair.parent / "completed.json"),
                "Original launch directory missing or already contains a delivery")

    check_output()
    rows = generations(folder)
    require(rows and _digest(rows) == state["inventory"] and any(g["intact"] for g in rows),
            "Pending checkpoint set changed or has no intact generation")
    if not args.observer_socket:
        raise ObservationPending("Previous helper exit is unconfirmed. Reconnect to the original Mac "
                                 "and pass --observer-socket with --resume.")
    started = perf_counter()
    watch = copy(args)
    watch.socket = args.observer_socket
    endpoint(watch)
    try:
        watch.master_id = socket_id(watch.socket)
        meta = inspect_workers(watch)
        require(_digest(meta) == state["workers"], "Different pair, inputs or engine")
        watch.expected_host = meta["hosts"][1]
        if group_present(state["local_group"]) or group_present(state["peer_group"], watch):
            raise ObservationPending("A previous training process group is still present")
        unchanged(watch)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise ObservationPending("Could not verify both original process groups. "
                                 "Keep the checkpoint and reconnect the observer.") from exc
    check_output()
    require(generations(folder) == rows, "Checkpoints changed during exit verification")
    _verified(folder)
    return dict(hosts_match=True, groups_gone=True, inventory_sha256=_digest(rows),
                seconds=perf_counter() - started)


def train_pair(args, folder, observer, *, interrupt=None):
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint_dir
    before = generations(checkpoint)
    prefix = "ssh" + secrets.token_hex(12)
    report, adapter = folder / "report.json", folder / "adapter"
    peerlog = folder / "peer.log"

    def options(rank):
        opts = flags(args, args.seed, rank, prefix, pair=True)
        opts[opts.index("--timeout") + 1] = "20"
        opts += ["--checkpoint-dir", "unused-" + prefix if rank else str(checkpoint),
                 "--checkpoint-interval", "8"]
        if args.resume:
            opts.append("--resume")
        if not rank:
            opts += ["--output", str(report), "--save-adapter", str(adapter)]
        return opts

    local = [args.worker_python, "-IB", ROOT / SCRIPT, *options(0)]
    helper = remote(args, "exec " + shlex.join([WORKER, "-IB", "-c", _LEADER, prefix, "-IB", SCRIPT, *options(1)]))
    group = lost = stop = cut = None
    start = perf_counter()
    with tunnel(args), launch(local, folder / "root.log") as root:
        _wait_for_listener(root, args.port)
        unchanged(args)
        if observer is not None:
            attempt = _attempt(args, folder, root.pid)
            _store_state(checkpoint, status="starting", **attempt)
        with launch(helper, peerlog) as peer:
            while True:
                codes = [root.poll(), peer.poll()]
                elapsed = perf_counter() - start
                if observer is not None and group is None and codes == [None, None]:
                    pid = peer_group(peerlog, prefix)
                    if pid is not None:
                        require(group_present(pid, observer), "Helper group never became active")
                        group = pid
                        attempt["peer_group"] = group
                        _store_state(checkpoint, status="watching", **attempt)
                if interrupt is not None and cut is None and group is not None and codes == [None, None]:
                    cut = interrupt(checkpoint, start)
                if codes[1] == 255 and lost is None and not unchanged(args, allow_missing=True):
                    lost = elapsed
                if all(c is not None for c in codes):
                    break
                if lost is not None and group is not None and stop is None and elapsed - lost >= 1:
                    if root.poll() is None:
                        root.terminate()
                        stop = elapsed
                if elapsed > 180:
                    raise TimeoutError("Two-Mac launch timed out")
                sleep(.03)
    exited = perf_counter() - start
    checked = False
    after = generations(checkpoint)
    observation_error = None
    if observer is not None and codes != [0, 0] and group is not None:
        _store_state(checkpoint, status="pending", inventory=_digest(after), **attempt)
        try:
            await_exit(root.pid, group, observer)
            checked = True
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            observation_error = exc
    if observer is not None and (checked or codes == [0, 0]):
        require(generations(checkpoint) == after, "Checkpoint set changed during cleanup")
        _verified(checkpoint)
    receipt = dict(exit_codes=codes, cut=cut, master_lost=lost is not None,
                   detected_seconds=lost, stop_seconds=stop, exit_seconds=exited,
                   confirmed_seconds=perf_counter()-start, peer_observed=group is not None,
                   groups_gone=checked, before=before, after=after,
                   report_published=report.exists(), adapter_published=adapter.exists())
    write_json_atomic(folder / "command.json", receipt, overwrite=False, indent=2, trailing_newline=True)
    if observation_error is not None:
        raise ObservationPending("Helper exit unconfirmed. Preserve both directories and reconnect "
                                 "using --resume and --observer-socket.") from observation_error
    return receipt


def verify_result(folder, args, hosts, *, pair):
    report = _load(folder / "report.json")
    require(report["contract"]["seed"] == args.seed and report["optimizer_steps"] == 32
            and report["physical_hosts_checked"] is pair
            and [w["host_sha256"] for w in report["workers"]] == hosts[:2 if pair else 1],
            "Unexpected training result")
    require(any(g["intact"] and g["step"] == 32 and g["sha256"] == report["recovery"]["checkpoint_sha256"]
                for g in generations(args.checkpoint_dir)), "No matching final checkpoint")
    verify_export(report, folder / "adapter")
    return report


@contextmanager
def exclusive_launch(checkpoint, resume):
    """Reserve the entire dedicated job directory across both launches."""
    import fcntl

    if not resume:
        checkpoint.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(checkpoint, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This checkpoint directory already has an active controller") from error
        namespaces = list(checkpoint.glob("forest-p-v1-*"))
        if resume:
            require(len(namespaces) == 1 and not namespaces[0].is_symlink()
                    and namespaces[0].is_dir(), "Expected a single original checkpoint namespace")
        else:
            require(not namespaces, "Existing training state. Use --resume or a new directory.")
        yield
    finally:
        os.close(fd)


def execute(args, *, interrupt=None):
    # Keep this lock distinct from TrainingJob's lock on the child workload.
    with exclusive_launch(args.checkpoint_dir, args.resume):
        return _execute(args, interrupt=interrupt)


def _execute(args, *, interrupt):
    start = perf_counter()
    require(not args.single or args.resume, "Single-Mac takeover requires --resume")
    require(not args.single or not args.takeover_on_disconnect, "Choose single or supervised training")
    recheck = recheck_pending(args)
    if not args.single:
        args.master_id = socket_id(args.socket)
    observer = observer_for(args) if args.takeover_on_disconnect else None
    meta = inspect_workers(args, observer, single=args.single)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    if recheck:
        write(folder / "rechecked.json", recheck)
    write(folder / "workers.json", meta)
    hosts = meta["hosts"]
    use_single = args.single
    if not use_single:
        pair = train_pair(args, folder / "pair", observer, interrupt=interrupt)
        if pair["exit_codes"] != [0, 0]:
            require(observer is not None and can_take_over(pair),
                    f"No safe automatic restart. Inspect both Macs and {folder}/pair before resuming.")
            use_single = True
    if use_single:
        run_job(args, folder / "single", args.checkpoint_dir, hosts,
                pair=False, resume=True, shrink=True)
    phase = "single" if use_single else "pair"
    report = verify_result(folder / phase, args, hosts, pair=not use_single)
    result = dict(phase=phase, automatic=use_single and not args.single, seconds=perf_counter()-start,
                  resumed_from_step=report["recovery"]["resumed_from_step"],
                  validation_loss=report["validation_loss"])
    write(folder / "completed.json", result)
    return result

