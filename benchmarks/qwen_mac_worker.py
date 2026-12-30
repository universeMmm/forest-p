"""Launch the dev51 Qwen worker on the coordinator, helper, or both Macs."""
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import secrets
import shlex
import subprocess
from time import perf_counter

from benchmarks.run_mac_forecast import _forward, _wait_for_listener, require
from benchmarks.run_qwen_macs import FILES, PACKAGES, ROOT, SCRIPT, flags, write
from benchmarks.check_qwen_macs import FIXTURE
from benchmarks.qwen_cluster import _digest, _identity
from benchmarks.summarize_qwen_trials import _load


VERSION = "0.5.0.dev51"
WORKER = "../../venv/bin/python"
LABEL = {("a",): "single_a", ("b",): "single_b", ("a", "b"): "pair"}


def endpoint(args):
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9.-]*", args.host) and args.ssh_config.is_file()
            and 1024 <= args.port <= 65535, "Invalid SSH settings")
    # If the owner's authenticated master goes away, do not open a new connection.
    args.ssh = ["ssh", "-F", str(args.ssh_config), "-S", str(args.socket),
                "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
                "-o", "ProxyCommand=false"]


def connected(args):
    if not args.socket.is_socket():
        return False
    try:
        return subprocess.run([*args.ssh, "-O", "check", args.host], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=3).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _remote(args, command):
    setup = ('set -eu; umask 077; cd "$HOME/.forest-p/dev51/qwen/t1"; '
             'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 '
             'HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false; ')
    return [*args.ssh, "-n", args.host, setup + command]


def files(args):
    result = {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
    for name, digest in FIXTURE.items():
        path = args.fixture / Path(name).name
        require(sha256(path.read_bytes()).hexdigest() == digest, "Wrong train or validation input")
        result[name] = digest
    return result


def inspect_workers(args, peer):
    # Validate actual module files, not just package metadata or SSH aliases.
    inspect = f"""import hashlib, json, socket, sys
from importlib.metadata import version
from pathlib import Path
from hashlib import sha256
import forest_p
folder = Path(forest_p.__file__).resolve().parent
if not folder.is_relative_to(sys.prefix):
    raise ValueError("Worker imports an engine from another environment")
def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
print(json.dumps(dict(versions={{k:version(k) for k in {PACKAGES!r}}},
                      engine=digest({{p.name:sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.py')}}),
                      host=digest(socket.gethostname().casefold().rstrip('.')))))
"""
    hashes = files(args)
    local = json.loads(subprocess.check_output([args.worker_python, "-IB", "-c", inspect], timeout=30))
    require(version("forest-p") == local["versions"]["forest-p"] == VERSION, "Use the dev51 wheel on all hosts")
    hosts = [local.pop("host")]
    if peer:
        lines = "".join(f"{digest}  {path}\n" for path, digest in hashes.items())
        cmd = f"printf %s {shlex.quote(lines)} | shasum -a 256 -c - >&2; "
        cmd += f"exec {WORKER} -IB -c " + shlex.quote(inspect)
        other = json.loads(subprocess.check_output(_remote(args, cmd), timeout=40))
        hosts.append(other.pop("host"))
        require(hosts[0] != hosts[1] and local == other, "Expected separate hosts with matching workers")
    return dict(**local, hosts=hosts, files=hashes)


def launch(args, folder, seed, label, hosts):
    pair = label in ("pair", "preflight")
    tag = f"{seed}-{label}"
    prefix = "qwen" + secrets.token_hex(10)
    path = folder / (tag + ".json")
    def options(rank):
        return flags(args, seed, rank, prefix, pair=pair, preflight=label == "preflight")
    local = [args.worker_python, "-IB", ROOT / SCRIPT, *options(0), "--output", path]
    remote = [WORKER, "-IB", SCRIPT, *options(1)]
    started = perf_counter()
    with (folder / (tag + ".log")).open("xb") as log:
        if label == "single_b":
            name = prefix + ".json"
            command = shlex.join([*remote, "--output", name]) + " >&2; cat " + name
            raw = subprocess.check_output(_remote(args, command), stderr=log, timeout=240)
            write(path, json.loads(raw))
        else:
            context = _forward(args.ssh, args.host, args.port) if pair else nullcontext()
            with context, subprocess.Popen(local, stdin=subprocess.DEVNULL, stdout=log, stderr=log) as proc:
                try:
                    if pair:
                        _wait_for_listener(proc, args.port)
                        subprocess.run(_remote(args, "exec " + shlex.join(remote)), check=True,
                                       stdout=log, stderr=log, timeout=240)
                    require(proc.wait(timeout=240) == 0, f"Qwen worker failed, see {tag}.log")
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
    report = _load(path)
    require(report["contract"]["seed"] == seed and report["physical_hosts_checked"] is pair
            and report.get("ssh_tunnel", False) is pair and 0 < report["wall_seconds"] <= perf_counter() - started,
            "Incorrect launch receipt")
    if label == "preflight":
        require(report["passed"] is True and report["contract"]["steps"] == 32 and report["weights"] == dict(
            bytes=988097824, files=1, tensors=290,
            sha256="898bd10295f0b90d8c2074234dd0c41ca21cb08fcdee69f34887ca1c5224f200"), "Wrong base or preflight")
    else:
        expected = hosts if pair else [hosts[int(label == "single_b")]]
        require([w["host_sha256"] for w in report["workers"]] == expected, "Different worker than preflight")
    return report

