"""Compare MPS on two Macs separately and together over an existing SSH control connection.

All assets must already be present on both hosts. See QWEN_MACS.md.
The controller uses a local, installed Python worker and never copies weights.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.run_mac_forecast import _forward, _wait_for_listener, require
from benchmarks.summarize_qwen_trials import summarize, LABELS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "benchmarks/qwen_cluster.py"
FILES = (SCRIPT, "benchmarks/__init__.py", "benchmarks/_payload_meter.py", "benchmarks/qwen_phases.py",
         "benchmarks/qwen_weights.py", "examples/finetune_qwen.py")
PACKAGES = ("forest-p", "torch", "transformers", "peft", "safetensors")


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def manifest(first):
    return {"trials": [dict(seed=s, order=list(LABELS[::1 if i % 2 == 0 else -1]),
                            **{k: f"{s}-{k}.json" for k in LABELS})
                       for i, s in enumerate(range(first, first + 6))]}


def remote(args, command):
    setup = (f'set -eu; umask 077; cd "$HOME/.forest-p/dev50/qwen/{args.remote_dir}"; '
             'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 '
             'HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false; ')
    return [*args.ssh, "-n", args.host, setup + command]


def check_files(args):
    hashes = {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
    for name in ("train.txt", "validation.txt"):
        hashes["fixture/" + name] = sha256((args.fixture / name).read_bytes()).hexdigest()
    check = "".join(f"{h}  {f}\n" for f, h in hashes.items())
    inspect = ("import json;from importlib.metadata import version;"
               f"print(json.dumps({{k:version(k) for k in {PACKAGES!r}}}))")
    local = json.loads(subprocess.check_output([args.worker_python, "-IB", "-c", inspect], timeout=20))
    cmd = f"printf %s {shlex.quote(check)} | shasum -a 256 -c - >&2; "
    cmd += "exec ../../venv/bin/python -IB -c " + shlex.quote(inspect)
    peer = json.loads(subprocess.check_output(remote(args, cmd), timeout=25))
    require(local == peer and version("forest-p") == local["forest-p"], "package versions differ")
    return dict(files=hashes, versions=local)


def flags(args, seed, rank, prefix, *, pair=False, preflight=False):
    fixture = Path("fixture") if rank else args.fixture
    options = ["--model-dir", "../model" if rank else str(args.model_dir),
               "--train", str(fixture / "train.txt"), "--validation", str(fixture / "validation.txt"),
               "--seed", str(seed), "--epochs", "1", "--cpu-threads", "4", "--max-length", "64",
               "--batch-size", "2", "--microbatch-size", "1", "--lr", "0.0001", "--devices", "mps"]
    if pair:
        options.extend(["mps", "--mode", "physical", "--ssh-tunnel", "--node-rank", str(rank),
                        "--master-port", str(args.port), "--prefix", prefix, "--timeout", "150"])
    if preflight:
        options.append("--preflight")
    return options


def run(args, seed, label):
    pair = label in ("preflight", "pair")
    check = label == "preflight"
    tag = f"{seed}-{label}"
    target = args.output / (tag + ".json")
    prefix = "qwen" + secrets.token_hex(10)
    local = [args.worker_python, "-IB", ROOT / SCRIPT, *flags(args, seed, 0, prefix, pair=pair, preflight=check),
             "--output", target]
    other = ["../../venv/bin/python", "-IB", SCRIPT, *flags(args, seed, 1, prefix, pair=pair, preflight=check)]
    started = time.perf_counter()
    with (args.output / (tag + ".log")).open("xb") as log:
        if label == "single_b":
            # Keep the peer report until both the training process and SSH have returned.
            path = prefix + ".json"
            cmd = shlex.join([*other, "--output", path]) + " >&2; cat " + path
            raw = subprocess.check_output(remote(args, cmd), stderr=log, timeout=240)
            write(target, json.loads(raw))
        else:
            tunnel = _forward(args.ssh, args.host, args.port) if pair else nullcontext()
            with tunnel, subprocess.Popen(local, stdin=subprocess.DEVNULL, stdout=log, stderr=log) as root:
                try:
                    if pair:
                        _wait_for_listener(root, args.port)
                        subprocess.run(remote(args, "exec " + shlex.join(other)), stdout=log, stderr=log,
                                       check=True, timeout=240)
                    require(root.wait(timeout=240) == 0, f"local failure in {tag}")
                finally:
                    if root.poll() is None:
                        root.terminate()
                        try:
                            root.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            root.kill()
    elapsed = time.perf_counter() - started
    result = json.loads(target.read_bytes())
    require(result["contract"]["seed"] == seed and result["contract"]["steps"] == 32
            and result["physical_hosts_checked"] == pair and result.get("ssh_tunnel", False) == pair,
            "unexpected receipt")
    require(0 < result["wall_seconds"] <= elapsed, "invalid time")
    if check:
        require(result["passed"] is True, "failed preflight")
    write(args.output / (tag + "-command.json"), dict(seed=seed, label=label, seconds=elapsed))
    print(tag, round(elapsed, 3), result.get("validation_loss"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "fixture", "output", "ssh-config", "socket", "worker-python"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--host", required=True)
    p.add_argument("--remote-dir", default="t1")
    p.add_argument("--port", type=int, default=29594)
    p.add_argument("--first-seed", type=int, default=95601)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    require(all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9.-]*", x) for x in (args.host, args.remote_dir))
            and args.socket.is_socket() and args.ssh_config.is_file(), "invalid SSH endpoint")
    require(0 <= args.first_seed < 2**64 - 5 and 1024 <= args.port <= 65535, "invalid seed or port")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    args.ssh = ["ssh", "-F", str(args.ssh_config), "-S", str(args.socket), "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no"]
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "inputs.json", check_files(args))
    trials = manifest(args.first_seed)
    write(args.output / "manifest.json", trials)
    run(args, args.first_seed, "preflight")
    if args.preflight_only:
        return
    for trial in trials["trials"]:
        for mode in trial["order"]:
            run(args, trial["seed"], mode)
    summary = summarize(args.output / "manifest.json")
    write(args.output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("eligible", "passed", "valid_count", "median_gap_percent")}))
    require(summary["eligible"], "ineligible trials, see summary.json")


if __name__ == "__main__":
    main()
