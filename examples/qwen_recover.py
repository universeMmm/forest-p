"""Train or explicitly resume a checkpointed dev51 Qwen LoRA job on two Macs.

The controller always owns the checkpoint directory. See benchmarks/QWEN_LINK.md.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
from time import perf_counter, sleep

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import _verify_end
from benchmarks.qwen_delivery import verify_export
from benchmarks.qwen_mac_worker import (ROOT, SCRIPT, WORKER, _forward, _load, _remote, _wait_for_listener,
                                        connected, endpoint, flags, inspect_workers, require, write)


def settings(parser):
    for name in ("model-dir", "fixture", "worker-python", "socket", "ssh-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=29598)
    parser.add_argument("--seed", type=int, default=95501)


def configure(args):
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    endpoint(args)
    require(0 <= args.seed < 2**31 - 3, "Invalid seed")


def route(resume, peer, single, allow_shrink):
    require(resume or not (allow_shrink or single), "Start the checkpointed job on both Macs")
    if single:
        return "single"
    if peer:
        return "pair"
    require(allow_shrink, "Helper missing. Resume explicitly with --allow-shrink or reopen the SSH master.")
    return "single"


def generations(directory):
    rows = []
    for path in sorted(directory.glob("forest-p-v1-*/*.pt")):
        require(not path.is_symlink() and path.is_file(), "Unexpected checkpoint file")
        step, _, expected = path.stem.split("-")
        actual = sha256(path.read_bytes()).hexdigest()
        rows.append(dict(step=int(step), expected=expected, sha256=actual, bytes=path.stat().st_size,
                         intact=actual == expected))
    return rows


@contextmanager
def _process(command, log):
    with log.open("xb") as stream, subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                                    stdout=stream, stderr=stream) as worker:
        try:
            yield worker
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    worker.kill()


def peer_failure(root, codes, elapsed, notice):
    """Request one graceful coordinator shutdown after a confirmed nonzero peer exit.

    A disconnected SSH client (255) or local signal gives no remote exit code.
    Leave the Store timeout intact in those cases. Never signal unrelated jobs.
    """
    if len(codes) != 2 or codes[0] is not None or codes[1] is None or not 0 < codes[1] < 255:
        return notice
    if notice is None:
        return dict(exit_code=codes[1], observed_seconds=elapsed, requested_seconds=None)
    if notice["requested_seconds"] is None and elapsed - notice["observed_seconds"] >= 1.:
        if root.poll() is None:
            root.terminate()
            notice["requested_seconds"] = elapsed
    return notice


def run_job(args, folder, checkpoint, hosts, *, pair, resume, shrink=False, export=True,
            interruption=None, strict_test=False, stop_on_peer_failure=False):
    require(not shrink or (resume and not pair), "Invalid shrink settings")
    require(interruption is None or (pair and not resume and not strict_test), "Invalid fault settings")
    folder.mkdir(parents=True, exist_ok=False)
    prefix = "resume" + secrets.token_hex(10)
    report = folder / "report.json"
    adapter = folder / "adapter"
    before = generations(checkpoint)

    def options(rank):
        opts = flags(args, args.seed, rank, prefix, pair=pair)
        if pair:
            opts[opts.index("--timeout") + 1] = "20"
        opts += ["--checkpoint-dir", "unused-" + prefix if rank else str(checkpoint),
                 "--checkpoint-interval", "8"]
        if resume:
            opts.append("--resume")
        if shrink:
            opts.append("--allow-shrink")
        if rank == 0:
            opts += ["--output", str(report)]
            if export:
                opts += ["--save-adapter", str(adapter)]
        return opts

    local = [args.worker_python, "-IB", ROOT / SCRIPT, *options(0)]
    started = perf_counter()
    context = _forward(args.ssh, args.host, args.port) if pair else nullcontext()
    if interruption is not None:
        context = interruption.channel(args)
    with ExitStack() as stack:
        link = stack.enter_context(context)
        root = stack.enter_context(_process(local, folder / "root.log"))
        workers = [root]
        if pair:
            _wait_for_listener(root, args.port)
            remote = _remote(args, "exec " + shlex.join([WORKER, "-IB", SCRIPT, *options(1)]))
            workers.append(stack.enter_context(_process(remote, folder / "peer.log")))
        cut = None
        notice = None
        while True:
            exits = [p.poll() for p in workers]
            elapsed = perf_counter() - started
            if all(code is not None for code in exits):
                break
            if stop_on_peer_failure:
                notice = peer_failure(root, exits, elapsed, notice)
            if interruption is not None and cut is None and all(code is None for code in exits):
                cut = interruption.check(link, checkpoint, started)
            if elapsed > 180:
                raise TimeoutError(f"Worker deadline exceeded. Inspect {folder}")
            sleep(.02)
    seconds = perf_counter() - started
    after = generations(checkpoint)
    receipt = dict(pair=pair, resume=resume, shrink=shrink, export=export, exit_codes=exits,
                   seconds=seconds, before=before, after=after, cut=cut,
                   report_published=report.exists(), adapter_published=adapter.exists())
    if strict_test:
        receipt["topology_rejected"] = "Checkpoint topology" in (folder / "root.log").read_text(errors="replace")
    if stop_on_peer_failure:
        receipt["peer_failure"] = notice
    write(folder / "command.json", receipt)
    if interruption is not None or strict_test:
        require(all(code != 0 for code in exits) and not report.exists() and not adapter.exists(),
                f"Unexpected success or partial delivery in {folder}")
        if strict_test:
            require(receipt["topology_rejected"] and before == after, "Strict restart failed for the wrong reason")
        else:
            require(cut is not None and cut["closed"] > 0, "Did not interrupt active training")
        return receipt
    require(all(code == 0 for code in exits), f"Training failed, inspect {folder}")
    result = _load(report)
    state = result["recovery"]
    require(result["contract"]["seed"] == args.seed and result["optimizer_steps"] == 32
            and result["physical_hosts_checked"] is pair and result.get("ssh_tunnel", False) is pair
            and [w["host_sha256"] for w in result["workers"]] == hosts[:len(workers)]
            and state["omit_frozen"] and state["interval"] == 8, "Bad recovery report")
    _verify_end(result["contract"], result["workers"], result["history"], cursor=state["resumed_from_step"])
    require(any(g["intact"] and g["step"] == 32 and g["sha256"] == state["checkpoint_sha256"]
                and g["bytes"] == state["checkpoint_bytes"] for g in after), "Missing final checkpoint")
    if export:
        verify_export(result, adapter)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-shrink", action="store_true", help="Permit the original root to take over")
    parser.add_argument("--single", action="store_true", help="Stay on the original root after shrinking")
    parser.add_argument("--stop-on-peer-failure", action="store_true",
                        help="Request local shutdown one second after a confirmed helper error")
    args = parser.parse_args()
    configure(args)
    pair = route(args.resume, not args.single and connected(args), args.single, args.allow_shrink) == "pair"
    meta = inspect_workers(args, pair)
    receipt = run_job(args, args.output, args.checkpoint_dir, meta["hosts"], pair=pair,
                      resume=args.resume, shrink=args.allow_shrink and not pair,
                      stop_on_peer_failure=args.stop_on_peer_failure)
    report = _load(args.output / "report.json")
    print(json.dumps(dict(workers=len(report["workers"]), seconds=receipt["seconds"],
                          recovery=report["recovery"], validation_loss=report["validation_loss"])))


if __name__ == "__main__":
    main()
