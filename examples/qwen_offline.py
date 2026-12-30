"""Create an independent Qwen run on the original Mac while the helper is unreachable.

Use only trusted local files. Never changes the old journal, contacts the
helper or certifies that the old job has stopped on the remote machine.
"""
import argparse
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_link_state import GENERATION
from benchmarks.qwen_ssh_session import (JOURNAL, _load, _saved_state, exclusive_launch, generations,
                                         group_present, inspect_workers, require, verify_result)
from benchmarks.report import write_json_atomic
from examples.qwen_recover import run_job


def _write(path, value):
    write_json_atomic(path, value, overwrite=False, indent=2, trailing_newline=True)


def _receipt(path):
    require(path.is_file() and not path.is_symlink(), "Missing or unsafe original receipt")
    return _load(path)


def _inputs(args, namespace):
    root = args.checkpoint_dir
    state = _saved_state(root)
    require(state and state["status"] == "pending", "Expected an unresolved supervised launch")
    stat = root.stat()
    require(type(state["seed"]) is int and state["seed"] == args.seed
            and state["directory"] == [stat.st_dev, stat.st_ino], "Different seed or checkpoint directory")
    require(type(state["peer_group"]) is int and state["peer_group"] > 1
            and not group_present(state["local_group"]), "Cannot establish local group exit")
    pair = Path(state["output"])
    require(pair.name == "pair" and pair.is_dir() and pair == pair.resolve(strict=True)
            and not any(os.path.lexists(pair.parent / name)
                        for name in ("completed.json", "single", "pair/report.json", "pair/adapter")),
            "Original output directory moved, missing or already contains a delivery")
    workers = _receipt(pair.parent / "workers.json")
    require(_digest(workers) == state["workers"] and len(workers["hosts"]) == 2
            and len(set(workers["hosts"])) == 2, "Different original workers")
    command = _receipt(pair / "command.json")
    local, peer = command["exit_codes"]
    require(command["master_lost"] is command["peer_observed"] is True
            and command["groups_gone"] is command["report_published"] is command["adapter_published"] is False
            and type(local) is int and local != 0 and type(peer) is int and peer == 255,
            "Expected a lost training connection with no delivery and an unconfirmed peer")
    require(re.fullmatch("forest-p-v1-[0-9a-f]{64}", namespace.name)
            and list(root.glob("forest-p-v1-*")) == [namespace], "Unexpected checkpoint namespace")
    snapshots = sorted(namespace.glob("*.pt"))
    require(snapshots and all(GENERATION.fullmatch(p.name) and p.is_file() and not p.is_symlink()
                              for p in snapshots), "Malformed snapshot name or unsafe generation")
    rows = generations(root)
    require([r["step"] for r in rows] == [8, 16, 24][:len(rows)]
            and all(r["intact"] for r in rows) and _digest(rows) == state["inventory"] == _digest(command["after"]),
            "Expected an unchanged, complete prefix ending at step 8, 16 or 24")
    return (root / JOURNAL).read_bytes(), pair.parent, workers, command, rows, snapshots


def _copy(snapshots, rows, dest):
    namespace = dest / snapshots[0].parent.name
    namespace.mkdir(mode=0o700)
    for path, row in zip(snapshots, rows, strict=True):
        # Read exactly the bytes whose digest we check. Do not hardlink the
        # two lineages, including generations that should remain immutable.
        data = path.read_bytes()
        require(sha256(data).hexdigest() == row["sha256"], "Source changed during copy")
        with (namespace / path.name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


def _independent(snapshots, rows, dest):
    copies = sorted(dest.glob("forest-p-v1-*/*.pt"))[:len(rows)]
    require(len(copies) == len(rows) and generations(dest)[:len(rows)] == rows
            and all(c.name == s.name and c.stat().st_nlink == 1 and not c.samefile(s)
                    for c, s in zip(copies, snapshots, strict=True)), "Invalid independent snapshot copy")


def execute(args):
    """A separate output lineage requires explicit consent, even after a failed retry."""
    from forest_p._training_checkpoint import _writer_lock

    require(args.accept_unknown_peer is True, "Acknowledge that remote training may still be active")
    require(type(args.seed) is int and 0 <= args.seed < 2**31 - 3, "Invalid seed")
    start = perf_counter()
    root = args.checkpoint_dir
    with exclusive_launch(root, resume=True):
        namespace, = root.glob("forest-p-v1-*")
        with _writer_lock(namespace):
            original = _inputs(args, namespace)
            _, failed, workers, _, rows, snapshots = original
            parent = args.output.parent.resolve(strict=True)
            require(not os.path.lexists(args.output)
                    and not any(p.samefile(old) for p in (parent, *parent.parents) for old in (root, failed)),
                    "Choose a new output outside the original checkpoints and run directory")
            local = inspect_workers(args, single=True)
            require(local == dict(workers, hosts=workers["hosts"][:1]), "Wrong original root or environment")
            out = parent / args.output.name
            out.mkdir(mode=0o700)
            job = copy(args)
            job.checkpoint_dir = dest = out / "checkpoints"
            job.output = out
            with exclusive_launch(dest, resume=False):
                _copy(snapshots, rows, dest)
                _independent(snapshots, rows, dest)
                require(_inputs(args, namespace) == original, "Source changed before launch")
                _write(out / "workers.json", local)
                prepared = perf_counter() - start
                run_job(job, out / "single", dest, local["hosts"], pair=False, resume=True, shrink=True)
                report = verify_result(out / "single", job, local["hosts"], pair=False)
                cursor = report["recovery"]["resumed_from_step"]
                require(cursor == rows[-1]["step"] and report["recovery"]["executed_steps"] == 32 - cursor
                        and report["transport"] == "FileStore"
                        and [r["step"] for r in generations(dest)] == [8, 16, 24, 32],
                        "Wrong continuation or transport")
                _independent(snapshots, rows, dest)
                require(_inputs(args, namespace) == original, "Original job changed during isolated run")
                branch = dict(kind="qwen-isolated-v1", seed=args.seed, peer_exit="unknown",
                              original_status="pending", source_unchanged=True, independent_files=True,
                              local_group_gone=True, inventory_sha256=_digest(rows), source_step=cursor,
                              source_sha256=rows[-1]["sha256"], prepare_seconds=prepared)
                _write(out / "branch.json", branch)
                done = dict(phase="single", automatic=False, seconds=perf_counter() - start,
                            resumed_from_step=cursor, validation_loss=report["validation_loss"])
                _write(out / "completed.json", done)
                return dict(**done, branch=branch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint-dir", "output", "worker-python", "fixture", "model-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--accept-unknown-peer", action="store_true", required=True,
                        help="Create a new local branch even though the helper may still be running")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    try:
        result = execute(args)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
        print(json.dumps(dict(status="isolated_run_failed", reason=str(exc))), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
