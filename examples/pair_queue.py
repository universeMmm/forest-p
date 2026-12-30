"""Submit pairs of comparable experiments, resuming only verified whole pairs.

This example uses the dev54 experiments implementation and local writer lock.
Use trusted, deterministic scripts and a private local filesystem. The head
file and export checks detect accidental damage, not malicious replacement.
"""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import re
import stat
import sys
from time import perf_counter
from uuid import uuid4

from forest_p import _cli_experiments as experiments
from forest_p.__main__ import _version
from forest_p._cli_training import _digest, _unique
from forest_p._experiment_store import _FILE
from forest_p._training_checkpoint import _writer_lock
from forest_p._training_series import _validate_seeds

FIXED = ("cpu", "accelerator", "parallel", "joint")
PROTOCOL = "forest-p-pair-queue-v1"
HEAD = "queue.json"


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("recipe", type=Path, help="trusted Python script implementing make_job and compare")
    p.add_argument("--queue", required=True, type=Path, help="dedicated local directory")
    p.add_argument("--workload", required=True, help="revision of the data, base, helpers and quality check")
    p.add_argument("--environment", default="local-v1", help="change when hardware or operating conditions change")
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="ordered, distinct pairs")
    p.add_argument("--first", choices=FIXED, nargs="+", default=[],
                   help="one fixed placement per initial pair. Later pairs use learn")
    p.add_argument("--accelerator", choices=("mps", "cuda:0"))
    p.add_argument("--steps", type=int)
    p.add_argument("--export", choices=("weights", "adapter"), default="weights")
    p.add_argument("--interchangeable", action="store_true",
                   help="allow sharing timing evidence across equivalent seed pairs")
    p.add_argument("--run", action="store_true", help="explicitly execute, otherwise inspect only")
    p.add_argument("--resume", action="store_true", help="continue an existing queue after checking completed exports")
    p.add_argument("--retry-uncommitted", action="store_true",
                   help="after stopping all previous workers, retry a whole unfinished pair in a new folder")
    p.add_argument("--max-pairs", type=int, help="maximum new pairs for this invocation")
    args = p.parse_args(argv)
    args.queue = args.queue.absolute()
    args.recipe = args.recipe.resolve(strict=True)
    _validate_seeds(args.seeds)
    if len(args.seeds) % 2 or len(args.first) > len(args.seeds)//2:
        raise ValueError("Use complete seed pairs and at most one initial placement per pair")
    if any(k != "cpu" for k in args.first) and not args.accelerator:
        raise ValueError("Choose an accelerator for non-CPU placements")
    if any(n is not None and n < 1 for n in (args.steps, args.max_pairs)):
        raise ValueError("Provide positive counts")
    if (args.max_pairs and not args.run) or (args.retry_uncommitted and not (args.run and args.resume)):
        raise ValueError("Use --max-pairs with --run and --retry-uncommitted with --run --resume")
    if not args.workload.strip() or not args.environment.strip() or args.recipe.suffix != ".py":
        raise ValueError("Expected nonempty revisions and a .py recipe")
    return args


def _file(path):
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_nlink != 1:
        raise ValueError("Expected a regular queue file with no other hard links")
    return path.read_bytes()


def _directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (os.name == "posix" and
           (info.st_uid != os.geteuid() or info.st_mode & 0o077)):
        raise ValueError("Expected a private, owned local directory without symlinks")


def _sha(path):
    return sha256(_file(path)).hexdigest()


def _installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _spec(args):
    from forest_p._optional import require_torch

    version = _version()
    if not version:
        raise ValueError("Install the wheel before submitting this queue")
    return dict(protocol=PROTOCOL, trainer_version=version, recipe_sha256=sha256(args.recipe.read_bytes()).hexdigest(),
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                revision=_digest([args.workload, args.environment]), accelerator=args.accelerator, first=args.first,
                steps=args.steps, seeds=args.seeds, export=args.export, interchangeable=args.interchangeable,
                python=list(sys.version_info[:3]), threads=require_torch().get_num_threads(),
                versions={k: _installed(k) for k in ("torch", "transformers", "peft", "safetensors")})


def _mode(spec, index):
    return spec["first"][index] if index < len(spec["first"]) else "learn"


def _read(path):
    return json.loads(_file(path), object_pairs_hook=_unique)


def _store(root, state):
    # Publish a new single head only after the referenced receipt and models exist.
    head = dict(state, sha256=_digest(state))
    temp = root / (".head-" + uuid4().hex)
    with temp.open("x", encoding="utf-8") as f:
        json.dump(head, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, root / HEAD)


def _folder(root, index, name):
    if not isinstance(name, str) or not re.fullmatch(f"pair-{index+1:04d}-[a-f0-9]{{32}}", name):
        raise ValueError("Unexpected pair identity")
    return root / name


def _checked(root, spec, index, name):
    folder = _folder(root, index, name)
    _directory(folder)
    _directory(folder / "history")
    history = folder / "history" / _FILE
    if set((folder / "history").iterdir()) != {history}:
        raise ValueError("Expected one closed timing database")
    data = _read(folder / "receipt.json")
    summary = experiments.summarize(data, verify_export=folder / "models")
    mode = _mode(spec, index)
    seeds = spec["seeds"][index*2:index*2+2]
    devices = ["cpu"] + ([spec["accelerator"]] if spec["accelerator"] else [])
    if (data["mode"] != mode or data["seeds"] != seeds or data["devices"] != devices
            or data["trainer_version"] != spec["trainer_version"] or data["recipe_sha256"] != spec["recipe_sha256"]
            or data["interchangeable"] is not spec["interchangeable"] or data["export_kind"] != spec["export"]
            or spec["steps"] is not None and data["steps"] != spec["steps"]
            or data["report"]["history"]["status"] != "recorded"
            or not all(t["export_verified"] is True for t in summary["tasks"])):
        raise ValueError("Pair recipe, settings, history or outputs changed")
    action = "fixed"
    if mode == "learn":
        advice = data["advice"]
        action = advice["action"]
        if (advice["remaining"] != len(spec["seeds"]) // 2 - index
                or action not in ("first", "compare", "confirm", "execute")):
            raise ValueError("Unexpected learning horizon or decision")
    return dict(folder=name, receipt_sha256=data["sha256"], history_sha256=_sha(history),
                workload=data["workload"], seeds=seeds, mode=mode, action=action,
                selected=summary["selected"], devices=[t["devices"] for t in summary["tasks"]])


def _restore(root, spec):
    head = _read(root / HEAD)
    if head.pop("sha256") != _digest(head) or _digest(head["spec"]) != _digest(spec):
        raise ValueError("Queue identity or settings changed")
    rows = head["completed"]
    if not isinstance(rows, list) or len(rows) > len(spec["seeds"])//2:
        raise ValueError("Invalid queue length")
    for i, old in enumerate(rows):
        if _digest(old) != _digest(_checked(root, spec, i, old["folder"])):
            raise ValueError("Committed receipt or timing history changed")
    if spec["interchangeable"] and len({r["workload"] for r in rows}) > 1:
        raise ValueError("Non-equivalent pairs in shared history")
    if head["pending"] is not None:
        if len(rows) == len(spec["seeds"])//2:
            raise ValueError("Unexpected pending work")
        _folder(root, len(rows), head["pending"])
    return head


def _launch(args, spec, index, folder):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    experiments.arguments(parser.add_subparsers())
    mode = _mode(spec, index)
    seeds = spec["seeds"][index*2:index*2+2]
    cmd = ["experiments", str(args.recipe), "--seeds", *map(str, seeds), "--run", mode,
           "--workload", args.workload, "--environment", args.environment,
           "--history-dir", str(folder / "history"), "--output", str(folder / "receipt.json"),
           "--export", args.export, "--export-dir", str(folder / "models")]
    if args.interchangeable:
        cmd.append("--interchangeable")
    if args.accelerator:
        cmd.extend(("--accelerator", args.accelerator))
    if args.steps is not None:
        cmd.extend(("--steps", str(args.steps)))
    if mode == "learn":
        cmd.extend(("--remaining", str(len(spec["seeds"]) // 2 - index)))
    with redirect_stdout(sys.stderr):
        result = experiments.execute(parser.parse_args(cmd), spec["trainer_version"])
    if result["report"]["quality_ok"] is not True:
        raise ValueError("Failed experiment pair. Check the uncommitted receipt")


def _submit(args, state):
    root, spec, rows = args.queue, state["spec"], state["completed"]
    index = len(rows)
    if _digest(_spec(args)) != _digest(spec):
        raise ValueError("Recipe or environment changed during submission")
    name = f"pair-{index+1:04d}-" + uuid4().hex
    folder = _folder(root, index, name)
    state["pending"] = name
    _store(root, state)
    folder.mkdir(mode=0o700)
    directory = folder / "history"
    directory.mkdir(mode=0o700)
    if spec["interchangeable"] and rows:
        old = _folder(root, index-1, rows[-1]["folder"]) / "history" / _FILE
        raw = _file(old)
        if sha256(raw).hexdigest() != rows[-1]["history_sha256"]:
            raise ValueError("Timing history changed during submission")
        target = directory / _FILE
        target.touch(mode=0o600, exist_ok=False)
        target.write_bytes(raw)
    _launch(args, spec, index, folder)
    checked = _checked(root, spec, index, name)
    if rows and spec["interchangeable"] and checked["workload"] != rows[0]["workload"]:
        raise ValueError("Workload changed. This pair was not committed")
    if _digest(_spec(args)) != _digest(spec):
        raise ValueError("Recipe or environment changed during training")
    rows.append(checked)
    state["pending"] = None
    _store(root, state)


def run(args):
    start = perf_counter()
    spec = _spec(args)
    count = len(spec["seeds"])//2
    root = args.queue
    if root.is_symlink():
        raise ValueError("Queue directory must not be a symlink")
    fresh = not root.exists()
    if args.resume and fresh:
        raise ValueError("Cannot resume a missing queue")
    if args.run and not args.resume and not fresh:
        raise ValueError("Use a new directory or explicitly --resume the existing queue")
    state = dict(spec=spec, completed=[], pending=None)
    prior = 0
    if not fresh or args.run:
        if fresh:
            root.mkdir(mode=0o700)
        _directory(root)
        with _writer_lock(root):
            if fresh:
                _store(root, state)
            else:
                state = _restore(root, spec)
            prior = len(state["completed"])
            if args.run:
                if state["pending"] is not None and not args.retry_uncommitted:
                    raise ValueError("Uncommitted pair. Stop old workers before using --retry-uncommitted")
                if args.retry_uncommitted and state["pending"] is None:
                    raise ValueError("No uncommitted pair")
                for _ in range(min(count - prior, args.max_pairs or count)):
                    _submit(args, state)
    rows = state["completed"]
    return dict(protocol=PROTOCOL, trainer_version=spec["trainer_version"], preview=not args.run,
                completed=len(rows), verified_existing=prior, submitted=len(rows)-prior, total=count,
                finished=len(rows)==count, pending=state["pending"],
                next_mode=None if len(rows) == count else _mode(spec, len(rows)),
                remaining=[dict(seeds=spec["seeds"][2*i:2*i+2], mode=_mode(spec, i))
                           for i in range(len(rows), count)],
                recipe_sha256=spec["recipe_sha256"], queue_sha256=_digest(state),
                pairs=rows, elapsed_seconds=perf_counter()-start)


def main():
    try:
        result = run(options(sys.argv[1:]))
    except Exception as error:
        print(json.dumps(dict(passed=False, error=type(error).__name__, message=str(error))), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
