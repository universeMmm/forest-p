"""Run an installed-wheel study of two finite plans sharing six initial steps.

All jobs start in fresh processes. Each experimental cell has seven held-out
seeds and seven placements per seed. Check the saved observations separately
with check_finite_switch.py. Only the measurement needs PyTorch and MPS.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from benchmarks import validate_finite_plan as original
from benchmarks.report import write_json_atomic
from examples import variable_decoder as decoder

PROTOCOL = "finite-switch-v1"
WORKLOAD = "finite-common-prefix-sgd-v1-with-cpu-reference"
# Both plans have exactly the same ordinal schedule, even for the probes.
PATTERN = (0,) * 6 + (1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1)
WIDTHS = {"short": (8, 16, 12), "long": (8, 256, 192)}
CELLS = ("short-4", "long-4", "long-2", "short-2")
BATCH_SIZE = 32
ARMS = ("cpu", "torch-cpu", "zero", "interval", "probe", "torch-mps", "mps")
CONTROL = ((56101, "cpu"), (56101, "mps"), (56102, "mps"), (56102, "cpu"))
SEEDS = tuple(range(56201, 56208))
RESTART_SEED = 56301


def settings(cell):
    shape, threads = cell.split("-")
    return tuple(WIDTHS[shape][i] for i in PATTERN), int(threads)


def order(index, cell):
    return [ARMS[(i+index+CELLS.index(cell)) % len(ARMS)] for i in (0, 1, 6, 2, 5, 3, 4)]


def groups(index):
    return [CELLS[(index+i) % len(CELLS)] for i in (0, 1, 3, 2)]


def file_digest(p):
    return sha256(p.read_bytes()).hexdigest()


def digest(d):
    return sha256(json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def tree(p):
    return digest({f.relative_to(p).as_posix(): file_digest(f) for f in p.rglob("*") if f.is_file()})


def protocol():
    paths = (Path(__file__), Path(original.__file__), Path(decoder.__file__),
             ROOT / "benchmarks/report.py", ROOT / "examples/finite_decoder.py")
    return dict(protocol=PROTOCOL, workload_sha256=digest(WORKLOAD), sources={p.name: file_digest(p) for p in paths},
                seeds=list(SEEDS), batch_size=BATCH_SIZE, steps=len(PATTERN),
                lengths={c: list(settings(c)[0]) for c in CELLS}, tolerance=original.TOLERANCE)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def job(cell, seed):
    lengths, _ = settings(cell)
    model = decoder.make_job(steps=len(lengths), lengths=lengths, batch_size=BATCH_SIZE)
    return replace(model, seed=seed, step_classes=lengths)


def verify(job, result):
    return decoder.compare(result, job)


def decision(info):
    return dict(source=info["source"], key=info.get("history_key"),
                history=info.get("history", {}).get("reason"), write=info.get("history_write"),
                schedule=info["plan"].get("step_cycle"), controls=info["plan"].get("local_fallback"),
                probes=info["plan"]["completed_candidates"], seconds=info.get("calibration_seconds", 0.))


def child(config):
    import forest_p
    import torch

    require(Path(forest_p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "Use a wheel installed in this environment")
    cell, arm, seed = (config[k] for k in ("cell", "arm", "seed"))
    threads = settings(cell)[1]
    require(torch.get_num_threads() == threads and torch.backends.mps.is_available(),
            "The selected CPU thread budget and MPS must be available")
    versions = dict(torch=str(torch.__version__), engine=metadata.version("forest-p"))
    model = job(cell, seed)
    common = dict(cell=cell, arm=arm, seed=seed, threads=threads, versions=versions)
    options = dict(probe_budget_seconds=0.)
    if arm in ("cpu", "mps"):
        options["device"] = arm
    if arm == "probe":
        options = dict(max_probe_fraction=None)
    if config.get("history"):
        options["history_dir"] = Path(config["history"])
    if arm in ("inspect", "interval"):
        options["local_fallback"] = "interval"
    if arm == "inspect":
        info = model.local(WORKLOAD, **options).preview()
        require(info["preview"], "Expected a read-only preview")
        return dict(common, decision=decision(info))
    if arm == "begin":
        model = replace(model, steps=6)
        options.update(device="cpu" if cell.startswith("short") else "mps",
                       checkpoint_dir=Path(config["checkpoint"]), checkpoint_interval=6)
    if arm in ("resume", "reject"):
        options.update(resume=True, checkpoint_dir=Path(config["checkpoint"]), checkpoint_interval=6)
    if arm == "reject":
        plan = model.local(WORKLOAD, **options)
        denied = []
        for callback in (plan.preview, plan.run):
            try:
                callback()
            except ValueError as error:
                if "configuration differs" not in str(error):
                    raise
                denied.append(callback.__name__)
            else:
                raise ValueError("A checkpoint for a different suffix was accepted")
        return dict(common, denied=denied)
    hint = None
    if arm.startswith("torch-"):
        result = original._raw(model, arm.split("-")[1])
        start = perf_counter()
        check = verify(model, result)
        check_seconds = perf_counter() - start
        info = dict(source="torch", probes=0, seconds=0., key=None, write=None, history=None,
                    controls=None, schedule=None)
    else:
        plan = model.local(WORKLOAD, **options)
        if arm == "resume":
            preview = plan.preview()
            hint = dict(cursor=preview["checkpoint_cursor_hint"], remaining=preview["remaining_hint"])
        result = plan.run(check=verify)
        check = result.report["check"]
        check_seconds = result.report["check_seconds"]
        info = decision(result.selection)
    report = result.report
    return dict(common, decision=info, check_seconds=check_seconds, check=check, device=report["devices"][0],
                resumed=report.get("resumed_from_step", 0), hint=hint, validation=result.validation,
                losses=[r["loss"] for r in report["history"]],
                counts=[r["valid_tokens"] for r in report["history"]])


def launch(cell, arm, seed, *, history=None, checkpoint=None):
    threads = str(settings(cell)[1])
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, HF_HUB_OFFLINE="1")
    config = dict(cell=cell, arm=arm, seed=seed,
                  history=str(history) if history else None, checkpoint=str(checkpoint) if checkpoint else None)
    command = [sys.executable, "-IB", str(Path(__file__).resolve()), "--child"]
    payload = json.dumps(config).encode()
    start = perf_counter()
    p = subprocess.run(command, input=payload, env=env, capture_output=True, timeout=300)
    elapsed = perf_counter()-start
    if p.returncode:
        raise RuntimeError(f"{cell}/{arm}/{seed}: {p.stderr.decode(errors='replace')[-1000:]}")
    row = dict(json.loads(p.stdout), seconds=elapsed)
    require(row["cell"] == cell and row["arm"] == arm and row["seed"] == seed, "Unexpected subprocess")
    if "device" in row:
        print(cell, arm, seed, row["device"], round(elapsed, 3), file=sys.stderr, flush=True)
    return row


def inspect(history):
    previous = tree(history)
    previews = {cell: launch(cell, "inspect", SEEDS[0], history=history) for cell in CELLS}
    return dict(before=previous, after=tree(history), previews=previews)


def recovery(folder, cell):
    checkpoint = folder / cell
    other = ("short" if cell.startswith("long") else "long") + cell[-2:]
    begin = launch(cell, "begin", RESTART_SEED, checkpoint=checkpoint)
    before = tree(checkpoint)
    reject = launch(other, "reject", RESTART_SEED, checkpoint=checkpoint)
    after = tree(checkpoint)
    resume = launch(cell, "resume", RESTART_SEED, checkpoint=checkpoint)
    return dict(begin=begin, before=before, reject=reject, after=after, resume=resume)


def preflight(wheel):
    import forest_p
    import torch

    origin = Path(forest_p.__file__).resolve().parent
    require(origin.is_relative_to(Path(sys.prefix).resolve()) and torch.backends.mps.is_available(),
            "Expected MPS and a non-editable installation inside the environment")
    with ZipFile(wheel) as z:
        files = [n for n in z.namelist() if n.startswith("forest_p/") or n == "forest_p_prepare.py"]
        require(len(files) == 118 and all(len(Path(n).parts) <= 2 and n.endswith(".py") and ".." not in Path(n).parts
                                          and z.read(n) == (origin.parent/n).read_bytes() for n in files),
                "Use the dev54 universal wheel installed in this environment")
    require(metadata.version("forest-p") == "0.5.0.dev54", "Use dev54")
    return dict(engine=metadata.version("forest-p"), torch=str(torch.__version__))


def collect(data, root):
    history = root / "history"
    data["snapshots"].append(inspect(history))
    for cell in CELLS:
        rows = data["controls"][cell] = []
        for seed, arm in CONTROL:
            rows.append(launch(cell, arm, seed, history=history))
        data["snapshots"].append(inspect(history))
    for i, seed in enumerate(SEEDS):
        block = dict(seed=seed, runs={})
        data["blocks"].append(block)
        for cell in groups(i):
            rows = block["runs"][cell] = {}
            for arm in order(i, cell):
                rows[arm] = launch(cell, arm, seed, history=history if arm == "interval" else None)
    data["snapshots"].append(inspect(history))
    for cell in CELLS:
        data["restarts"][cell] = recovery(root, cell)
    require(all(data[k] == v for k, v in protocol().items()), "Inputs changed during measurement")
    data["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--output", type=Path, help="new JSON file for the full recording")
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.child:
        result = child(json.load(sys.stdin))
        print(json.dumps(result, allow_nan=False))
        return
    if args.wheel is None or args.output.exists() or args.output.is_symlink():
        parser.error("Use --wheel and a new --output filename")
    data = dict(protocol(), versions=preflight(args.wheel), wheel_sha256=file_digest(args.wheel),
                complete=False, snapshots=[], controls={}, blocks=[], restarts={})
    try:
        with TemporaryDirectory() as temp:
            collect(data, Path(temp))
    finally:
        data["sha256"] = digest(data)
        write_json_atomic(args.output, data, indent=2, trailing_newline=True, overwrite=False)
    print("Run check_finite_switch.py to validate and score the recording.")


if __name__ == "__main__":
    main()
