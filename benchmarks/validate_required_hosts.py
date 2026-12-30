"""Local three-process Qwen2-LoRA restart with an optional lower-numbered helper."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_installation import check_installation
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_link_state import _content
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_cli import _digest
from benchmarks.validate_qwen_recovery import snapshot

ALL = (4, 7, 1)
PAIR = ALL[:2]
PHASES = ("full", "compact", "absent", "failure", "same", "shrink", "rollback", "repeat")
WORK = "required-first-qwen2-lora-v1"
LIMIT = .0002


def _worker(ctx, folder, phase, script, digest):
    import torch
    from forest_p._cli_training import _recipe
    from forest_p.training import Checkpoints
    from benchmarks.qwen_cluster import _Measured

    torch.set_num_threads(1)
    compact = phase != "full"
    resume = phase in ("same", "shrink", "rollback", "repeat")
    spec = Checkpoints(folder, WORK, resume=resume, allow_shrink=phase in ("shrink", "rollback"),
                       omit_frozen=compact)
    with _recipe(script) as (recipe, actual):
        _require(actual == digest, "Starter changed")
        job = recipe.make_job()

        class Interrupted(type(job.batch)):
            def __call__(self, step, start, stop, device):
                if ctx.rank == 2 and step == 3:
                    if multiprocessing.parent_process() is None:
                        raise RuntimeError("Only a spawned helper may exit")
                    (folder / "helper-exited").touch(exist_ok=False)
                    os._exit(79)
                return super().__call__(step, start, stop, device)

        measured = _Measured(ctx)
        active = replace(job, frozen_base=compact, checkpoints=spec)
        if phase == "failure":
            from dataclasses import fields
            batch = Interrupted(**{f.name: getattr(job.batch, f.name) for f in fields(job.batch) if f.init})
            active = replace(active, batch=batch)
        result = active.run(measured)
        if ctx.rank:
            row = dict(values=dict(measured.meter.bytes), seconds=dict(measured.meter.seconds))
        else:
            r = result.report
            row = dict(devices=r["devices"], counts=[h["valid_tokens"] for h in r["history"]],
                       losses=[h["loss"] for h in r["history"]], partitions=[h["allocations"] for h in r["history"]],
                       valid_tokens=r["valid_tokens"], cursor=r["resumed_from_step"], updates=r["optimizer_steps"],
                       retired=r.get("retired_samples_by_rank", []), checkpoints=r["checkpoint_summary"],
                       validation=result.validation, check=recipe.compare(result, job), frozen=r.get("frozen_base"))
        write_json_atomic(folder / f"{phase}-{ctx.rank}.json", row, overwrite=False)


def _launch(root, phase, device, digest):
    import torch
    from forest_p import elastic
    from forest_p.cluster import AutoDevices

    nodes = PAIR if phase in ("absent", "shrink", "rollback", "repeat") else ALL
    folder = root / ("rollback" if phase == "repeat" else phase)
    if phase in ("same", "shrink", "rollback"):
        shutil.copytree(root / "failure", folder)
        if phase == "rollback":
            # Damage only a disposable private copy. Keep the source immutable.
            snapshot(folder, 3)[0].write_bytes(b"incomplete")
    elif phase != "repeat":
        folder.mkdir()
    store = torch.distributed.FileStore(str(root / f"store-{phase}"), -1)
    fixed = tuple(device if i == 4 else "cpu" for i in range(8))
    policy = AutoDevices(None, steps=4, workload=WORK, fixed_devices=fixed, root_node=4)

    def launch(node):
        try:
            result = elastic.launch(_worker, store=store, prefix=phase, host=f"logical-{node}", node_rank=node,
                                    required=PAIR, optional=(1,), required_first=True, store_node_rank=7,
                                    optional_wait_seconds=3. if nodes == ALL else .1, timeout_seconds=120,
                                    device_selection=policy, args=(folder, phase, root / "job.py", digest))
        except RuntimeError as exc:
            if phase != "failure" or "device worker on node 2 exited unexpectedly" not in str(exc):
                raise
            return
        admission, group = result
        _require(phase != "failure" and admission.nodes == nodes and group.world_size == len(nodes)
                 and tuple(r.host for r in group.ranks) == tuple(f"logical-{n}" for n in nodes), "Wrong group")

    start = perf_counter()
    with ThreadPoolExecutor(len(nodes)) as pool:
        list(pool.map(launch, nodes))
    elapsed = perf_counter() - start
    del store
    if phase == "failure":
        _require((folder / "helper-exited").is_file() and len(list(folder.rglob("*.pt"))) == 3, "Missing fault")
        return dict(helper_exit=True, elapsed=elapsed, prefix=[snapshot(folder, i)[1] for i in (1, 2, 3)])
    row = _load(folder / f"{phase}-0.json")
    row.update(elapsed=elapsed, nodes=list(nodes),
               helpers=[_load(folder / f"{phase}-{rank}.json") for rank in range(1, len(nodes))])
    path, row["checkpoint_sha256"] = snapshot(folder, 4)
    row["bytes"] = path.stat().st_size
    state = torch.load(path, map_location="cpu", weights_only=True)
    row["rng"] = [_digest(_content(torch, r)) for r in state["rng"]]
    if phase != "full":
        _require(state["base_fingerprint"] == row["frozen"]["fingerprint"]
                 and state["config"]["omit_frozen"] and len(state["model"]) == 4, "Invalid compact state")
    return row


def verify(data, wheel=None):
    _require(data["protocol"] == "required-first-v1" and data["passed"] is True and
             data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}), "Invalid receipt")
    _hash(data["wheel_sha256"], "wheel")
    _hash(data["recipe_sha256"], "recipe")
    if wheel is not None:
        _require(sha256(wheel.read_bytes()).hexdigest() == data["wheel_sha256"], "Different wheel")
    source = (ROOT / "python/forest_p/_hf_starter.py").read_bytes()
    _require(sha256(source.replace(b'MODEL = "bert"', b'MODEL = "qwen2-lora"', 1)).hexdigest()
             == data["recipe_sha256"], "Different recipe")
    root = data["device"]
    rows = data["phases"]
    _require(set(rows) == set(PHASES) and root in ("cpu", "mps", "cuda:0"), "Wrong phase set")
    gaps = []
    for name, row in rows.items():
        _number(row["elapsed"], "elapsed", positive=True)
        if name == "failure":
            _require(row["helper_exit"] is True and len(set(row["prefix"])) == 3, "Missing interruption")
            for digest in row["prefix"]:
                _hash(digest, "prefix")
            continue
        _hash(row["checkpoint_sha256"], "state")
        _number(row["bytes"], "bytes", positive=True)
        cursor = dict(same=3, shrink=3, rollback=2, repeat=4).get(name, 0)
        width = 3 if name in ("full", "compact", "same") else 2
        prior = 2 if name in ("rollback", "repeat") else 3 if name == "shrink" else 0
        expected = [[2, 2, 1], [1, 2, 2], [2, 1, 2], [2, 2, 1]]
        if width == 2:
            expected[prior:] = [[3, 2] if i % 2 == 0 else [2, 3] for i in range(prior, 4)]
        _require(row["nodes"] == list(ALL[:width]) and row["devices"] == [root]+["cpu"]*(width-1)
                 and row["partitions"] == expected and row["cursor"] == cursor
                 and row["retired"] == ([sum(r[2] for r in expected[:prior])] if prior else [])
                 and row["check"]["quality_ok"] is True and row["updates"] == 3
                 and row["counts"] == [16, 0, 35, 11] and row["valid_tokens"] == 62
                 and row["check"]["steps"] == len(row["losses"]) == 4
                 and row["check"]["optimizer_steps"] == 3 and row["check"]["normalization"] == "tokens",
                 "Training semantics differ")
        _require(row["checkpoints"] == dict(interval=1, commits=4-cursor,
                                           skipped={"integrity": 1} if name == "rollback" else {}), "Wrong fallback")
        _require(len(row["rng"]) == width and len(row["helpers"]) == width-1
                 and row["rng"] == rows["compact"]["rng"][:width], "Worker count or RNG mismatch")
        for digest in row["rng"]:
            _hash(digest, "rank RNG")
        if name != "full":
            _hash(row["frozen"]["fingerprint"], "base")
            _require(row["frozen"] == rows["compact"]["frozen"] and row["frozen"]["omitted_bytes"] == 45696
                     and row["frozen"]["raw_state_bytes"] == 3600,
                     "Wrong frozen state")
        else:
            _require(row["frozen"] is None, "Expected ordinary full-state synchronization")
        for key in ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference"):
            _number(row["check"][key], "reference")
            gaps.append(row["check"][key])
        _number(row["validation"], "validation", positive=True)
        gaps.append(abs(row["validation"]-rows["full"]["validation"]))
        for i, (value, ref) in enumerate(zip(row["losses"], rows["full"]["losses"], strict=True)):
            if i == 1:
                _require(value is ref is None, "Masked loss")
            else:
                _number(value, "loss", positive=True)
                gaps.append(abs(value-ref))
        for helper in row["helpers"]:
            if name == "repeat":
                _require(not helper["values"] and not helper["seconds"], "Completed run transmitted an update")
            for key in ("gradient_upload", "weights_download"):
                if name != "repeat":
                    _number(helper["values"][key], key, positive=True)
                    _number(helper["seconds"][key], key)
    _require(rows["repeat"]["checkpoint_sha256"] == rows["rollback"]["checkpoint_sha256"]
             and rows["repeat"]["rng"] == rows["rollback"]["rng"]
             and rows["same"]["rng"] == rows["compact"]["rng"] and max(gaps) <= LIMIT, "State mismatch")
    def totals(name):
        r = rows[name]
        return dict(checkpoint=r["bytes"], **{k: sum(h["values"][k] for h in r["helpers"])
                                               for k in ("gradient_upload", "weights_download")})
    return dict(device=root, max_gap=max(gaps), full=totals("full"), compact=totals("compact"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda:0"), default="cpu")
    parser.add_argument("--wheel", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", type=Path)
    modes.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(verify(_load(args.check), args.wheel)))
        return
    if not args.wheel or args.output.exists():
        parser.error("Supply --wheel and a fresh --output")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    installed = check_installation(args.wheel, skip_replay=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run([sys.executable, "-IB", "-m", "forest_p", "init", "job.py", "--template", "qwen2-lora"],
                       cwd=root, check=True, stdout=subprocess.DEVNULL)
        digest = sha256((root / "job.py").read_bytes()).hexdigest()
        data = dict(protocol="required-first-v1", device=args.device, recipe_sha256=digest,
                    version=installed["version"], wheel_sha256=installed["wheel"]["sha256"], phases={})
        try:
            for phase in PHASES:
                data["phases"][phase] = _launch(root, phase, args.device, digest)
                print(phase, "done", file=sys.stderr, flush=True)
            data["passed"] = True
            data["sha256"] = _digest(data)
            summary = verify(data)
        except Exception as exc:
            data.update(passed=False, error=type(exc).__name__)
            data.pop("sha256", None)
            raise
        finally:
            write_json_atomic(args.output, data, indent=2, overwrite=False)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
