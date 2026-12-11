"""Compare synchronous full-batch updates across CPU, MPS and CUDA ranks."""
import argparse
from collections import Counter
from datetime import timedelta
import errno
from hashlib import sha256
from io import BytesIO
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic


WORKLOADS = {
    "small": dict(width=32, batch=256, train_size=768, valid_size=256),
    "large": dict(width=256, batch=2048, train_size=8192, valid_size=1024),
}
LR = 0.03
VALIDATION_TOLERANCE = 1e-4


def training_implementation(args, use_native):
    """Resolve the measured implementation before starting any training clocks."""
    benchmark = sha256(Path(__file__).read_bytes()).hexdigest()
    if use_native and args.trainer_file:
        raise ValueError("--trainer-file requires multiple ranks or --single-engine hybrid")
    if use_native:
        return None, dict(benchmark=benchmark, trainer=None)
    if args.trainer_file:
        spec = importlib.util.spec_from_file_location("forest_p._hybrid_variant", args.trainer_file)
        if spec is None or spec.loader is None:
            raise ValueError("--trainer-file must be an importable Python source file")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module("forest_p.hybrid")
    trainer = sha256(Path(module.__file__).read_bytes()).hexdigest()
    return module.HybridTrainer, dict(benchmark=benchmark, trainer=trainer)


def check_sources(store, rank, world, fingerprints):
    store.set(f"source-{rank}", json.dumps(fingerprints).encode())
    if rank == 0:
        agree = all(json.loads(store.get(f"source-{r}")) == fingerprints for r in range(world))
        store.set("sources-match", b"1" if agree else b"0")
    if store.get("sources-match") != b"1":
        raise RuntimeError("Ranks loaded different benchmark or trainer source")


def tensor_digest(named_tensors):
    import ctypes

    h = sha256()
    for name, tensor in named_tensors:
        t = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":")).encode()
        h.update(struct.pack("<I", len(header)))
        h.update(header)
        h.update(ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()))
    return h.hexdigest()


def make_fixture(workload, seed, steps):
    import torch
    from benchmarks.classification import dataset, ResidualMLP

    cfg = WORKLOADS[workload]
    x, y = dataset(seed, train_size=cfg["train_size"], valid_size=cfg["valid_size"])
    torch.manual_seed(seed + 1)
    state = ResidualMLP(cfg["width"]).state_dict()
    rng = torch.Generator().manual_seed(seed + 2)
    indices = torch.randint(cfg["train_size"], (steps, cfg["batch"]), generator=rng)
    return dict(workload=workload, seed=seed, steps=steps, x=x, y=y, state=state, indices=indices)


def load_fixture(fixture_bytes, args):
    import torch

    f = torch.load(BytesIO(fixture_bytes), map_location="cpu", weights_only=True)
    cfg = WORKLOADS[args.workload]
    if (f["workload"], f["seed"], f["steps"]) != (args.workload, args.seed, args.steps):
        raise ValueError("The fixture has a different workload, seed or step count")
    if f["indices"].shape != (args.steps, cfg["batch"]) or f["indices"].min() < 0 or f["indices"].max() >= cfg["train_size"]:
        raise ValueError("Invalid fixture batch indices")
    if f["x"].shape != (cfg["train_size"] + cfg["valid_size"], 16) or f["y"].shape != (len(f["x"]),):
        raise ValueError("Invalid fixture dataset")
    return f


def _save_generated_fixture(args, out):
    import torch

    torch.save(make_fixture(args.workload, args.seed, args.steps), out)


def fixture_bytes(args):
    if args.fixture and not args.make_fixture:
        return args.fixture.read_bytes()
    out = BytesIO()
    _save_generated_fixture(args, out)
    return out.getvalue()


def write_fixture(path, serialize):
    """Publish a complete training fixture only if the destination is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.lstat()
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path)
    with tempfile.TemporaryDirectory(prefix=".forest-p-fixture-", dir=path.parent) as stage:
        temporary = Path(stage) / "fixture.pt"
        with temporary.open("xb") as out:
            serialize(out)
        if os.name == "nt":
            temporary.rename(path)  # Windows rename fails if the destination exists.
        else:
            os.link(temporary, path)


def sync(device):
    from benchmarks.devices import sync as synchronize

    synchronize(device)


def publish(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, result, overwrite=False, indent=2)


def comparison(run, filename):
    base = json.loads(filename.read_bytes())
    if any(base[k] != run[k] for k in ("fixture_identity", "workload", "steps", "batch", "optimizer", "samples", "precision")):
        raise ValueError("The reference must have the same model, data, global sample order and training settings")
    speedup = base["training_seconds"] / run["training_seconds"]
    gap = run["validation"]["loss"] - base["validation"]["loss"]
    return dict(reference_devices=base["devices"], reference_schedule=base["schedule"],
                reference_seconds=base["training_seconds"], speedup=speedup,
                device_count_ratio=len(run["devices"])/len(base["devices"]),
                strong_scaling_efficiency=speedup*len(base["devices"])/len(run["devices"]),
                validation_loss_difference=gap, validation_loss_tolerance=VALIDATION_TOLERANCE,
                validation_quality_passed=abs(gap)<=VALIDATION_TOLERANCE,
                validation_accuracy_difference=run["validation"]["accuracy"]-base["validation"]["accuracy"])


def worker(args):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from forest_p import select_device
    from benchmarks.classification import evaluate, ResidualMLP

    rank = args.rank
    world = len(args.devices)
    device = select_device(args.devices[rank])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    torch.set_num_threads(args.cpu_threads)
    store = None
    use_native = world == 1 and args.single_engine == "native"
    trainer_class, source = training_implementation(args, use_native)
    if args.store_prefix:
        shared = dist.TCPStore(args.master_addr, args.master_port, world_size=None, is_master=False,
                               timeout=timedelta(seconds=args.timeout), wait_for_workers=False, use_libuv=False)
        store = dist.PrefixStore(args.store_prefix, shared)
    elif not use_native:
        store = dist.TCPStore(args.master_addr, args.master_port, world, rank == 0,
                              timedelta(seconds=args.timeout), use_libuv=False)
    if store is not None:
        check_sources(store, rank, world, source)
    if rank == 0:
        encoded = fixture_bytes(args)
        if store is not None:
            store.set("fixture", encoded)
    else:
        encoded = store.get("fixture")
    f = load_fixture(encoded, args)
    cfg = WORKLOADS[args.workload]
    samples = cfg["batch"] * args.steps
    identity = dict(data=tensor_digest([("x", f["x"]), ("y", f["y"])]),
                    initial_weights=tensor_digest(f["state"].items()),
                    global_sample_order=tensor_digest([("indices", f["indices"])]))
    model = ResidualMLP(cfg["width"])
    model.load_state_dict(f["state"])
    model.enabled = True
    model = model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, foreach=False)
    trainer = None
    if not use_native:
        trainer = trainer_class(model, optimizer, store, rank=rank, world_size=world, device=device,
                                prefix="training", dynamic=args.schedule == "dynamic")
    history = []
    local_visits = []
    # A startup handshake puts fixture I/O, model initialization and hashing outside the timing window.
    sync(device)
    if store is not None:
        store.set(f"ready-{rank}", b"1")
        if rank == 0:
            store.wait([f"ready-{r}" for r in range(world)])
    start = time.perf_counter()
    if store is not None:
        if rank == 0:
            store.set("start", b"1")
        else:
            store.get("start")
    for index, batch_ids in enumerate(f["indices"]):
        def compute(start, stop):
            local_visits.append((index, start, stop))
            ids = batch_ids[start:stop]
            x = f["x"][ids].to(device)
            y = f["y"][ids].to(device)
            return F.cross_entropy(model(x), y)

        if use_native:
            optimizer.zero_grad(set_to_none=True)
            loss = compute(0, len(batch_ids))
            loss.backward()
            optimizer.step()
        else:
            step = trainer.step(len(batch_ids), compute)
            if rank == 0:
                history.append(step)
    sync(device)
    if store is not None:
        store.set(f"finished-{rank}", b"1")
        if rank == 0:
            store.wait([f"finished-{r}" for r in range(world)])
    elapsed = time.perf_counter() - start
    details = dict(rank=rank, device=str(device), cpu_threads=torch.get_num_threads(), torch=str(torch.__version__),
                   actual_sample_count=sum(stop-start for _, start, stop in local_visits),
                   assigned_ranges=local_visits, fixture_identity=identity, source_sha256=source)
    if device.type == "cuda":
        details["gpu"] = torch.cuda.get_device_name(device)
    if store is not None:
        store.set(f"details-{rank}", json.dumps(details).encode())
    if rank != 0:
        # The master only destroys the store after reading every rank's record.
        return
    workers = ([json.loads(store.get(f"details-{r}")) for r in range(world)] if store is not None else [details])
    if args.store_prefix:
        for key in ("fixture", "sources-match", "start"):
            store.delete_key(key)
        for r in range(world):
            for name in ("source", "ready", "finished", "details"):
                store.delete_key(f"{name}-{r}")
    by_step = [[] for _ in range(args.steps)]
    for r, worker_report in enumerate(workers):
        if worker_report["fixture_identity"] != identity or worker_report["source_sha256"] != source:
            raise ValueError("A rank consumed a different fixture or source")
        for j, begin, end in worker_report.pop("assigned_ranges"):
            if end > begin:
                by_step[j].append((r, begin, end))
    for j, parts in enumerate(by_step):
        cursor = 0
        lengths = [0]*world
        for r, begin, end in sorted(parts, key=lambda x:x[1]):
            if begin != cursor or end <= begin or end > cfg["batch"]:
                raise ValueError(f"Invalid global batch partition at update {j}")
            lengths[r] += end-begin
            cursor = end
        if cursor != cfg["batch"] or history and list(history[j]["allocations"]) != lengths:
            raise ValueError(f"Incomplete global batch at update {j}")
    if sum(r["actual_sample_count"] for r in workers) != samples:
        raise ValueError("Global sample count mismatch")
    model = model.cpu().eval()
    model.enabled = False
    heldout = evaluate(model, f["x"][cfg["train_size"]:], f["y"][cfg["train_size"]:])
    if not math.isfinite(heldout["loss"]):
        raise ValueError("Non-finite CPU validation loss")
    distinct = Counter(tuple(s["allocations"]) for s in history)
    changes = sum(a["allocations"] != b["allocations"] for a, b in zip(history, history[1:]))
    for i, wr in enumerate(workers):
        wr["compute_seconds"] = sum(s["times_s"][i] for s in history) if history else elapsed
    result = dict(workload=args.workload, seed=args.seed, devices=args.devices, steps=args.steps, batch=cfg["batch"],
                  samples=samples, width=cfg["width"], precision="float32", optimizer=dict(name="SGD",lr=LR,momentum=0.9),
                  schedule="native" if use_native else args.schedule, workers=workers, training_seconds=elapsed,
                  samples_per_second=samples/elapsed, fixture_identity=identity, validation_path="CPU native",
                  validation=heldout, final_weights_sha256=tensor_digest(model.state_dict().items()),
                  allocation_changes=changes, allocations=[dict(samples=k,steps=v) for k,v in distinct.items()],
                  history=history, single_device_asynchronous_window=use_native, source_sha256=source,
                  validation_loss_tolerance=VALIDATION_TOLERANCE)
    if args.reference:
        result["comparison"] = comparison(result,args.reference)
    publish(args.output, result)
    print(json.dumps({k:result[k] for k in ("devices","schedule","training_seconds","samples_per_second","validation","allocation_changes")}),flush=True)


def launch(args):
    processes = []
    try:
        for rank in args.local_ranks:
            processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                                               "--rank", str(rank)]))
        while processes:
            for child in processes[:]:
                rc = child.poll()
                if rc is not None:
                    processes.remove(child)
                    if rc:
                        raise SystemExit(rc)
            if processes:
                time.sleep(.1)
    finally:
        for child in processes:
            if child.poll() is None:
                child.terminate()
        for child in processes:
            child.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master-addr", default="127.0.0.1")
    p.add_argument("--master-port", type=int, default=29721)
    p.add_argument("--store-prefix", help="Use a fresh trial namespace in an existing TCPStore server.")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--devices", default="cpu")
    p.add_argument("--local-ranks", default="0")
    p.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    p.add_argument("--cpu-threads",type=int,default=4)
    p.add_argument("--workload",choices=WORKLOADS,default="small")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--schedule",choices=("fixed","dynamic"),default="dynamic")
    p.add_argument("--single-engine",choices=("native","hybrid"),default="native")
    p.add_argument("--fixture",type=Path)
    p.add_argument("--make-fixture",action="store_true")
    p.add_argument("--reference",type=Path)
    p.add_argument("--trainer-file",type=Path,help="Benchmark an explicit local implementation of forest_p.hybrid.")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    args.devices=args.devices.split(",")
    try:
        args.local_ranks=list(map(int,args.local_ranks.split(",")))
    except ValueError:
        p.error("--local-ranks requires comma-separated integers")
    if min(args.steps,args.timeout,args.cpu_threads)<1 or not 0<args.master_port<65536:
        p.error("Steps, timeouts and CPU threads must be positive and port must be in 1..65535")
    if any(r<0 or r>=len(args.devices) for r in args.local_ranks) or len(set(args.local_ranks))!=len(args.local_ranks):
        p.error("--local-ranks must contain unique ranks from the global device list")
    if len(args.devices)>WORKLOADS[args.workload]["batch"]:
        p.error("Each rank needs at least one sample")
    if args.make_fixture:
        if not args.fixture:
            p.error("--make-fixture requires --fixture PATH")
        write_fixture(args.fixture, lambda out: _save_generated_fixture(args, out))
    elif args.output is None:
        p.error("--output is required for training")
    elif args.rank is None:
        launch(args)
    else:
        worker(args)


if __name__=="__main__":
    main()
