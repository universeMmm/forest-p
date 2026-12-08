"""Strong scaling of a fixed FP32 TinyDecoder training job on CPU, MPS and CUDA.

Generate identical inputs and initial weights with --make-fixture --fixture PATH.
Native uses a single device. Hybrid launches the listed local ranks and connects to
an existing loopback TCPStore using --store-prefix, or uses a private FileStore
when all ranks run on one host. --microbatches specifies one local cap per rank.
Wall time includes every optimizer update and final device synchronization.
Cluster uses forest_p.cluster.launch once per host and measures all discovered
CPU and accelerator workers. Only the coordinator reads the shared fixture.
Pass --config PATH to read the shared node and benchmark settings from JSON.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import hybrid_training as common
from benchmarks import tiny_decoder as tiny, train
import torch
from torch.nn import functional as F


_BENCHMARK_CHOICES = {"schedule": ("dynamic", "fixed")}
_BENCHMARK_DEFAULTS = dict(schedule="dynamic", batch=64, steps=8, seed=2101,
                           data=Path(".training/tiny-shakespeare.txt"), fixture=None, output=None)


def make_fixture(args):
    corpus = tiny.Corpus(train.checked_data(args.data.read_bytes()), replace(tiny.TINY, batch=args.batch))
    if len(corpus.alphabet) != 65:
        raise ValueError("Expected the 65-symbol Tiny Shakespeare vocabulary")
    rng = torch.Generator().manual_seed(args.seed + 1)
    rows = []
    for _ in range(args.steps):
        x, y = corpus.batch(rng, "cpu")
        rows.append(torch.cat((x[:, :1], y), dim=1).to(torch.uint8))
    valid = corpus.valid[:2049].unfold(0, 129, 128).to(torch.uint8).contiguous()
    torch.manual_seed(args.seed)
    return dict(seed=args.seed, batch=args.batch, steps=args.steps, corpus_sha256=train.CORPUS_SHA,
                train=torch.stack(rows), valid=valid, weights=tiny.TinyDecoder(65, enabled=True).state_dict())


def fixture(args):
    f = (torch.load(args.fixture, map_location="cpu", weights_only=True)
         if args.fixture else make_fixture(args))
    if ((f["seed"], f["batch"], f["steps"], f["corpus_sha256"]) !=
            (args.seed, args.batch, args.steps, train.CORPUS_SHA)
            or f["train"].shape != (args.steps, args.batch, 129) or f["valid"].shape != (16, 129)
            or any(t.dtype != torch.uint8 or int(t.max()) >= 65 for t in (f["train"], f["valid"]))):
        raise ValueError("Invalid training fixture or different study configuration")
    return f


def byte_stream(t):
    t = t.contiguous()
    return ctypes.string_at(t.data_ptr(), t.numel())


def share_tokens(store, rank, key, source, shape):
    size = math.prod(shape)
    if not rank:
        blob = byte_stream(source)
        for offset in range(0, size, 1024 * 1024):
            store.set(f"{key}/{offset}", blob[offset:offset + 1024 * 1024])
        return source
    blob = bytearray()
    for offset in range(0, size, 1024 * 1024):
        blob.extend(store.get(f"{key}/{offset}"))
    return torch.frombuffer(blob, dtype=torch.uint8).reshape(shape)


class PayloadMeter:
    """Count actual Store gradient uploads and weight downloads per sender, including value framing."""
    gradients = re.compile(r"/(?:rank|host)\d+(?:/\d+)?$")
    weights = re.compile(r"/result(?:/(\d+))?$")

    def __init__(self, store):
        self.store = store
        self.bytes = Counter()
        self.result_key = None
        self.weight_read = None

    def begin_step(self, result_key):
        self.bytes.clear()
        self.result_key = result_key
        self.weight_read = None

    def __getattr__(self, name):
        return getattr(self.store, name)

    def set(self, key, data):
        if self.gradients.search(key):
            self.bytes["gradient_upload"] += len(data)
        return self.store.set(key, data)

    def get(self, key):
        match = self.weights.search(key)
        chunk = (match and match[1] is not None and self.weight_read is not None
                 and self.weight_read["framing"] == "chunked" and key.rsplit("/", 1)[0] == self.result_key)
        if chunk:
            started = time.perf_counter()
        data = self.store.get(key)
        if chunk:
            elapsed = time.perf_counter() - started
            self.weight_read["chunks"].append(dict(index=int(match[1]), value_bytes=len(data), get_seconds=elapsed))
        elif key == self.result_key:
            # _put publishes every chunk before this manifest. Waiting for this key can include model computation.
            if data[:1] == b"C" and len(data) == 9:
                self.weight_read = dict(framing="chunked", manifest_or_inline_bytes=len(data),
                                        expected_chunks=int.from_bytes(data[1:], "little"), chunks=[])
            elif data[:1] == b"I" and len(data) > 5 + int.from_bytes(data[1:5], "little"):
                # The cold allocator may use this result key for a metadata-only inline control message.
                self.weight_read = dict(framing="inline", manifest_or_inline_bytes=len(data), expected_chunks=0, chunks=[])
        if match:
            self.bytes["weights_download"] += len(data)
        return data


def remote_read_coverage(workers, groups, steps):
    """Report coverage independently for each remote process, including shared-memory followers."""
    by_rank = []
    leaders = {group[0] for group in groups} if groups is not None else None
    for worker in workers:
        rank = worker["rank"]
        reader = leaders is None or rank in leaders
        observed, chunked, value_bytes, get_seconds = [], [], 0, 0.
        for step, frame in enumerate(worker["step_weight_reads"], 1):
            if frame is None:
                continue
            chunks = frame["chunks"]
            value_bytes += frame["manifest_or_inline_bytes"] + sum(c["value_bytes"] for c in chunks)
            get_seconds += sum(c["get_seconds"] for c in chunks)
            if frame["framing"] == "inline":
                observed.append(step)
            elif (frame["expected_chunks"] > 0 and len(chunks) == frame["expected_chunks"]
                  and all(c["index"] == j for j,c in enumerate(chunks))):
                observed.append(step)
                chunked.append(step)
        by_rank.append(dict(rank=rank, expected_steps=steps if reader else 0,
                            complete_frame_steps=observed, complete_chunked_steps=chunked,
                            observed_store_value_bytes=value_bytes, observed_chunk_get_seconds=get_seconds))
    return dict(by_rank=by_rank, timing="rank0_trainer_step_seconds spans the coordinator's trainer.step call. "
                "Each receiver times its own published weight-chunk Store.get calls. "
                "Manifest waits, inline retrieval, joining, decoding and applying weights have no chunk-get timing. "
                "Value bytes include framing. CPU and network activity can overlap. Different receivers may read "
                "concurrently, so their times must be interpreted independently.")


def loss_on(model, rows):
    return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].reshape(-1))


def measured_trainer_step(trainer, rank, batch, compute, cap):
    started = time.perf_counter() if rank == 0 else None
    step = trainer.step(batch, compute, microbatch_size=cap)
    if started is not None:
        return dict(step, rank0_trainer_step_seconds=time.perf_counter() - started)
    return step


def native_step(optimizer, compute, total, cap):
    optimizer.zero_grad(set_to_none=True)
    weighted_loss = None
    for first in range(0, total, cap):
        last = min(first + cap, total)
        loss = compute(first, last)
        if last - first != total:
            loss = loss * ((last - first) / total)
        loss.backward()
        value = loss.detach()
        weighted_loss = value if weighted_loss is None else weighted_loss + value
        del loss
    optimizer.step()
    return weighted_loss


def make_store(args):
    import torch.distributed as dist
    timeout = timedelta(seconds=args.timeout)
    if args.file_store:
        server = dist.FileStore(str(args.file_store.resolve()), len(args.devices))
        server.set_timeout(timeout)
    else:
        server = dist.TCPStore(args.master_addr, args.master_port, None, False, timeout, use_libuv=False)
    return dist.PrefixStore(args.store_prefix or "local", server)


def coverage(workers, history, args):
    """Verify callback boundaries against the actual per-step plans, including uneven tails."""
    for j, step in enumerate(history):
        cursor = 0
        for i, worker in enumerate(workers):
            end = cursor + step["allocations"][i]
            cap = args.microbatches[i]
            expected = [[b, min(end, b + cap)] for b in range(cursor, end, cap)]
            if worker["microbatch_ranges"][j] != expected:
                raise ValueError(f"Incorrect rank {i} microbatch ranges at update {j + 1}")
            cursor = end
        if cursor != args.batch:
            raise ValueError("Incomplete or overlapping global batch")


def worker(args, context=None):
    with ExitStack() as cleanup:
        return _run_worker(args, context, cleanup)


def _set_managed_cpu_threads(count):
    if torch.get_num_threads() != count:
        torch.set_num_threads(count)
    return torch.get_num_threads()


def _run_worker(args, context, cleanup):
    from forest_p import hybrid, _torch_ops

    rank = args.rank
    world = len(args.devices)
    device = torch.device(args.devices[rank])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    delegated = getattr(context, "_cpu_thread_budget", None)
    probe = None
    if (delegated is None and getattr(args, "auto_cpu_threads", False) and sys.platform.startswith("linux")
            and device.type == "cpu" and args.mode in ("hybrid", "cluster")):
        probe = getattr(hybrid, "_cpu_capacity", None)
    if probe is None:
        if delegated is None:
            torch.set_num_threads(args.cpu_threads)
    else:
        cleanup.callback(_set_managed_cpu_threads, args.cpu_threads)
        active_budget = probe(args.cpu_threads) or args.cpu_threads
        _set_managed_cpu_threads(active_budget)
    torch.set_float32_matmul_precision("highest")
    sources = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (hybrid, common, tiny, train, _torch_ops)}
    sources["benchmarks.hybrid_decoder_scaling"] = sha256(Path(__file__).read_bytes()).hexdigest()
    if context is not None:
        from forest_p import cluster, _cluster_membership, _weight_link
        for module in (cluster, _cluster_membership, _weight_link):
            sources[module.__name__] = sha256(Path(module.__file__).read_bytes()).hexdigest()
        store = context.store
    else:
        store = make_store(args) if args.mode == "hybrid" else None
    if store is not None:
        common.check_sources(store, rank, world, dict(source=sources, devices=args.devices, seed=args.seed, steps=args.steps,
                                                      batch=args.batch, microbatches=args.microbatches, schedule=args.schedule,
                                                      expected_trainer_sha=args.expected_trainer_sha))
    if args.expected_trainer_sha and sources["forest_p.hybrid"] != args.expected_trainer_sha:
        raise ValueError("Loaded HybridTrainer differs from expected SHA")
    f = fixture(args) if rank == 0 else {}
    rows, valid = f.get("train"), f.get("valid")
    if store is not None:
        rows = share_tokens(store, rank, "train-rows", rows, (args.steps, args.batch, 129))
        valid = share_tokens(store, rank, "valid-rows", valid, (16, 129))
    identity = dict(train=common.tensor_digest([("train", rows)]), valid=common.tensor_digest([("valid", valid)]),
                    corpus=train.CORPUS_SHA)
    rows, valid = rows.long(), valid.long()
    model = tiny.TinyDecoder(65, enabled=True, norm_layout="legacy")
    if not rank:
        model.load_state_dict(f["weights"])
        del f
    model = model.to(device).train()
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != 3_214_080:
        raise ValueError("Unexpected TinyDecoder configuration")
    optimizer = torch.optim.AdamW(model.parameters(), lr=tiny.LR, fused=False, foreach=False) if rank == 0 else None
    meter = PayloadMeter(store) if store is not None else None
    trainer = None
    if context is not None:
        measured = replace(context, store=meter)
        trainer = (measured.trainer(model, optimizer) if args.schedule == "dynamic"
                   else measured.trainer(model, optimizer, dynamic=False))
    elif store is not None:
        trainer = hybrid.HybridTrainer(model, optimizer, meter, rank=rank, world_size=world, device=device,
                                       prefix="train", dynamic=args.schedule == "dynamic")
    if trainer is not None:
        cleanup.callback(trainer.close)
    identity["initial_weights"] = common.tensor_digest(model.state_dict().items())
    cap = args.microbatches[rank]
    ranges, history, losses, store_bytes, weight_reads = [], [], [], [], []
    thread_changes = args.cpu_thread_changes if device.type == "cpu" else {}
    thread_history = [] if probe is not None or delegated is not None else [[1, torch.get_num_threads()]]
    common.sync(device)
    if store is not None:
        store.set(f"ready/{rank}", b"1")
        if rank == 0:
            store.wait([f"ready/{r}" for r in range(world)])
    start = time.perf_counter()
    if store is not None:
        if rank == 0:
            store.set("start", b"1")
        else:
            store.get("start")
    for index, batch in enumerate(rows):
        step_number = index + 1
        if probe is not None:
            available = probe(args.cpu_threads)
            if available is not None:
                active_budget = available
            actual = _set_managed_cpu_threads(active_budget)
            if not thread_history or actual != thread_history[-1][1]:
                thread_history.append([step_number, actual])
        elif step_number in thread_changes:
            torch.set_num_threads(thread_changes[step_number])
            thread_history.append([step_number, torch.get_num_threads()])
        visited = []
        def compute(first, last):
            part = batch[first:last].to(device)
            visited.append([first, first + len(part)])
            return loss_on(model, part)
        if trainer is None:
            losses.append(native_step(optimizer, compute, args.batch, cap))
        else:
            meter.begin_step(f"{trainer.prefix}/{index}/result")
            step = measured_trainer_step(trainer, rank, args.batch, compute, cap)
            if not rank:
                history.append(step)
            store_bytes.append(dict(meter.bytes))
            weight_reads.append(meter.weight_read)
        if delegated is not None:
            actual = torch.get_num_threads()
            if not thread_history or actual != thread_history[-1][1]:
                thread_history.append([step_number, actual])
        ranges.append(visited)
    common.sync(device)
    if store is not None:
        store.set(f"finished/{rank}", b"1")
        if rank == 0:
            store.wait([f"finished/{r}" for r in range(world)])
    elapsed = time.perf_counter() - start
    if trainer is None:
        history = [dict(step=k+1, allocations=[args.batch],loss=float(loss)) for k,loss in enumerate(losses)]
    name = str(device)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        name = getattr(torch.backends.mps, "get_name", lambda: "Apple MPS")()
    backend = _torch_ops.backend_info(device)
    detail = dict(rank=rank, device=str(device), device_name=name, os=platform.system(),
                  backend_implementation=backend["implementation"], extension_loaded=backend.get("extension_loaded"),
                  host_id=sha256(platform.node().encode()).hexdigest(), torch=str(torch.__version__),
                  cpu_threads=torch.get_num_threads(), cpu_thread_history=thread_history,
                  microbatch_size=cap, microbatch_ranges=ranges,
                  samples=sum(b-a for step in ranges for a,b in step), source_sha256=sources,
                  fixture_identity=identity, final_weights_sha256=common.tensor_digest(model.state_dict().items()),
                  groups=trainer._groups if trainer else None, step_store_bytes=store_bytes, step_weight_reads=weight_reads)
    if context is not None:
        detail.update(node_rank=context.node_rank, local_rank=context.local_rank)
    if store is not None:
        store.set(f"worker/{rank}", json.dumps(detail, allow_nan=False))
    if rank:
        return
    workers = [json.loads(store.get(f"worker/{i}")) for i in range(world)] if store is not None else [detail]
    if store is not None:
        for i in range(world):
            for key in (f"ready/{i}", f"finished/{i}",f"worker/{i}",f"source-{i}"):
                store.delete_key(key)
        for key in ("start","sources-match"):
            store.delete_key(key)
        for key, size in (("train-rows",rows.numel()), ("valid-rows",valid.numel())):
            for offset in range(0,size,1024*1024):
                store.delete_key(f"{key}/{offset}")
    for w in workers:
        if (w["source_sha256"] != sources or w["fixture_identity"] != identity
                or w["final_weights_sha256"] != detail["final_weights_sha256"]):
            raise ValueError("Ranks disagree on fixture, source or committed parameters")
    if len(history) != args.steps or any(not math.isfinite(s["loss"]) for s in history):
        raise ValueError("Nonfinite or missing training loss")
    coverage(workers, history, args)
    host_key = "node_rank" if context is not None else "host_id"
    remote = [w for w in workers if w[host_key] != detail[host_key]]
    for j, s in enumerate(history):
        s["remote_store_payload_bytes"] = sum(sum(w["step_store_bytes"][j].values()) for w in remote)
    for i,w in enumerate(workers):
        w["tokens"] = 128*w["samples"]
        w["compute_seconds"] = sum(s["times_s"][i] for s in history) if trainer is not None else None
    if any(float(state["step"]) != args.steps for state in optimizer.state.values()) or len(optimizer.state)!=len(list(model.parameters())):
        raise ValueError("AdamW did not update every parameter exactly once per global step")
    if delegated is not None:
        delegated.use_ceiling()
    elif probe is not None:
        _set_managed_cpu_threads(args.cpu_threads)
    elif thread_changes:
        torch.set_num_threads(args.cpu_threads)
    model = model.cpu().eval()
    for block in model.blocks:
        block.enabled = False
    with torch.no_grad():
        validation = float(loss_on(model, valid))
    if not math.isfinite(validation):
        raise ValueError("Nonfinite fixed validation loss")
    samples = args.steps * args.batch
    result = dict(model="TinyDecoder", parameter_count=parameters, mode=args.mode, schedule=args.schedule if trainer else "native",
                  seed=args.seed, steps=args.steps, batch=args.batch, samples=samples, sequence_length=128,
                  tokens=samples*128, devices=args.devices, microbatches=args.microbatches, cpu_threads=args.cpu_threads,
                  cpu_threads_by_rank=[w["cpu_threads"] for w in workers],
                  precision="float32", norm_layout="legacy", forest_p_operators_enabled_in_training=True,
                  optimizer=dict(name="AdamW",lr=tiny.LR,fused=False,foreach=False,steps=args.steps),
                  training_seconds=elapsed,samples_per_second=samples/elapsed,tokens_per_second=128*samples/elapsed,
                  fixture_identity=identity, source_sha256=sources, final_weights_sha256=detail["final_weights_sha256"],
                  workers=workers, history=history, validation=dict(loss=validation,tokens=2048,device="cpu",
                                                                    cpu_threads=torch.get_num_threads(),operators="native"),
                  timing="All training updates and last synchronization, excluding initialization, audit hashes and validation.",
                  payload_metric="Remote ranks' observed Store gradient upload and weight download value bytes, including value framing.")
    if trainer is not None:
        result["remote_weight_read_coverage"] = remote_read_coverage(remote, trainer._groups, args.steps)
    common.publish(args.output, result)
    print(json.dumps({k:result[k] for k in ("devices","seed","steps","tokens_per_second","validation")}), flush=True)


def cluster_worker(context, args):
    args.rank = context.rank
    args.devices = [r.device for r in context.devices]
    if args.microbatches is None:
        caps = {"cpu": 8, "mps": 16, "cuda": 32}
        args.microbatches = [caps[torch.device(d).type] for d in args.devices]
    elif len(args.microbatches) == 1:
        args.microbatches *= context.world_size
    if len(args.microbatches) != context.world_size:
        raise ValueError("Provide one microbatch cap or one per discovered device")
    worker(args, context)


def launch(args):
    if args.mode == "native":
        args.rank = 0
        worker(args)
        return
    with tempfile.TemporaryDirectory(prefix="forest-p-decoder-") as tmp:
        extra = [] if args.store_prefix else ["--file-store",str(Path(tmp)/"store")]
        children = []
        try:
            for rank in args.local_ranks:
                children.append(subprocess.Popen([sys.executable,__file__,*sys.argv[1:],*extra,"--rank",str(rank)]))
            while True:
                results = [c.poll() for c in children]
                if any(rc not in (0,None) for rc in results):
                    raise RuntimeError(f"A local decoder worker failed: {results}")
                if all(rc == 0 for rc in results):
                    break
                time.sleep(.1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def _benchmark_config(settings):
    unknown = settings.keys() - _BENCHMARK_DEFAULTS
    if unknown:
        raise ValueError(f"Unknown benchmark config fields: {', '.join(sorted(unknown))}")
    values = {}
    for name, value in settings.items():
        if name in ("data", "fixture", "output"):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"benchmark.{name} must be a nonempty path string")
            value = Path(value)
        elif name in ("batch", "steps", "seed"):
            if type(value) is not int or (name != "seed" and value < 1):
                requirement = "an integer" if name == "seed" else "a positive integer"
                raise ValueError(f"benchmark.{name} must be {requirement}")
        elif not isinstance(value, str) or value not in _BENCHMARK_CHOICES[name]:
            raise ValueError(f"benchmark.{name} must be one of: {', '.join(_BENCHMARK_CHOICES[name])}")
        values[name] = value
    return values


def _parse_args(parser):
    cli = vars(parser.parse_args())
    defaults = dict(_BENCHMARK_DEFAULTS, mode="native", num_nodes=1, node_rank=0,
                    master_addr="127.0.0.1", master_port=None, store_prefix=None, timeout=360)
    if cli["config"] is not None:
        from forest_p.cluster import load_cluster_config

        if cli.get("mode", "cluster") != "cluster":
            parser.error("--config requires cluster mode")
        conflicts = cli.keys() & {"num_nodes", "master_addr", "master_port"}
        if conflicts:
            flags = ", ".join("--" + name.replace("_", "-") for name in sorted(conflicts))
            parser.error(f"Set cluster topology in --config instead of using {flags}")
        try:
            config = load_cluster_config(cli["config"])
            topology = config.launch_kwargs(node_rank=cli.get("node_rank"))
            defaults.update(_benchmark_config(config.benchmark))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        defaults.update(mode="cluster", store_prefix=topology.pop("prefix"),
                        timeout=topology.pop("timeout_seconds"), **topology)
    return argparse.Namespace(**(defaults | cli))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    unset = argparse.SUPPRESS
    p.add_argument("--config", type=Path, help="Read cluster topology and benchmark settings from JSON.")
    p.add_argument("--mode",choices=("native","hybrid","cluster"), default=unset)
    p.add_argument("--schedule",choices=_BENCHMARK_CHOICES["schedule"],default=unset)
    p.add_argument("--devices",help="Devices for native or manually launched hybrid mode.")
    p.add_argument("--microbatches",help="Caps in global rank order. Cluster also accepts one shared cap and defaults to CPU 8, MPS 16, CUDA 32.")
    p.add_argument("--batch",type=int,default=unset)
    p.add_argument("--steps",type=int,default=unset)
    p.add_argument("--seed",type=int,default=unset)
    p.add_argument("--data",type=Path,default=unset)
    p.add_argument("--fixture",type=Path,default=unset)
    p.add_argument("--make-fixture",action="store_true")
    p.add_argument("--output",type=Path,default=unset)
    p.add_argument("--cpu-threads", type=int,
                   help="Exact PyTorch intra-op threads per worker on this host. By default use four, capped by "
                        "available CPUs in Linux hybrid and cluster CPU workers without a thread-change schedule.")
    p.add_argument("--cpu-thread-change", action="append", default=[], metavar="STEP=THREADS",
                   help="Change intra-op threads on this host's CPU workers before a training step. Repeat for more changes.")
    p.add_argument("--local-ranks",help="Comma-separated ranks on this host; defaults to all.")
    p.add_argument("--store-prefix",default=unset,help="Fresh job namespace, shared by all hosts.")
    p.add_argument("--num-nodes",type=int,default=unset,help="Number of participating hosts in cluster mode.")
    p.add_argument("--node-rank",type=int,default=unset,help="Index of this host in cluster mode.")
    p.add_argument("--master-addr",default=unset)
    p.add_argument("--master-port",type=int,default=unset)
    p.add_argument("--timeout",type=int,default=unset)
    p.add_argument("--expected-trainer-sha")
    p.add_argument("--file-store",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--rank",type=int,help=argparse.SUPPRESS)
    args = _parse_args(p)
    args.auto_cpu_threads = args.cpu_threads is None and not args.cpu_thread_change
    if args.cpu_threads is None:
        args.cpu_threads = 4
    if (min(args.batch, args.steps, args.cpu_threads) < 1 or args.timeout <= 0
            or (args.master_port is not None and not 0 < args.master_port <= 65535)):
        p.error("Batch, steps, CPU threads and timeout must be positive, and the port must be in [1,65535]")
    args.cpu_thread_changes = {}
    for change in args.cpu_thread_change:
        try:
            step, threads = map(int, change.split("="))
        except ValueError:
            p.error("--cpu-thread-change requires STEP=THREADS")
        if not 2 <= step <= args.steps or threads < 1 or step in args.cpu_thread_changes:
            p.error("Each CPU thread change needs a distinct step between 2 and --steps and a positive thread count")
        args.cpu_thread_changes[step] = threads
    if args.make_fixture:
        if not args.fixture:
            p.error("--make-fixture requires --fixture PATH")
        torch.set_num_threads(args.cpu_threads)
        f = make_fixture(args)
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        with args.fixture.open("xb") as out:
            torch.save(f,out)
        print(args.fixture,flush=True)
        return
    if args.mode == "cluster":
        from forest_p.cluster import launch as launch_cluster
        if (args.devices is not None or args.local_ranks is not None or args.rank is not None or args.file_store is not None
                or not 0 <= args.node_rank < args.num_nodes):
            p.error("Cluster mode discovers devices and local ranks; supply valid host indices")
        if args.num_nodes > 1 and (args.master_port is None or not args.store_prefix):
            p.error("Multi-host cluster mode requires --master-port and a fresh --store-prefix on each host")
        if args.node_rank == 0 and (not args.output or args.output.exists()):
            p.error("Node 0 requires a new --output path")
        if args.microbatches is not None:
            try:
                args.microbatches = [int(value) for value in args.microbatches.split(",")]
            except ValueError as exc:
                p.error(str(exc))
            if min(args.microbatches) < 1:
                p.error("Microbatch caps must be positive")
        options = {}
        if args.auto_cpu_threads and sys.platform.startswith("linux"):
            import inspect
            if "cpu_thread_budget" in inspect.signature(launch_cluster).parameters:
                options["cpu_thread_budget"] = args.cpu_threads
        launch_cluster(cluster_worker, node_rank=args.node_rank, num_nodes=args.num_nodes,
                       master_addr=args.master_addr, master_port=args.master_port, args=(args,),
                       prefix=args.store_prefix or "decoder", timeout_seconds=args.timeout, **options)
        return
    if args.num_nodes != 1 or args.node_rank != 0:
        p.error("Host index options require --mode cluster")
    args.master_port = args.master_port or 45874
    args.devices = ("cpu" if args.devices is None else args.devices).split(",")
    world = len(args.devices)
    try:
        args.microbatches = [int(cap) for cap in ("8" if args.microbatches is None else args.microbatches).split(",")]
        args.local_ranks = list(range(world)) if args.local_ranks is None else [int(r) for r in args.local_ranks.split(",")]
        device_types = [torch.device(d).type for d in args.devices]
    except (RuntimeError, ValueError) as exc:
        p.error(str(exc))
    if (not args.output or len(args.microbatches)!=world or min(args.microbatches)<1 or args.batch<world
            or any(d not in ("mps","cpu","cuda") for d in device_types)):
        p.error("Provide --output, one positive cap per supported device, and at least one sample per rank")
    if args.mode=="native" and (world!=1 or args.store_prefix):
        p.error("Native requires exactly one device and no Store")
    if (args.master_addr!="127.0.0.1" or len(set(args.local_ranks))!=len(args.local_ranks)
            or any(r<0 or r>=world for r in args.local_ranks)
            or args.rank is not None and args.rank not in args.local_ranks
            or not args.store_prefix and set(args.local_ranks)!=set(range(world))):
        p.error("Use a loopback Store and unique local ranks; a partial host requires --store-prefix")
    if args.output.exists() and (args.rank == 0 or args.rank is None and 0 in args.local_ranks):
        p.error("Output already exists")
    if args.rank is None:
        launch(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
