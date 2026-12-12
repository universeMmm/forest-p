"""Strong scaling of a fixed FP32 TinyDecoder training job on CPU, MPS and CUDA.

Generate identical inputs and initial weights with --make-fixture --fixture PATH.
Select --workload wide to measure an FP32 model in the 64–128 MiB transfer range.
Native uses a single device. Hybrid launches the listed local ranks and connects to
an existing loopback TCPStore using --store-prefix, or uses a private FileStore
when all ranks run on one host. --microbatches specifies one local cap per rank.
Wall time includes every optimizer update and final device synchronization.
Cluster uses forest_p.cluster.launch once per host and measures all discovered
CPU and accelerator workers. Only the coordinator reads the shared fixture.
Pass --config PATH to read the shared node and benchmark settings from JSON.
Use --verify-physical-hosts for a multi-host measurement that requires a distinct
host identity for each node and an actual shard from every worker at every step.
For Mac, Ubuntu and Windows mixed training, add
--expect-devices mps,cpu,cpu,cuda,cpu to assert the registered device counts.
On a single Windows host, use --expect-devices cuda,cpu to check both workers
and --cpu-threads 12 --cuda-host-threads 4 to size their host teams separately.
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
import socket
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


WIDE = replace(tiny.TINY, name="wide", width=640, ffn=2560)
WORKLOADS = {config.name: config for config in (tiny.TINY, WIDE)}
PARAMETER_COUNTS = {"tiny": 3_214_080, "wide": 19_831_680}
VALIDATION_TOKENS = 2048
DEVICE_KINDS = ("cpu", "mps", "cuda")
_BENCHMARK_CHOICES = {"workload": WORKLOADS, "schedule": ("dynamic", "fixed")}
_BENCHMARK_DEFAULTS = dict(workload="tiny", schedule="dynamic", batch=64, steps=8, seed=2101,
                           data=Path(".training/tiny-shakespeare.txt"), fixture=None, output=None)


def workload_signature(config):
    return dict(name=config.name, layers=config.layers, width=config.width, heads=config.heads,
                ffn=config.ffn, length=config.length)


def configured_workload(args):
    return WORKLOADS[getattr(args, "workload", "tiny")]


def make_fixture(args):
    config = replace(configured_workload(args), batch=args.batch)
    corpus = tiny.Corpus(train.checked_data(args.data.read_bytes()), config)
    if len(corpus.alphabet) != 65:
        raise ValueError("Expected the 65-symbol Tiny Shakespeare vocabulary")
    rng = torch.Generator().manual_seed(args.seed + 1)
    rows = []
    for _ in range(args.steps):
        x, y = corpus.batch(rng, "cpu")
        rows.append(torch.cat((x[:, :1], y), dim=1).to(torch.uint8))
    valid = corpus.valid[:VALIDATION_TOKENS + 1].unfold(0, config.length + 1, config.length).to(torch.uint8).contiguous()
    torch.manual_seed(args.seed)
    return dict(seed=args.seed, batch=args.batch, steps=args.steps, corpus_sha256=train.CORPUS_SHA,
                workload_config=workload_signature(config), train=torch.stack(rows), valid=valid,
                weights=tiny.TinyDecoder(65, enabled=True, config=config).state_dict())


def fixture(args):
    config = configured_workload(args)
    f = (torch.load(args.fixture, map_location="cpu", weights_only=True)
         if args.fixture else make_fixture(args))
    if (not isinstance(f, dict) or f.get("workload_config", workload_signature(tiny.TINY)) != workload_signature(config)
            or (f.get("seed"), f.get("batch"), f.get("steps"), f.get("corpus_sha256")) !=
            (args.seed, args.batch, args.steps, train.CORPUS_SHA)
            or not torch.is_tensor(f.get("train")) or not torch.is_tensor(f.get("valid"))
            or f["train"].shape != (args.steps, args.batch, config.length + 1)
            or f["valid"].shape != (VALIDATION_TOKENS // config.length, config.length + 1)
            or any(t.dtype != torch.uint8 or int(t.max()) >= 65 for t in (f["train"], f["valid"]))
            or not isinstance(f.get("weights"), dict)
            or any(not torch.is_tensor(t) or t.dtype != torch.float32 for t in f["weights"].values())):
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

    def _published_chunk(self, key):
        match = self.weights.search(key)
        if (match and match[1] is not None and self.weight_read is not None
                and self.weight_read["framing"] == "chunked" and key.rsplit("/", 1)[0] == self.result_key):
            return int(match[1])
        return None

    def _record_read(self, key, data, index, get_seconds=None):
        if index is not None:
            self.weight_read["chunks"].append(dict(index=index, value_bytes=len(data), get_seconds=get_seconds))
        elif key == self.result_key:
            # _put publishes every chunk before this manifest. Waiting for this key can include model computation.
            if data[:1] == b"C" and len(data) == 9:
                self.weight_read = dict(framing="chunked", manifest_or_inline_bytes=len(data),
                                        expected_chunks=int.from_bytes(data[1:], "little"), chunks=[], requests=[])
            elif data[:1] == b"I" and len(data) > 5 + int.from_bytes(data[1:5], "little"):
                # The cold allocator may use this result key for a metadata-only inline control message.
                self.weight_read = dict(framing="inline", manifest_or_inline_bytes=len(data), expected_chunks=0,
                                        chunks=[], requests=[])
        if self.weights.search(key):
            self.bytes["weights_download"] += len(data)

    def get(self, key):
        index = self._published_chunk(key)
        started = time.perf_counter() if index is not None else None
        data = self.store.get(key)
        elapsed = time.perf_counter() - started if started is not None else None
        self._record_read(key, data, index, elapsed)
        if elapsed is not None:
            self.weight_read["requests"].append(dict(kind="get", indices=[index], seconds=elapsed))
        return data

    def multi_get(self, keys):
        keys = list(keys)
        indices = [self._published_chunk(key) for key in keys]
        measured = [index for index in indices if index is not None]
        started = time.perf_counter() if measured else None
        values = self.store.multi_get(keys)
        elapsed = time.perf_counter() - started if started is not None else None
        # Preserve the Store reply even for unexpected cardinality. The transport owns validation.
        for key, data, index in zip(keys, values, indices):
            self._record_read(key, data, index)
        if elapsed is not None and len(values) == len(keys):
            self.weight_read["requests"].append(dict(kind="multi_get", indices=measured, seconds=elapsed))
        return values


def make_measured_trainer(context, model, optimizer, store, *, rank, world, device, dynamic, cuda_bulk_gradients=False):
    """Let the public trainer negotiate with the native Store before observing payloads."""
    from forest_p import hybrid

    options = {"cuda_bulk_gradients": True} if cuda_bulk_gradients else {}
    if context is not None:
        trainer = context.trainer(model, optimizer, dynamic=dynamic, **options)
    else:
        trainer = hybrid.HybridTrainer(model, optimizer, store, rank=rank, world_size=world, device=device,
                                       prefix="train", dynamic=dynamic, **options)
    meter = PayloadMeter(trainer.store)
    trainer.store = meter
    return trainer, meter


def remote_read_coverage(workers, groups, steps):
    """Report coverage independently for each remote process, including shared-memory followers."""
    by_rank = []
    leaders = {group[0] for group in groups} if groups is not None else None
    for worker in workers:
        rank = worker["rank"]
        reader = leaders is None or rank in leaders
        observed, chunked, value_bytes, get_seconds = [], [], 0, 0.
        request_counts = Counter()
        for step, frame in enumerate(worker["step_weight_reads"], 1):
            if frame is None:
                continue
            chunks = frame["chunks"]
            value_bytes += frame["manifest_or_inline_bytes"] + sum(c["value_bytes"] for c in chunks)
            requests = frame["requests"]
            get_seconds += sum(call["seconds"] for call in requests)
            request_counts.update(call["kind"] for call in requests)
            if frame["framing"] == "inline":
                observed.append(step)
            elif (frame["expected_chunks"] > 0 and len(chunks) == frame["expected_chunks"]
                  and [c["index"] for c in chunks] == list(range(frame["expected_chunks"]))
                  and [i for call in requests for i in call["indices"]] == list(range(frame["expected_chunks"]))):
                observed.append(step)
                chunked.append(step)
        by_rank.append(dict(rank=rank, expected_steps=steps if reader else 0,
                            complete_frame_steps=observed, complete_chunked_steps=chunked,
                            observed_store_value_bytes=value_bytes, observed_chunk_get_seconds=get_seconds,
                            observed_chunk_requests=dict(request_counts)))
    return dict(by_rank=by_rank, timing="rank0_trainer_step_seconds spans the coordinator's trainer.step call. "
                "Each receiver times its own published weight-chunk get or multi_get requests once. "
                "Manifest waits, inline retrieval, joining, decoding and applying weights have no chunk-get timing. "
                "Value bytes include framing. CPU and network activity can overlap. Different receivers may read "
                "concurrently, so their times must be interpreted independently.")


def loss_on(model, rows):
    return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].reshape(-1))


def measured_trainer_step(trainer, rank, batch, compute, cap, *, length=None, following=None):
    started = time.perf_counter() if rank == 0 else None
    if length is None:
        step = trainer.step(batch, compute, microbatch_size=cap)
    else:
        step = trainer.step(batch, compute, microbatch_size=cap,
                            sequence_length=length, next_sequence_length=following)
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
            calls = worker["microbatch_ranges"][j]
            expected_count = (end - cursor + cap - 1) // cap
            aligned = len(calls) == expected_count
            previous = cursor
            for first, last in calls:
                aligned &= first == previous and 0 < last - first <= cap
                previous = last
            if not aligned or previous != end:
                raise ValueError(f"Incorrect rank {i} microbatch ranges at update {j + 1}")
            cursor = end
        if cursor != args.batch:
            raise ValueError("Incomplete or overlapping global batch")


def verify_physical_topology(workers, members, num_nodes, steps):
    """Tie each worker's observed host to the registered rank and verify participation."""
    nodes = {}
    for worker, member in zip(workers, members, strict=True):
        host_id = sha256(member.host.encode()).hexdigest()
        if ((worker["rank"], worker["local_rank"], worker["node_rank"], worker["device"], worker["host_id"])
                != (member.rank, member.local_rank, member.node_rank, member.device, host_id)):
            raise ValueError(f"Rank {member.rank} host or device receipt does not match its registered node")
        node = nodes.setdefault(member.node_rank, dict(node_rank=member.node_rank, host_id=host_id, ranks=[]))
        if node["host_id"] != host_id:
            raise ValueError(f"Node {member.node_rank} has workers from different hosts")
        node["ranks"].append(member.rank)
        ranges = worker["microbatch_ranges"]
        if len(ranges) != steps or not all(ranges):
            raise ValueError(f"Rank {member.rank} did not process a shard at every update")
    if nodes.keys() != set(range(num_nodes)) or len({node["host_id"] for node in nodes.values()}) != num_nodes:
        raise ValueError(f"Physical host verification requires {num_nodes} distinct hosts matching the node roster")
    return [nodes[rank] for rank in range(num_nodes)]


def verify_device_mix(devices, expected):
    """Match registered device kinds, including each kind's multiplicity."""
    actual = Counter(torch.device(device).type for device in devices)
    wanted = Counter(expected)
    if actual != wanted:
        raise ValueError(f"Device roster does not match --expect-devices. Expected {dict(wanted)}, registered {dict(actual)}")
    return dict(sorted(actual.items()))


def verify_acknowledged_compute(history, world):
    """Require a real compute duration from every worker for every committed step."""
    for step, record in enumerate(history, 1):
        times = record.get("times_s")
        if not isinstance(times, (list, tuple)) or len(times) != world:
            raise ValueError(f"Missing per-rank compute timings at update {step}")
        for rank, seconds in enumerate(times):
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Rank {rank} has invalid compute time at update {step}")


def worker(args, context=None):
    with ExitStack() as cleanup:
        return _run_worker(args, context, cleanup)


def _set_managed_cpu_threads(count):
    if torch.get_num_threads() != count:
        torch.set_num_threads(count)
    return torch.get_num_threads()


def _worker_threads(args, device):
    if device.type == "cuda" and getattr(args, "cuda_host_threads", None) is not None:
        return args.cuda_host_threads
    return args.cpu_threads


def _run_worker(args, context, cleanup):
    from forest_p import hybrid, _torch_ops

    rank = args.rank
    world = len(args.devices)
    physical = getattr(args, "verify_physical_hosts", False)
    expected_devices = getattr(args, "expect_devices", None)
    cuda_bulk = getattr(args, "cuda_bulk_gradients", False)
    if cuda_bulk and [torch.device(d).type for d in args.devices] != ["cuda", "cpu"]:
        raise ValueError("--cuda-bulk-gradients requires a CUDA root followed by a CPU worker")
    config = configured_workload(args)
    workload_config = workload_signature(config)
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
            torch.set_num_threads(_worker_threads(args, device))
    else:
        cleanup.callback(_set_managed_cpu_threads, args.cpu_threads)
        active_budget = probe(args.cpu_threads) or args.cpu_threads
        _set_managed_cpu_threads(active_budget)
    torch.set_float32_matmul_precision("highest")
    sources = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (hybrid, common, tiny, train, _torch_ops)}
    sources["benchmarks.hybrid_decoder_scaling"] = sha256(Path(__file__).read_bytes()).hexdigest()
    for module in sorted(Path(hybrid.__file__).parent.glob("*.py")):
        sources[f"forest_p.{module.stem}"] = sha256(module.read_bytes()).hexdigest()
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
                                                      lengths=args.lengths, announce_next_length=args.announce_next_length,
                                                      verify_physical_hosts=physical, workload_config=workload_config,
                                                      expected_trainer_sha=args.expected_trainer_sha,
                                                      **({"expect_devices": expected_devices} if expected_devices else {})))
    device_mix = verify_device_mix(args.devices, expected_devices) if expected_devices else None
    if args.expected_trainer_sha and sources["forest_p.hybrid"] != args.expected_trainer_sha:
        raise ValueError("Loaded HybridTrainer differs from expected SHA")
    f = fixture(args) if rank == 0 else {}
    model = tiny.TinyDecoder(65, enabled=True, norm_layout="legacy", config=config)
    if not rank:
        model.load_state_dict(f["weights"])
    rows, valid = f.get("train"), f.get("valid")
    del f
    if store is not None:
        rows = share_tokens(store, rank, "train-rows", rows, (args.steps, args.batch, config.length + 1))
        valid = share_tokens(store, rank, "valid-rows", valid, (VALIDATION_TOKENS // config.length, config.length + 1))
    lengths = args.lengths if args.lengths else [config.length] * args.steps
    identity = dict(train=common.tensor_digest([("train", rows)]), valid=common.tensor_digest([("valid", valid)]),
                    corpus=train.CORPUS_SHA)
    if args.lengths is not None:
        identity["lengths"] = sha256(json.dumps(lengths).encode()).hexdigest()
    rows, valid = rows.long(), valid.long()
    model = model.to(device).train()
    parameters = sum(p.numel() for p in model.parameters())
    raw_weight_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    raw_gradient_bytes = sum(p.numel() * 4 for p in model.parameters() if p.requires_grad)
    if parameters != PARAMETER_COUNTS[config.name] or not raw_weight_bytes == raw_gradient_bytes == 4 * parameters:
        raise ValueError("Unexpected TinyDecoder configuration")
    optimizer = torch.optim.AdamW(model.parameters(), lr=tiny.LR, fused=False, foreach=False) if rank == 0 else None
    trainer = None
    if store is not None:
        trainer, meter = make_measured_trainer(context, model, optimizer, store, rank=rank, world=world,
                                               device=device, dynamic=args.schedule == "dynamic",
                                               cuda_bulk_gradients=cuda_bulk)
    if trainer is not None:
        cleanup.callback(trainer.close)
    identity["initial_weights"] = common.tensor_digest(model.state_dict().items())
    cap = args.microbatches[rank]
    ranges, history, losses, store_bytes, weight_reads = [], [], [], [], []
    thread_changes = args.cpu_thread_changes if device.type == "cpu" else {}
    thread_history = [] if probe is not None or delegated is not None else [[1, torch.get_num_threads()]]
    common.sync(device)
    if device.type == "cuda":
        # Per-process PyTorch allocator counters on this worker's device, including
        # the resident model and cache. Keep all sampling outside the timed region.
        memory_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(memory_index)
        baseline_allocated = torch.cuda.memory_allocated(memory_index)
        baseline_reserved = torch.cuda.memory_reserved(memory_index)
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
        length = lengths[index]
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
            part = batch[first:last, :length + 1].to(device, non_blocking=device.type == "cuda")
            visited.append([first, first + len(part)])
            return loss_on(model, part)
        if trainer is None:
            losses.append(native_step(optimizer, compute, args.batch, cap))
        else:
            meter.begin_step(f"{trainer.prefix}/{index}/result")
            following = lengths[index + 1] if args.announce_next_length and step_number < args.steps else None
            step = measured_trainer_step(trainer, rank, args.batch, compute, cap,
                                         length=length if args.lengths else None, following=following)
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
    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(memory_index)
        peak_reserved = torch.cuda.max_memory_reserved(memory_index)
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
                  host_id=sha256(socket.gethostname().encode()).hexdigest(), torch=str(torch.__version__),
                  cpu_threads=torch.get_num_threads(), cpu_thread_history=thread_history,
                  microbatch_size=cap, microbatch_ranges=ranges,
                  samples=sum(b-a for step in ranges for a,b in step), source_sha256=sources,
                  fixture_identity=identity, final_weights_sha256=common.tensor_digest(model.state_dict().items()),
                  groups=trainer._groups if trainer else None, step_store_bytes=store_bytes, step_weight_reads=weight_reads)
    if device.type == "cuda":
        detail["cuda_memory"] = dict(
            device_index=memory_index,
            baseline_allocated_bytes=baseline_allocated, baseline_reserved_bytes=baseline_reserved,
            peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
            peak_allocated_increase_bytes=peak_allocated - baseline_allocated,
            peak_reserved_increase_bytes=peak_reserved - baseline_reserved)
    if context is not None:
        detail.update(node_rank=context.node_rank, local_rank=context.local_rank)
    if trainer is not None:
        latency = getattr(trainer, "_group_latency", None)
        detail["collective_negotiation"] = dict(
            shared_pair=getattr(trainer, "_pair", None) is not None,
            native_libuv=getattr(getattr(context, "membership", None), "_native_libuv", False),
            grouped_uplink=(getattr(trainer, "_uplink_dispatcher", None) is not None
                            or getattr(trainer, "_uplink_sender", None) is not None),
            group_latency_policy=type(latency).__name__ if latency is not None else None,
            wide_gradient_version=getattr(getattr(trainer, "_wide_uplink", None), "version", None),
            block_weight=getattr(getattr(trainer, "_weight_link", None), "_block", None) is not None)
        detail.update(batched_weight_reader=trainer._batch_weight_chunks,
                      warm_allocation_rank=trainer._warm_allocation_rank,
                      mixed_caps=trainer._warm_allocation_mixed_caps)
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
    topology = verify_physical_topology(workers, context.devices, args.num_nodes, args.steps) if physical else None
    coverage(workers, history, args)
    if device_mix is not None:
        verify_acknowledged_compute(history, world)
    host_key = "node_rank" if context is not None else "host_id"
    remote = [w for w in workers if w[host_key] != detail[host_key]]
    for j, s in enumerate(history):
        s["remote_store_payload_bytes"] = sum(sum(w["step_store_bytes"][j].values()) for w in remote)
    for i,w in enumerate(workers):
        w["tokens"] = sum(length * sum(last - first for first, last in calls)
                          for length, calls in zip(lengths, w["microbatch_ranges"]))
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
    tokens = sum(lengths) * args.batch
    if sum(w["tokens"] for w in workers) != tokens:
        raise ValueError("Worker token counts differ from the scheduled training workload")
    result = dict(model="TinyDecoder", workload=config.name, workload_config=workload_config, parameter_count=parameters,
                  raw_weight_bytes=raw_weight_bytes, raw_gradient_bytes=raw_gradient_bytes,
                  mode=args.mode, schedule=args.schedule if trainer else "native",
                  seed=args.seed, steps=args.steps, batch=args.batch, samples=samples,
                  sequence_length=lengths[0] if len(set(lengths)) == 1 else None,
                  sequence_lengths=lengths, announce_next_length=args.announce_next_length,
                  tokens=tokens, devices=args.devices, microbatches=args.microbatches, cpu_threads=args.cpu_threads,
                  cpu_threads_by_rank=[w["cpu_threads"] for w in workers],
                  precision="float32", norm_layout="legacy", forest_p_operators_enabled_in_training=True,
                  optimizer=dict(name="AdamW",lr=tiny.LR,fused=False,foreach=False,steps=args.steps),
                  training_seconds=elapsed,samples_per_second=samples/elapsed,tokens_per_second=tokens/elapsed,
                  fixture_identity=identity, source_sha256=sources, final_weights_sha256=detail["final_weights_sha256"],
                  workers=workers, history=history, validation=dict(loss=validation,tokens=VALIDATION_TOKENS,device="cpu",
                                                                    cpu_threads=torch.get_num_threads(),operators="native"),
                  timing="All training updates and last synchronization, excluding initialization, audit hashes and validation.",
                  payload_metric="Remote ranks' observed Store gradient upload and weight download value bytes, including value framing.")
    if trainer is not None:
        result["remote_weight_read_coverage"] = remote_read_coverage(remote, trainer._groups, args.steps)
    if topology is not None:
        result["physical_topology"] = topology
    if device_mix is not None:
        result["verified_device_mix"] = device_mix
    if cuda_bulk:
        result["cuda_bulk_gradient_steps"] = trainer.report()["cuda_bulk_gradient_steps"]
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
    if ((getattr(args, "verify_physical_hosts", False) or getattr(args, "expect_devices", None))
            and args.batch < context.world_size):
        raise ValueError("Device verification requires at least one sample per worker per update")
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
    p.add_argument("--workload", choices=WORKLOADS, default=unset, help="Use the default 12 MiB model or the wide 76 MiB model.")
    p.add_argument("--schedule",choices=_BENCHMARK_CHOICES["schedule"],default=unset)
    p.add_argument("--devices",help="Devices for native or manually launched hybrid mode.")
    p.add_argument("--microbatches",help="Caps in global rank order. Cluster also accepts one shared cap and defaults to CPU 8, MPS 16, CUDA 32.")
    p.add_argument("--batch",type=int,default=unset)
    p.add_argument("--steps",type=int,default=unset)
    p.add_argument("--length-cycle", help="Repeat these comma-separated actual sequence lengths from 1 through 128.")
    p.add_argument("--announce-next-length", action="store_true", help="Give the next real batch length to dynamic training.")
    p.add_argument("--seed",type=int,default=unset)
    p.add_argument("--data",type=Path,default=unset)
    p.add_argument("--fixture",type=Path,default=unset)
    p.add_argument("--make-fixture",action="store_true")
    p.add_argument("--output",type=Path,default=unset)
    p.add_argument("--cpu-threads", type=int,
                   help="Exact PyTorch intra-op threads per worker on this host. By default use four, capped by "
                        "available CPUs in Linux hybrid and cluster CPU workers without a thread-change schedule.")
    p.add_argument("--cuda-host-threads", type=int, help="Override --cpu-threads in CUDA workers only.")
    p.add_argument("--cuda-bulk-gradients", action="store_true",
                   help="Try a single packed gradient upload in a local CUDA/CPU pair and report actual uses.")
    p.add_argument("--cpu-thread-change", action="append", default=[], metavar="STEP=THREADS",
                   help="Change intra-op threads on this host's CPU workers before a training step. Repeat for more changes.")
    p.add_argument("--local-ranks",help="Comma-separated ranks on this host; defaults to all.")
    p.add_argument("--store-prefix",default=unset,help="Fresh job namespace, shared by all hosts.")
    p.add_argument("--num-nodes",type=int,default=unset,help="Number of participating hosts in cluster mode.")
    p.add_argument("--node-rank",type=int,default=unset,help="Index of this host in cluster mode.")
    p.add_argument("--verify-physical-hosts", action="store_true",
                   help="Require each node to run on a distinct host and every worker to process each update.")
    p.add_argument("--expect-devices", metavar="KINDS",
                   help="Require these cluster worker kinds with multiplicity. For multiple hosts add --verify-physical-hosts.")
    p.add_argument("--master-addr",default=unset)
    p.add_argument("--master-port",type=int,default=unset)
    p.add_argument("--timeout",type=int,default=unset)
    p.add_argument("--expected-trainer-sha")
    p.add_argument("--file-store",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--rank",type=int,help=argparse.SUPPRESS)
    args = _parse_args(p)
    if args.verify_physical_hosts and (args.mode != "cluster" or args.num_nodes < 2 or args.make_fixture):
        p.error("--verify-physical-hosts requires multi-host cluster training")
    if args.expect_devices is not None:
        if args.mode != "cluster" or args.make_fixture:
            p.error("--expect-devices requires cluster training")
        if args.num_nodes > 1 and not args.verify_physical_hosts:
            p.error("--expect-devices requires --verify-physical-hosts for multiple hosts")
        args.expect_devices = sorted(kind.strip() for kind in args.expect_devices.split(","))
        if any(kind not in DEVICE_KINDS for kind in args.expect_devices):
            p.error("--expect-devices accepts only cpu, mps and cuda, repeated once per worker")
    args.auto_cpu_threads = args.cpu_threads is None and not args.cpu_thread_change
    if args.cuda_host_threads is not None and args.cuda_host_threads < 1:
        p.error("--cuda-host-threads must be positive")
    if args.cuda_bulk_gradients and (args.mode == "native" or args.num_nodes != 1 or args.make_fixture):
        p.error("--cuda-bulk-gradients requires a local hybrid or cluster training job")
    if args.cpu_threads is None:
        args.cpu_threads = 4
    if (min(args.batch, args.steps, args.cpu_threads) < 1 or args.timeout <= 0
            or (args.master_port is not None and not 0 < args.master_port <= 65535)):
        p.error("Batch, steps, CPU threads and timeout must be positive, and the port must be in [1,65535]")
    args.lengths = None
    if args.length_cycle:
        try:
            cycle = [int(length) for length in args.length_cycle.split(",")]
        except ValueError:
            p.error("--length-cycle requires comma-separated integer lengths")
        max_length = WORKLOADS[args.workload].length
        if any(not 1 <= length <= max_length for length in cycle):
            p.error(f"Sequence lengths must be between 1 and {max_length}")
        args.lengths = [cycle[index % len(cycle)] for index in range(args.steps)]
    if args.announce_next_length and (not args.lengths or args.schedule != "dynamic" or args.mode == "native"):
        p.error("--announce-next-length requires a --length-cycle and dynamic distributed training")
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

        def serialize(out):
            torch.set_num_threads(args.cpu_threads)
            torch.save(make_fixture(args), out)

        common.write_fixture(args.fixture, serialize)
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
