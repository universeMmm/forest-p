"""Strong scaling of a fixed FP32 TinyDecoder training job on CPU, MPS and CUDA.

Generate identical inputs and initial weights with --make-fixture --fixture PATH.
Select --workload wide to measure an FP32 model in the 64–128 MiB transfer range.
Native uses a single device with forest-p operators unless --native-operators
is specified. Hybrid launches the listed local ranks and connects to
an existing loopback TCPStore using --store-prefix, or uses a private FileStore
when all ranks run on one host. --microbatches specifies one local cap per rank.
Wall time includes every optimizer update and final device synchronization.
Use --target-loss with --validate-every to stop at the first observed CPU
validation loss at or below the target, or at --steps if it remains unmet.
The final budget step is always evaluated. Calibration never stops early.
Cluster uses forest_p.cluster.launch once per host and measures all discovered
CPU and accelerator workers. --device-policy auto can run disposable trials first.
For single-host auto selection, --spawn-single isolates a sole training worker
instead of running it in the launcher. Probes always use separate processes.
--probe-repeats sets the number of warm updates following one cold update.
For fixed lengths, --probe-window-steps groups warm updates between synchronizations.
With --length-cycle these trials sample the job's actual sequence lengths.
Use --prefix-probes only for comparison with the original prefix estimator.
Only the coordinator reads the shared fixture.
Pass --config PATH to read the shared node and benchmark settings from JSON.
Use --verify-physical-hosts for a multi-host measurement that requires a distinct
host identity for each node and an actual shard from every worker at every step.
For Mac, Ubuntu and Windows mixed training, add
--expect-devices mps,cpu,cpu,cuda,cpu to assert the registered device counts.
On a single Windows host, use --expect-devices cuda,cpu to check both workers
and --cpu-threads 12 --cuda-host-threads 4 to size their host teams separately.
"""
import time

# Spawned workers also import this file. Only the launcher publishes its
# import clocks, after its training callback and any child processes return.
_SCRIPT_START = time.perf_counter()

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import hybrid_training as common
from benchmarks import _payload_meter
from benchmarks._payload_meter import PayloadMeter
from benchmarks import tiny_decoder as tiny, train
import torch
from torch.nn import functional as F

_IMPORTS_END = time.perf_counter()

WIDE = replace(tiny.TINY, name="wide", width=640, ffn=2560)
WORKLOADS = {config.name: config for config in (tiny.TINY, WIDE)}
PARAMETER_COUNTS = {"tiny": 3_214_080, "wide": 19_831_680}
VALIDATION_TOKENS = 2048
PROBE_REPEATS = 5
DEVICE_KINDS = ("cpu", "mps", "cuda")
_BENCHMARK_CHOICES = {"workload": WORKLOADS, "schedule": ("dynamic", "fixed"), "device_policy": ("all", "auto")}
_BENCHMARK_DEFAULTS = dict(workload="tiny", schedule="dynamic", batch=64, steps=8, seed=2101,
                           data=Path(".training/tiny-shakespeare.txt"), fixture=None, output=None, device_policy="all")


def workload_signature(config):
    return dict(name=config.name, layers=config.layers, width=config.width, heads=config.heads,
                ffn=config.ffn, length=config.length)


def configured_workload(args):
    return WORKLOADS[getattr(args, "workload", "tiny")]


def make_fixture(args, *, probe_rows=None):
    """Draw the same batches in order, optionally retaining only selected global steps."""
    config = replace(configured_workload(args), batch=args.batch)
    corpus = tiny.Corpus(train.checked_data(args.data.read_bytes()), config)
    if len(corpus.alphabet) != 65:
        raise ValueError("Expected the 65-symbol Tiny Shakespeare vocabulary")
    rng = torch.Generator().manual_seed(args.seed + 1)
    rows = []
    stop = args.steps if probe_rows is None else probe_rows[-1] + 1
    for index in range(stop):
        # Advance the original sampler even for rows skipped by a sparse probe.
        x, y = corpus.batch(rng, "cpu")
        if probe_rows is None or index in probe_rows:
            rows.append(torch.cat((x[:, :1], y), dim=1).to(torch.uint8))
    valid = corpus.valid[:VALIDATION_TOKENS + 1].unfold(0, config.length + 1, config.length).to(torch.uint8).contiguous()
    torch.manual_seed(args.seed)
    return dict(seed=args.seed, batch=args.batch, steps=len(rows), corpus_sha256=train.CORPUS_SHA,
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


class QualityTarget:
    """Check a disposable CPU replica after updates and share the stop decision."""

    def __init__(self, args, store):
        self.rank, self.store = args.rank, store
        self.config, self.batch = configured_workload(args), args.batch
        self.limit, self.every, self.target = args.steps, args.validate_every, args.target_loss
        self.tokens, self.trajectory = 0, []
        self.replica = None
        self.competition = None

    def check(self, step, length, model, valid, start):
        self.tokens += length * self.batch
        if step % self.every and step != self.limit:
            return False
        key = f"quality/{step}"
        if self.rank:
            message = self.store.get(key)
            if message not in (b"stop", b"continue"):
                raise RuntimeError(f"Rank 0 validation failed at step {step}")
            return message == b"stop"
        try:
            common.sync(next(model.parameters()).device)
            begin = time.perf_counter()
            # Keep training modes, parameter identities and default RNG intact.
            # Initializing a CPU copy only once amortizes setup over all checks.
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                if self.replica is None:
                    self.replica = tiny.TinyDecoder(65, enabled=False, config=self.config).eval()
                self.replica.load_state_dict(model.state_dict())
                loss = float(loss_on(self.replica, valid))
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite fixed validation loss at step {step}")
            stop = loss <= self.target
            # After device synchronization, while all peers still wait for
            # the validation decision. No load starts in the probe loop.
            if self.competition is not None:
                self.competition.boundary(step, stop)
        except Exception:
            if self.store is not None:
                self.store.set(key, b"error")
            raise
        if self.store is not None:
            self.store.set(key, b"stop" if stop else b"continue")
        now = time.perf_counter()
        self.trajectory.append(dict(step=step, tokens=self.tokens, loss=loss, cpu_threads=torch.get_num_threads(),
                                    seconds=now - begin, elapsed_seconds=now - start))
        return stop

    def report(self, elapsed):
        last = self.trajectory[-1]
        reached = last["loss"] <= self.target
        return dict(max_steps=self.limit, target_loss=self.target, validate_every=self.every, reached=reached,
                    first_hit_step=last["step"] if reached else None,
                    first_hit_tokens=last["tokens"] if reached else None,
                    first_hit_seconds=last["elapsed_seconds"] if reached else None,
                    validation_seconds=sum(r["seconds"] for r in self.trajectory),
                    training_with_validation_seconds=elapsed, trajectory=self.trajectory)


def measured_trainer_step(trainer, rank, batch, compute, cap, *, length=None, following=None, durations=None):
    # The same clock reading feeds rank zero's history and the optional trace.
    # Peer wall times can overlap. Do not synchronize devices for this trace.
    started = time.perf_counter() if rank == 0 or durations is not None else None
    if length is None:
        step = trainer.step(batch, compute, microbatch_size=cap)
    else:
        step = trainer.step(batch, compute, microbatch_size=cap,
                            sequence_length=length, next_sequence_length=following)
    if started is not None:
        seconds = time.perf_counter() - started
        if durations is not None:
            durations.append(seconds)
        if rank == 0:
            return dict(step, rank0_trainer_step_seconds=seconds)
    return step


def native_step(optimizer, compute, total, cap):
    from forest_p._training_safety import check_finite_gradients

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
    if not math.isfinite(float(weighted_loss)):
        raise ValueError("Non-finite training loss")
    check_finite_gradients(torch, (p for g in optimizer.param_groups for p in g["params"]))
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


def source_hashes():
    from forest_p import hybrid, _torch_ops
    sources = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
               for m in (hybrid, common, tiny, train, _torch_ops, _payload_meter)}
    sources["benchmarks.hybrid_decoder_scaling"] = sha256(Path(__file__).read_bytes()).hexdigest()
    for module in sorted(Path(hybrid.__file__).parent.glob("*.py")):
        sources[f"forest_p.{module.stem}"] = sha256(module.read_bytes()).hexdigest()
    return sources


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
    worker_start = time.perf_counter() if getattr(args, "trace_startup", False) else None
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
    sources = source_hashes()
    if context is not None:
        store = context.store
    else:
        store = make_store(args) if args.mode == "hybrid" else None
    # A one-rank cluster still uses the real trainer and its update checks.
    # Only peer exchange is redundant, including token and report copies.
    trainer_store = store
    if world == 1:
        store = None
    quality = QualityTarget(args, store) if getattr(args, "target_loss", None) is not None else None
    if not rank and getattr(args, "cpu_competition", None):
        from benchmarks._training_load import Competition
        quality.competition = Competition(*args.cpu_competition)
        cleanup.callback(quality.competition.close)
    if store is not None:
        common.check_sources(store, rank, world, dict(source=sources, devices=args.devices, seed=args.seed, steps=args.steps,
                                                      batch=args.batch, microbatches=args.microbatches, schedule=args.schedule,
                                                      lengths=args.lengths, announce_next_length=args.announce_next_length,
                                                      quality_target=[quality.target, quality.every] if quality else None,
                                                      verify_physical_hosts=physical, workload_config=workload_config,
                                                      expected_trainer_sha=args.expected_trainer_sha,
                                                      **({"expect_devices": expected_devices} if expected_devices else {})))
    device_mix = verify_device_mix(args.devices, expected_devices) if expected_devices else None
    if args.expected_trainer_sha and sources["forest_p.hybrid"] != args.expected_trainer_sha:
        raise ValueError("Loaded HybridTrainer differs from expected SHA")
    f = fixture(args) if rank == 0 else {}
    enabled = not getattr(args, "native_operators", False)
    model = tiny.TinyDecoder(65, enabled=enabled, norm_layout="legacy", config=config)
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
    if trainer_store is not None:
        trainer, meter = make_measured_trainer(context, model, optimizer, trainer_store, rank=rank, world=world,
                                               device=device, dynamic=args.schedule == "dynamic",
                                               cuda_bulk_gradients=cuda_bulk)
    if trainer is not None:
        cleanup.callback(trainer.close)
    identity["initial_weights"] = common.tensor_digest(model.state_dict().items())
    cap = args.microbatches[rank]
    ranges, history, losses, store_bytes, weight_reads = [], [], [], [], []
    durations = [] if trainer is not None and getattr(args, "trace_phases", False) else None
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
                                         length=length if args.lengths else None, following=following,
                                         durations=durations)
            if not rank:
                history.append(step)
            store_bytes.append(dict(meter.bytes))
            weight_reads.append(meter.weight_read)
        if delegated is not None:
            actual = torch.get_num_threads()
            if not thread_history or actual != thread_history[-1][1]:
                thread_history.append([step_number, actual])
        ranges.append(visited)
        if quality is not None and quality.check(step_number, length, model, valid, start):
            break
    common.sync(device)
    if store is not None:
        store.set(f"finished/{rank}", b"1")
        if rank == 0:
            store.wait([f"finished/{r}" for r in range(world)])
    training_end = time.perf_counter()
    elapsed = training_end - start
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
    if durations is not None:
        detail["trainer_step_seconds"] = durations
    if device.type == "cuda":
        detail["cuda_memory"] = dict(
            device_index=memory_index,
            baseline_allocated_bytes=baseline_allocated, baseline_reserved_bytes=baseline_reserved,
            peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
            peak_allocated_increase_bytes=peak_allocated - baseline_allocated,
            peak_reserved_increase_bytes=peak_reserved - baseline_reserved)
    if context is not None:
        detail.update(node_rank=context.node_rank, local_rank=context.local_rank)
    # Collect dispatch evidence after the timer and before evaluation interrupts
    # training. An empty workload list does not establish kernel coverage.
    routing = trainer.report().get("operator_routing") if trainer is not None else None
    if routing is None and optimizer is not None:
        from forest_p import training_report
        routing = training_report(optimizer)
    detail["operator_routing"] = routing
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
    completed = len(ranges)
    lengths = lengths[:completed]
    workers = [json.loads(store.get(f"worker/{i}")) for i in range(world)] if store is not None else [detail]
    if store is not None:
        for i in range(world):
            for key in (f"ready/{i}", f"finished/{i}",f"worker/{i}",f"source-{i}"):
                store.delete_key(key)
        for key in ("start","sources-match"):
            store.delete_key(key)
        if quality is not None:
            for check in quality.trajectory:
                store.delete_key(f"quality/{check['step']}")
        for key, size in (("train-rows",rows.numel()), ("valid-rows",valid.numel())):
            for offset in range(0,size,1024*1024):
                store.delete_key(f"{key}/{offset}")
    for w in workers:
        if (w["source_sha256"] != sources or w["fixture_identity"] != identity
                or w["final_weights_sha256"] != detail["final_weights_sha256"]):
            raise ValueError("Ranks disagree on fixture, source or committed parameters")
    target_report = quality.report(elapsed) if quality is not None else None
    if target_report is not None:
        elapsed -= target_report["validation_seconds"]
    if completed != args.steps and not (target_report and target_report["first_hit_step"] == completed):
        raise ValueError("Training ended before the target or step limit")
    if any(len(w["microbatch_ranges"]) != completed for w in workers):
        raise ValueError("Workers stopped at different steps")
    if len(history) != completed or any(not math.isfinite(s["loss"]) for s in history):
        raise ValueError("Nonfinite or missing training loss")
    topology = verify_physical_topology(workers, context.devices, args.num_nodes, completed) if physical else None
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
    if any(float(state["step"]) != completed for state in optimizer.state.values()) or len(optimizer.state)!=len(list(model.parameters())):
        raise ValueError("AdamW did not update every parameter exactly once per global step")
    if delegated is not None:
        delegated.use_ceiling()
    elif probe is not None:
        _set_managed_cpu_threads(args.cpu_threads)
    elif thread_changes:
        torch.set_num_threads(args.cpu_threads)
    from forest_p.diagnostics import model_compatibility
    compatibility = model_compatibility(model)
    validation_start = time.perf_counter()
    if quality is None:
        model = model.cpu().eval()
        for block in model.blocks:
            block.enabled = False
        with torch.no_grad():
            validation = float(loss_on(model, valid))
        validation_threads = torch.get_num_threads()
    else:
        validation = quality.trajectory[-1]["loss"]
        validation_threads = quality.trajectory[-1]["cpu_threads"]
    validation_end = time.perf_counter()
    if not math.isfinite(validation):
        raise ValueError("Nonfinite fixed validation loss")
    samples = completed * args.batch
    tokens = sum(lengths) * args.batch
    if sum(w["tokens"] for w in workers) != tokens:
        raise ValueError("Worker token counts differ from the scheduled training workload")
    result = dict(model="TinyDecoder", workload=config.name, workload_config=workload_config, parameter_count=parameters,
                  raw_weight_bytes=raw_weight_bytes, raw_gradient_bytes=raw_gradient_bytes,
                  mode=args.mode, schedule=args.schedule if trainer else "native",
                  seed=args.seed, steps=completed, batch=args.batch, samples=samples,
                  sequence_length=lengths[0] if len(set(lengths)) == 1 else None,
                  sequence_lengths=lengths, announce_next_length=args.announce_next_length,
                  tokens=tokens, devices=args.devices, microbatches=args.microbatches, cpu_threads=args.cpu_threads,
                  cpu_threads_by_rank=[w["cpu_threads"] for w in workers],
                  precision="float32", norm_layout="legacy", forest_p_operators_enabled_in_training=enabled,
                  model_compatibility=compatibility,
                  optimizer=dict(name="AdamW",lr=tiny.LR,fused=False,foreach=False,steps=completed),
                  training_seconds=elapsed,samples_per_second=samples/elapsed,tokens_per_second=tokens/elapsed,
                  fixture_identity=identity, source_sha256=sources, final_weights_sha256=detail["final_weights_sha256"],
                  workers=workers, history=history, validation=dict(loss=validation,tokens=VALIDATION_TOKENS,device="cpu",
                                                                    cpu_threads=validation_threads,operators="native"),
                  timing="All training updates and last synchronization, excluding initialization, audit hashes and validation.",
                  payload_metric="Remote ranks' observed Store gradient upload and weight download value bytes, including value framing.")
    if target_report is not None:
        result["quality_target"] = target_report
        if quality.competition is not None:
            result["cpu_competition"] = quality.competition.report
            result["timing"] += " CPU load transitions count toward validation at the two barriers."
        if getattr(args, "quality_prior", None) is not None:
            result["quality_prior"] = args.quality_prior
        result["timing"] += (" Quality target times start at the same training timer. They include CPU validation "
                             "and publishing the stop decision, excluding setup, selection, reports and process exit.")
    if trainer is not None:
        result["remote_weight_read_coverage"] = remote_read_coverage(remote, trainer._groups, completed)
    if topology is not None:
        result["physical_topology"] = topology
    if device_mix is not None:
        result["verified_device_mix"] = device_mix
    if cuda_bulk:
        result["cuda_bulk_gradient_steps"] = trainer.report()["cuda_bulk_gradient_steps"]
    _record_selection(result, context, explain=getattr(args, "explain_selection", False))
    if getattr(args, "trace_phases", False):
        result["phase_clock"] = dict(training_start=start, training_end=training_end,
                                     validation_start=validation_start, validation_end=validation_end)
        if target_report is not None:
            result["timing"] += (" The training interval in phase_clock includes all validation pauses. "
                                 "The final validation interval only reads the last result.")
        if durations is not None:
            result["timing"] += (" Worker trainer_step_seconds measure each trainer.step call, excluding "
                                 "target checks. Calls on different workers may overlap.")
        if worker_start is not None:
            result["phase_clock"]["worker_start"] = worker_start
            # Both timestamps use this process's import clock. Keep raw
            # process IDs out of reports, including the launcher sidecar.
            result["worker_process"] = dict(same_process=os.getpid() == args._launcher_pid,
                                            script_start=_SCRIPT_START, imports_end=_IMPORTS_END)
    if getattr(args, "_defer_publication", False):
        # The launcher is the only reader and waits for the worker to exit.
        # A private intermediate file need not support atomic hard links.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False)
    else:
        _publish_result(args.output, result)


def _record_selection(result, context, *, explain):
    """Attach rank zero's decision and report the synchronized fixed-step loop."""
    selection = getattr(getattr(context, "membership", None), "selection", None)
    if selection is None:
        return
    result["device_selection"] = selection
    # Target checks pause the loop for validation and stop decisions.
    # Keep those runs on the separate quality-target timing path.
    if explain and "quality_target" not in result:
        context.report_training_time(result["training_seconds"], steps=result["steps"])


def _publish_result(path, result):
    if "phase_clock" in result:
        result["phase_clock"]["publication_start"] = time.perf_counter()
    common.publish(path, result)
    print(json.dumps({k:result[k] for k in ("devices","seed","steps","tokens_per_second","validation")}), flush=True)


@contextmanager
def _trace_launch(args):
    """Record parent-only clock readings separately from rank zero's immutable report."""
    if not args.trace_startup:
        yield
        return
    destination = Path(str(args.output) + ".startup.json")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    args._launcher_pid = os.getpid()
    launch_start = time.perf_counter()
    yield
    # The caller can charge this sidecar and interpreter shutdown to the
    # final interval between launcher_end and subprocess completion.
    launcher_end = time.perf_counter()
    common.publish(destination, dict(script_start=_SCRIPT_START, imports_end=_IMPORTS_END,
                                     launch_start=launch_start, launcher_end=launcher_end))


def _cluster_args(context, args):
    args.rank = context.rank
    args.devices = [r.device for r in context.devices]
    selection = getattr(getattr(context, "membership", None), "selection", None)
    if args.microbatches is None:
        caps = {"cpu": 8, "mps": 16, "cuda": 32}
        args.microbatches = [caps[torch.device(d).type] for d in args.devices]
    elif len(args.microbatches) == 1:
        args.microbatches *= context.world_size
    elif selection is not None:
        if len(args.microbatches) != len(selection["roster"]):
            raise ValueError("Provide one microbatch cap or one per discovered device")
        args.microbatches = [args.microbatches[i] for i in selection["selected_ranks"]]
    if len(args.microbatches) != context.world_size:
        raise ValueError("Provide one microbatch cap or one per discovered device")
    if ((getattr(args, "verify_physical_hosts", False) or getattr(args, "expect_devices", None))
            and args.batch < context.world_size):
        raise ValueError("Device verification requires at least one sample per worker per update")


def cluster_worker(context, args):
    _cluster_args(context, args)
    worker(args, context)


def _probe_schedule(args):
    """Share one sampling contract between the cache signature and trial workers."""
    repeats = getattr(args, "probe_repeats", PROBE_REPEATS)
    if args.lengths and not getattr(args, "prefix_probes", False):
        from forest_p._probe_schedule import make_schedule

        cycle = tuple(map(int, args.length_cycle.split(",")))
        schedule = make_schedule(cycle, args.steps, repeats)
        return cycle, schedule["indices"]
    return (), [i % args.steps for i in range(repeats + 1)]


def _probe_shape(args, index):
    length = args.lengths[index] if args.lengths else None
    following = args.lengths[index + 1] if args.announce_next_length and index + 1 < args.steps else None
    return length, following


def _probe_fixture(args, indices):
    if args.fixture is None:
        return make_fixture(args, probe_rows=indices)
    data = fixture(args)
    return dict(data, steps=len(indices), train=data["train"].index_select(0, torch.tensor(indices, dtype=torch.long)))


@contextmanager
def decoder_probe(context, args):
    """Run isolated updates on fresh copies of the fixture, without publishing a training result."""
    _cluster_args(context, args)
    device = context.device
    if context._cpu_thread_budget is None:
        torch.set_num_threads(_worker_threads(args, device))
    torch.set_float32_matmul_precision("highest")
    config = configured_workload(args)
    _, indices = _probe_schedule(args)
    if not indices:
        raise ValueError("Cannot probe an uncovered sequence-length schedule")
    # Small jobs can wrap. Transfer each sampled global batch just once.
    selected = sorted(set(indices))
    positions = {index: pos for pos, index in enumerate(selected)}
    data = _probe_fixture(args, selected) if context.rank == 0 else {}
    model = tiny.TinyDecoder(65, enabled=True, norm_layout="legacy", config=config)
    if context.rank == 0:
        model.load_state_dict(data["weights"])
    raw = data["train"] if not context.rank else None
    if context.world_size > 1:
        raw = share_tokens(context.store, context.rank, "probe-rows", raw, (len(selected), args.batch, config.length + 1))
    rows = raw.long()
    del raw, data
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tiny.LR, fused=False, foreach=False) if not context.rank else None
    trace = [] if not context.rank and getattr(args, "trace_probe_steps", None) is not None else None
    trainer = context.trainer(model, optimizer, dynamic=args.schedule == "dynamic")
    try:
        def update(index):
            i = index % args.steps
            length, following = _probe_shape(args, i)
            batch = rows[positions[i], :, :(length or config.length) + 1]
            def compute(first, last):
                return loss_on(model, batch[first:last].to(device, non_blocking=device.type == "cuda"))
            result = measured_trainer_step(trainer, context.rank, args.batch, compute, args.microbatches[context.rank],
                                           length=length, following=following)
            if trace is not None:
                trace.append(dict(index=i, allocations=list(result["allocations"]),
                                  route_challengers=bool(result.get("route_challengers")),
                                  rank0_trainer_step_seconds=result["rank0_trainer_step_seconds"]))
            return result
        yield update
    finally:
        trainer.close()
        if context.world_size > 1 and context.rank == 0:
            for offset in range(0, rows.numel(), 1024 * 1024):
                context.store.delete_key(f"probe-rows/{offset}")
    # Keep disk I/O outside the sampled updates. A trace covers one completed
    # candidate, including the cold update, even if the budget later runs out.
    if trace is not None:
        if [item["index"] for item in trace] != indices:
            raise RuntimeError("Probe trace does not cover the scheduled updates")
        ranks = context.membership.selection["selected_ranks"]
        filename = "-".join(map(str, ranks)) + ".json"
        common.publish(args.trace_probe_steps / filename, dict(
            ranks=ranks, devices=args.devices, repeats=len(indices) - 1,
            probe_window_steps=args.probe_window_steps, steps=trace))


def _selection_policy(args):
    from forest_p.cluster import AutoDevices
    from forest_p import hybrid

    # A short calibration may wrap before the full length cycle is observed.
    # Cache only across budgets exposing the same shapes and announcements.
    cycle, indices = _probe_schedule(args)
    shapes = [_probe_shape(args, index) for index in indices] if args.lengths else []
    signature = dict(workload=workload_signature(configured_workload(args)), batch=args.batch, caps=args.microbatches,
                     schedule=args.schedule, length_cycle=args.length_cycle, probe_shapes=shapes,
                     announce=args.announce_next_length)
    if args.lengths:
        signature["probe_mode"] = "cycle" if cycle else "prefix"
    if getattr(args, "trace_probe_steps", None) is not None:
        # Trace publication is charged to the candidate runtime. Isolate
        # these measurements without exposing a local directory in the key.
        signature["trace_probe_steps"] = True
    if getattr(args, "target_loss", None) is not None:
        signature.update(target_loss=args.target_loss, validate_every=args.validate_every, seed=args.seed)
    if getattr(args, "cpu_competition", None):
        # Never let deliberately perturbed timings seed a normal job.
        signature["cpu_competition"] = args.cpu_competition
        signature["competition_sources"] = [
            sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("_training_load.py", "_background_cpu.py")]
    source = sha256(json.dumps(signature, sort_keys=True).encode())
    for path in [Path(__file__), Path(tiny.__file__), *sorted(Path(hybrid.__file__).parent.glob("*.py"))]:
        source.update(path.read_bytes())
    # Older launchers can still run the default policy without the new keyword.
    options = {"guard_probe_budget": True} if getattr(args, "guard_probe_budget", False) else {}
    if getattr(args, "expected_steps", None) is not None:
        options["expected_steps"] = args.expected_steps
    if getattr(args, "probe_payback", None) in ("median", "eligible", "robust", "observed"):
        options["probe_payback"] = args.probe_payback
    if getattr(args, "probe_forecast_tolerance_seconds", None):
        options["probe_forecast_tolerance_seconds"] = args.probe_forecast_tolerance_seconds
    if getattr(args, "probe_window_steps", 1) != 1:
        options["probe_window_steps"] = args.probe_window_steps
    if getattr(args, "accelerator_primary", False):
        options["accelerator_primary"] = True
    if getattr(args, "explain_selection", False):
        options["explain_selection"] = True
    if getattr(args, "max_age_seconds", None) is not None:
        options["max_age_seconds"] = args.max_age_seconds
    if cycle:
        options["step_cycle"] = cycle
    return AutoDevices(probe=decoder_probe, steps=args.steps, workload=source.hexdigest(),
                       local_workload=json.dumps([args.cpu_threads, args.auto_cpu_threads, args.cuda_host_threads,
                                                  getattr(args, "link_profile", None)]),
                       repeats=getattr(args, "probe_repeats", PROBE_REPEATS),
                       max_probe_fraction=None if args.calibrate else .25,
                       expected_runs=getattr(args, "expected_runs", None) or 1,
                       probe_budget_seconds=getattr(args, "probe_budget_seconds", None),
                       probe_cost_seconds=getattr(args, "probe_cost_seconds", None),
                       saving_per_run_seconds=getattr(args, "saving_per_run_seconds", None),
                       max_candidates=getattr(args, "max_candidates", None),
                       history_dir=getattr(args, "history_dir", None),
                       reuse_calibrations=getattr(args, "reuse_calibrations", False),
                       require_calibration_agreement=getattr(args, "require_calibration_agreement", False),
                       reuse_first_batch=getattr(args, "reuse_first_batch", False),
                       fixed_ranks=tuple(args.fixed_ranks) if getattr(args, "fixed_ranks", None) else None,
                       check_links=getattr(args, "check_links", False),
                       check_cpu_load=getattr(args, "check_cpu_load", False),
                       root_node=0, inline_single=not getattr(args, "spawn_single", False),
                       cache_dir=args.selection_cache, **options)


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
    p.add_argument("--native-operators", action="store_true",
                   help="Use PyTorch operators throughout the single-device native baseline.")
    p.add_argument("--device-policy", choices=("all", "auto"), default=unset,
                   help="Cluster workers: all (default) or select by measuring disposable training groups.")
    p.add_argument("--selection-cache", type=Path, help="Optional directory for reusing auto selection measurements.")
    p.add_argument("--history-dir", help="Optional directory for private local job timings.")
    p.add_argument("--max-age-seconds", type=float,
                   help="Ignore cached timings and history older than this many seconds on node zero (default 3600).")
    p.add_argument("--reuse-calibrations", action="store_true",
                   help="Rescore repeated successful full calibrations for this budget. Requires --history-dir.")
    p.add_argument("--require-calibration-agreement", action="store_true",
                   help="Check a cached choice against repeated calibrations from --history-dir. "
                        "Without a cached choice, rescore those calibrations directly.")
    p.add_argument("--reuse-first-batch", action="store_true",
                   help="Use repeated first-batch observations to adjust a compatible dynamic pair.")
    p.add_argument("--fixed-ranks", type=int, nargs="+",
                   help="Run a specific shortlisted group in original rank order without calibration.")
    p.add_argument("--spawn-single", action="store_true",
                   help="With single-host auto selection, start a separate process for a sole training worker.")
    p.add_argument("--link-profile", help="Change this identifier when the network or load changes.")
    p.add_argument("--check-links", action="store_true", help="Check multi-host Store round trips before reusing timings.")
    p.add_argument("--check-cpu-load", action="store_true",
                   help="Check CPU load during automatic device selection using forest-p[load].")
    p.add_argument("--expected-runs", type=int, help="Number of same-workload jobs including this one.")
    p.add_argument("--accelerator-primary", action="store_true",
                   help="Restrict automatic selection to groups led by an accelerator.")
    p.add_argument("--probe-repeats", type=int,
                   help=f"Warm training updates per candidate after one cold update (3 to 100, default {PROBE_REPEATS}).")
    p.add_argument("--probe-window-steps", type=int,
                   help="Warm updates per synchronization window (default 1). Require at least three full windows.")
    p.add_argument("--trace-probe-steps", type=Path, metavar="PATH",
                   help="Record rank-zero trainer timings and allocations for each completed trial "
                        "in a new private directory on this host.")
    p.add_argument("--probe-budget-seconds", type=float, help="Soft wall-time limit checked before every trial.")
    reporting = p.add_mutually_exclusive_group()
    reporting.add_argument("--preview-devices", action="store_true",
                           help="On one host print the selection plan without starting probes or training.")
    reporting.add_argument("--explain-selection", action="store_true",
                           help="Include device selection evidence in the final cluster report. "
                                "Training loop breakdown requires runs without --target-loss.")
    p.add_argument("--probe-payback", choices=("optimistic", "median", "eligible", "robust", "observed"),
                   help="Estimate whether to start new probes from past complete calibrations. "
                        "Median, eligible, robust and observed require --history-dir on node zero. Robust discounts "
                        "uncertain savings and needs a majority. Observed caps unverified extrapolation. "
                        "Use --explain-selection to record training loops. Default is optimistic.")
    p.add_argument("--trace-phases", action="store_true",
                   help="Report same-host training, validation, publication and per-worker trainer.step timings. "
                        "Validation pauses for --target-loss are inside the training interval.")
    p.add_argument("--trace-startup", action="store_true",
                   help="With --trace-phases, add worker_start and write launcher clocks to OUTPUT.startup.json "
                        "for single-host native or cluster runs.")
    p.add_argument("--guard-probe-budget", action="store_true",
                   help="Estimate remaining cost from current trials and, with --history-dir, check past cost before starting.")
    p.add_argument("--probe-forecast-tolerance-seconds", type=float,
                   help="Allow this much forecast error with --guard-probe-budget (default 0, at most the budget). "
                        "The elapsed-time cutoff stays unchanged.")
    p.add_argument("--probe-cost-seconds", type=float, help="Estimated time for a complete calibration.")
    p.add_argument("--saving-per-run-seconds", type=float, help="Estimated per-job saving if calibration succeeds.")
    p.add_argument("--max-candidates", type=int, help="Shortlist limit, preserving eligible single devices.")
    p.add_argument("--calibrate", action="store_true",
                   help="Measure candidate groups even for short auto jobs when no matching cache exists.")
    p.add_argument("--workload", choices=WORKLOADS, default=unset, help="Use the default 12 MiB model or the wide 76 MiB model.")
    p.add_argument("--schedule",choices=_BENCHMARK_CHOICES["schedule"],default=unset)
    p.add_argument("--devices",help="Devices for native or manually launched hybrid mode.")
    p.add_argument("--microbatches",help="Caps in global rank order. Cluster also accepts one shared cap and defaults to CPU 8, MPS 16, CUDA 32.")
    p.add_argument("--batch",type=int,default=unset)
    p.add_argument("--steps",type=int,default=unset)
    p.add_argument("--target-loss", type=float, help="Stop at or below this fixed CPU validation loss.")
    forecast = p.add_mutually_exclusive_group()
    forecast.add_argument("--expected-steps", type=int, help="Pre-launch step estimate for selection only.")
    forecast.add_argument("--prior-quality", type=Path, action="append", metavar="REPORT",
                          help="Estimate steps from an earlier independent seed. Repeat for more seeds.")
    p.add_argument("--validate-every", type=int, help="Check the target every N updates and at the step limit.")
    p.add_argument("--length-cycle", help="Repeat these comma-separated actual sequence lengths from 1 through 128.")
    p.add_argument("--prefix-probes", action="store_true",
                   help="Benchmark the original contiguous prefix and median estimate on a variable-length auto job.")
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
    p.add_argument("--cpu-competition", nargs=3, type=int, metavar=("WORKERS", "AFTER", "THROUGH"),
                   help="Start bounded CPU work after one validation and stop at another. Single host, 120 s limit.")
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
    if args.spawn_single and (args.mode != "cluster" or args.device_policy != "auto"
                              or args.num_nodes != 1 or args.make_fixture):
        p.error("--spawn-single requires single-host cluster mode and --device-policy auto")
    if args.preview_devices and (args.device_policy != "auto" or args.mode != "cluster"
                                 or args.num_nodes != 1 or args.make_fixture):
        p.error("--preview-devices requires single-host cluster mode and --device-policy auto")
    if args.explain_selection and (args.device_policy != "auto" or args.mode != "cluster" or args.make_fixture):
        p.error("--explain-selection requires --mode cluster --device-policy auto and a training run")
    if args.prefix_probes and (args.mode != "cluster" or args.device_policy != "auto" or not args.length_cycle):
        p.error("--prefix-probes requires --mode cluster --device-policy auto and --length-cycle")
    if (args.target_loss is None) != (args.validate_every is None):
        p.error("Use --target-loss and --validate-every together")
    if args.target_loss is not None:
        if not math.isfinite(args.target_loss) or args.target_loss < 0 or args.validate_every < 1:
            p.error("--target-loss must be finite and nonnegative and --validate-every must be positive")
        if args.make_fixture:
            p.error("Quality targets apply to training, not --make-fixture")
    if args.cpu_competition:
        from benchmarks._training_load import validate_interval
        if args.num_nodes != 1 or args.mode == "hybrid":
            p.error("--cpu-competition requires single-host native or cluster mode")
        try:
            validate_interval(*args.cpu_competition, args.validate_every, args.steps)
        except ValueError as exc:
            p.error(str(exc))
    if args.expected_steps is not None or args.prior_quality is not None:
        if args.target_loss is None or args.device_policy != "auto" or args.fixed_ranks is not None:
            p.error("Step estimates require --target-loss and --device-policy auto without --fixed-ranks")
        if args.expected_steps is not None and not min(args.validate_every, args.steps) <= args.expected_steps <= args.steps:
            p.error("--expected-steps must be between the first validation and --steps")
        if args.prior_quality and (args.num_nodes != 1 or args.length_cycle or not args.fixture):
            p.error("--prior-quality requires a single host and a fixed-length --fixture")
    if args.native_operators and args.mode != "native":
        p.error("--native-operators requires --mode native")
    if args.trace_phases and (args.num_nodes != 1 or args.make_fixture):
        p.error("--trace-phases requires single-host training")
    if args.trace_startup and (not args.trace_phases or args.mode == "hybrid" or args.rank is not None):
        p.error("--trace-startup requires --trace-phases and a native or cluster launcher")
    if args.history_dir is not None:
        if not args.history_dir.strip():
            p.error("--history-dir requires a nonempty directory")
        args.history_dir = Path(args.history_dir)
    selection_options = (args.selection_cache, args.history_dir, args.max_age_seconds, args.expected_runs,
                         args.probe_budget_seconds, args.max_candidates, args.link_profile, args.fixed_ranks, args.probe_cost_seconds,
                         args.saving_per_run_seconds, args.probe_forecast_tolerance_seconds,
                         args.probe_repeats, args.probe_window_steps, args.trace_probe_steps, args.probe_payback)
    if args.device_policy != "auto" and (args.calibrate or args.check_links or args.check_cpu_load or args.guard_probe_budget
                                         or args.accelerator_primary or any(v is not None for v in selection_options)):
        p.error("Selection settings require --device-policy auto")
    if args.probe_repeats is None:
        args.probe_repeats = PROBE_REPEATS
    if args.probe_window_steps is None:
        args.probe_window_steps = 1
    if not 3 <= args.probe_repeats <= 100:
        p.error("--probe-repeats must be between 3 and 100")
    window = args.probe_window_steps
    if window < 1 or args.probe_repeats % window or args.probe_repeats // window < 3:
        p.error("--probe-window-steps must divide --probe-repeats into at least three full windows")
    if window > 1 and args.length_cycle is not None:
        p.error("--probe-window-steps above 1 cannot be combined with --length-cycle")
    if args.trace_probe_steps is not None and args.num_nodes != 1:
        p.error("--trace-probe-steps requires a single host")
    if args.max_age_seconds is not None:
        if not 0 < args.max_age_seconds < 1e20:
            p.error("--max-age-seconds must be finite, positive and below 1e20")
        if args.node_rank == 0 and args.history_dir is None and args.selection_cache is None:
            p.error("--max-age-seconds requires --history-dir or --selection-cache on node zero")
    if args.probe_payback in ("median", "eligible", "robust", "observed") and args.node_rank == 0 and args.history_dir is None:
        p.error(f"--probe-payback {args.probe_payback} requires --history-dir on node zero")
    if args.reuse_first_batch and args.history_dir is None:
        p.error("--reuse-first-batch requires --history-dir")
    if args.reuse_calibrations and args.history_dir is None:
        p.error("--reuse-calibrations requires --history-dir")
    if args.require_calibration_agreement and args.history_dir is None:
        p.error("--require-calibration-agreement requires --history-dir")
    if args.require_calibration_agreement and args.calibrate:
        p.error("--require-calibration-agreement cannot be combined with --calibrate")
    if args.fixed_ranks is not None:
        if min(args.fixed_ranks) < 0 or len(set(args.fixed_ranks)) != len(args.fixed_ranks):
            p.error("--fixed-ranks requires distinct nonnegative integers")
        if args.calibrate:
            p.error("--fixed-ranks cannot be combined with --calibrate")
        if args.accelerator_primary:
            p.error("--fixed-ranks cannot be combined with --accelerator-primary")
        if args.probe_payback is not None:
            p.error("--fixed-ranks cannot be combined with --probe-payback")
    if args.expected_runs is not None and not 1 <= args.expected_runs <= 2**31 - 1:
        p.error("--expected-runs must be a positive integer")
    if args.probe_budget_seconds is not None and not 0 <= args.probe_budget_seconds < 1e20:
        p.error("--probe-budget-seconds must be finite and nonnegative")
    if args.guard_probe_budget and args.probe_budget_seconds is None:
        p.error("--guard-probe-budget requires --probe-budget-seconds")
    tolerance = args.probe_forecast_tolerance_seconds
    if tolerance is not None and not 0 <= tolerance < 1e20:
        p.error("--probe-forecast-tolerance-seconds must be finite and nonnegative")
    if tolerance and not args.guard_probe_budget:
        p.error("Positive --probe-forecast-tolerance-seconds requires --guard-probe-budget")
    if tolerance and tolerance > args.probe_budget_seconds:
        p.error("--probe-forecast-tolerance-seconds must not exceed --probe-budget-seconds")
    if args.calibrate and args.probe_budget_seconds == 0:
        p.error("--calibrate cannot be combined with a zero probe budget")
    if any(v is not None and not 0 <= v < 1e20 for v in (args.probe_cost_seconds, args.saving_per_run_seconds)):
        p.error("Cost and savings estimates must be finite and nonnegative")
    if args.saving_per_run_seconds is not None and args.probe_cost_seconds is None:
        p.error("--saving-per-run-seconds requires --probe-cost-seconds")
    if args.max_candidates is not None and args.max_candidates < 2:
        p.error("--max-candidates must be at least two")
    if args.device_policy == "auto" and (args.mode != "cluster" or args.make_fixture or args.verify_physical_hosts
                                         or args.expect_devices or args.cuda_bulk_gradients or args.cpu_thread_change):
        p.error("Auto selection requires cluster mode without a fixed roster, CPU thread changes or CUDA bulk upload")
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
        if not args.preview_devices and args.node_rank == 0 and (not args.output or args.output.exists()):
            p.error("Node 0 requires a new --output path")
        if args.microbatches is not None:
            try:
                args.microbatches = [int(value) for value in args.microbatches.split(",")]
            except ValueError as exc:
                p.error(str(exc))
            if min(args.microbatches) < 1:
                p.error("Microbatch caps must be positive")
        options = {}
        if args.device_policy == "auto":
            if args.prior_quality:
                from benchmarks.quality_prior import estimate
                try:
                    args.quality_prior = estimate(args, args.prior_quality)
                except (OSError, ValueError, RuntimeError) as exc:
                    p.error(str(exc))
                args.expected_steps = args.quality_prior["expected_steps"]
                args.prior_quality = None  # Workers need only the sanitized evidence.
            options["device_selection"] = _selection_policy(args)
        if args.auto_cpu_threads and sys.platform.startswith("linux"):
            import inspect
            if "cpu_thread_budget" in inspect.signature(launch_cluster).parameters:
                options["cpu_thread_budget"] = args.cpu_threads
        if args.preview_devices:
            from forest_p.cluster import preview_devices
            report = preview_devices(**options)
            if getattr(args, "quality_prior", None):
                report["quality_prior"] = args.quality_prior
            print(json.dumps(report, allow_nan=False))
            return
        if args.trace_probe_steps is not None:
            folder = args.trace_probe_steps.resolve()
            files = [args.output.resolve()]
            if args.trace_startup:
                files.append(Path(str(args.output) + ".startup.json").resolve())
            directories = [d.resolve() for d in (args.history_dir, args.selection_cache) if d is not None]
            if any(path == folder or path in folder.parents or folder in path.parents for path in files + directories):
                p.error("--trace-probe-steps must be separate from training outputs, history and cache")
            args.trace_probe_steps.mkdir(mode=0o700, parents=True, exist_ok=False)
        with _trace_launch(args), ExitStack() as stack:
            worker_args = args
            if args.node_rank == 0 and (args.history_dir is not None or args.explain_selection):
                # Rank zero finishes before the coordinator finalizes timings,
                # checks load and commits history. Stage metrics until launch succeeds.
                temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="forest-p-metrics-"))
                worker_args = argparse.Namespace(**vars(args))
                worker_args.output = Path(temp) / "metrics.json"
                worker_args._defer_publication = True
            membership = launch_cluster(cluster_worker, node_rank=args.node_rank, num_nodes=args.num_nodes,
                                        master_addr=args.master_addr, master_port=args.master_port, args=(worker_args,),
                                        prefix=args.store_prefix or "decoder", timeout_seconds=args.timeout, **options)
            if worker_args is not args:
                result = json.loads(worker_args.output.read_bytes())
                result["device_selection"] = dict(membership.selection)
                receipt = result["device_selection"].pop("history_write", None)
                if receipt is not None:  # Older installed launchers have no receipt.
                    result["history_write"] = receipt
                _publish_result(args.output, result)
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
        with _trace_launch(args):
            launch(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
