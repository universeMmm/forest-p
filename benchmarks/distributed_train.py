"""A torchrun worker for Tiny Shakespeare DDP and DeepSpeed ZeRO-2 training."""

import argparse
from contextlib import nullcontext, suppress
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from uuid import uuid4

import torch
from torch import distributed as dist
from torch.nn import functional as F

from benchmarks.report import write_json_atomic
from benchmarks.tiny_decoder import BATCH, LENGTH, LR, Corpus, TinyDecoder
from benchmarks.train import CORPUS_SHA, checked_data
from forest_p import backend_info
from forest_p.distributed import distributed_session


def rank_zero(session, action):
    """Publish the leader's action result or ordinary failure to every rank."""
    message = [None]
    if session.rank == 0:
        try:
            message[0] = (True, action())
        except Exception as exc:
            message[0] = (False, str(exc))
    dist.broadcast_object_list(message)
    success, value = message[0]
    if not success:
        raise RuntimeError(value)
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, value, trailing_newline=True, indent=2)


class _CollectiveActionError(RuntimeError):
    """The group received an action failure from at least one participating rank."""


def _require_all(session, action, failure, *, preserve_value_error=False):
    """Share whether an action succeeded while keeping its result local."""
    result, error = None, None
    try:
        result = action()
    except Exception as exc:
        error = (type(exc) is ValueError, f"rank {session.rank}: {exc}")
    errors = [None] * session.world_size
    dist.all_gather_object(errors, error)
    rejected = [error for error in errors if error is not None]
    if rejected:
        kind = (ValueError if preserve_value_error and all(value_error for value_error, _ in rejected)
                else _CollectiveActionError)
        raise kind(failure + ": " + ", ".join(message for _, message in rejected))
    return result


def _rng_state(session, generator):
    state = {"generator": generator.get_state(), "cpu_rng": torch.get_rng_state()}
    if session.device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(session.device)
    return state


def _file_digest(handle):
    digest = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _snapshot_on_cpu(state):
    """Own the rollback state without duplicating tensors on the training device."""
    copies, seen = {}, set()
    pending = [state]
    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        if isinstance(value, torch.Tensor):
            copies[identity] = value.detach().to(device="cpu", copy=True)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return deepcopy(state, copies)


def save_checkpoint(path, session, model, engine, optimizer, generator, config, step):
    def staging():
        if path.exists():
            raise ValueError(f"Checkpoint destination already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent)

    stage = Path(rank_zero(session, staging))

    def write_rank():
        destination = stage / f"rank-{session.rank}.pt"
        torch.save(_rng_state(session, generator), destination)
        with destination.open("rb") as handle:
            return _file_digest(handle)

    def write_training():
        destination = stage / "training.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, destination)
        with destination.open("rb") as handle:
            return _file_digest(handle)

    try:
        rank_digest = _require_all(session, write_rank, "Checkpoint write failed")
        rank_rng_digests = [None] * session.world_size
        dist.all_gather_object(rank_rng_digests, rank_digest)
        training_digest = None
        if config["engine"] == "zero2":
            _require_all(session, lambda: engine.save_checkpoint(str(stage), tag="zero2", save_latest=False),
                         "Checkpoint write failed")
        else:
            training_digest = rank_zero(session, write_training)

        def publish():
            manifest = dict(config=config, step=step, checkpoint_id=uuid4().hex, rank_rng_sha256=rank_rng_digests)
            if training_digest is not None:
                manifest["training_sha256"] = training_digest
            write_json(stage / "manifest.json", manifest)
            stage.rename(path)
        rank_zero(session, publish)
    except (OSError, RuntimeError):
        rank_zero(session, lambda: shutil.rmtree(stage, ignore_errors=True))
        raise


def restore(path, session, model, engine, optimizer, generator, config, *, shared_sampler=False):
    def read():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest["config"] != config:
            raise ValueError("Checkpoint engine, precision, world size or workload does not match this job.")
        step = manifest["step"]
        if type(step) is not int or step < 0:
            raise RuntimeError("Checkpoint step must be a nonnegative integer.")
        checkpoint_id = manifest.get("checkpoint_id")
        if checkpoint_id is not None and (type(checkpoint_id) is not str or not checkpoint_id):
            raise RuntimeError("Checkpoint ID must be a nonempty string.")
        rank_rng_digests = manifest.get("rank_rng_sha256")
        if "rank_rng_sha256" in manifest and (
            not isinstance(rank_rng_digests, list) or len(rank_rng_digests) != session.world_size
            or any(not isinstance(digest, str) or len(digest) != 64 for digest in rank_rng_digests)
        ):
            raise RuntimeError("Invalid checkpoint rank RNG digests.")
        rank_file = path / f"rank-{session.rank}.pt"
        with rank_file.open("rb") as handle:
            if rank_rng_digests is not None:
                if _file_digest(handle) != rank_rng_digests[session.rank]:
                    raise RuntimeError(f"Checkpoint rank RNG payload does not match its manifest: {rank_file}")
                handle.seek(0)
            state = torch.load(handle, map_location="cpu", weights_only=True)
        devices = {"generator": generator.device, "cpu_rng": "cpu"}
        if session.device.type == "cuda":
            devices["cuda_rng"] = session.device
        for key, device in devices.items():
            try:
                torch.Generator(device=device).set_state(state[key])
            except (KeyError, RuntimeError, TypeError) as exc:
                raise RuntimeError(f"Invalid {key} state in {rank_file}: {exc}") from exc
        training, training_digest = None, None
        if config["engine"] != "zero2":
            training_file = path / "training.pt"
            with training_file.open("rb") as handle:
                training_digest = _file_digest(handle)
                if "training_sha256" in manifest and manifest["training_sha256"] != training_digest:
                    raise RuntimeError(f"Checkpoint training payload does not match its manifest: {training_file}")
                handle.seek(0)
                train = torch.load(handle, map_location="cpu", weights_only=True)
            training = train["model"], train["optimizer"]
        # Benchmark ranks regenerate the same global batch before taking their slices.
        sampler = sha256(bytes(state["generator"].tolist())).digest() if shared_sampler else None
        return (step, checkpoint_id, sampler, training_digest, rank_rng_digests), state, training

    # Every rank must be able to read its checkpoint before any rank mutates live state.
    identity, state, training = _require_all(
        session, read, "Checkpoint read failed", preserve_value_error=True,
    )
    step, checkpoint_id, sampler, training_digest, rank_rng_digests = identity
    identities = [None] * session.world_size
    dist.all_gather_object(identities, identity)
    if any(report[:2] != (step, checkpoint_id) for report in identities):
        details = ", ".join(f"rank {rank} step {rank_step} ({rank_id or 'legacy'})"
                            for rank, (rank_step, rank_id, *_) in enumerate(identities))
        raise RuntimeError(f"Checkpoint manifests differ across ranks ({details})")
    if any(rank_sampler != sampler for _, _, rank_sampler, _, _ in identities):
        raise RuntimeError("Checkpoint shared sampler state differs across ranks.")
    if any(rank_digest != training_digest for _, _, _, rank_digest, _ in identities):
        raise RuntimeError("Checkpoint training payload differs across ranks.")
    if any(rank_digests != rank_rng_digests for _, _, _, _, rank_digests in identities):
        raise RuntimeError("Checkpoint rank RNG digests differ across ranks.")

    def apply_rng(saved_rng):
        generator.set_state(saved_rng["generator"])
        torch.set_rng_state(saved_rng["cpu_rng"])
        if session.device.type == "cuda":
            torch.cuda.set_rng_state(saved_rng["cuda_rng"], session.device)

    if config["engine"] == "zero2":
        def apply_zero2():
            loaded, _ = engine.load_checkpoint(str(path), tag="zero2")
            if loaded is None:
                raise RuntimeError("DeepSpeed could not restore the ZeRO-2 checkpoint.")
            apply_rng(state)

        _require_all(session, apply_zero2, "Checkpoint restore failed")
        return step

    def snapshot():
        return _snapshot_on_cpu((model.state_dict(), optimizer.state_dict())), _rng_state(session, generator)

    def apply_training(saved_training, saved_rng):
        model_state, optimizer_state = saved_training
        model.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)
        apply_rng(saved_rng)

    backup_training, backup_rng = _require_all(session, snapshot, "Could not snapshot live training state")

    def rollback():
        apply_training(backup_training, backup_rng)

    try:
        _require_all(session, lambda: apply_training(training, state), "Checkpoint restore failed")
    except Exception as failure:
        try:
            if isinstance(failure, _CollectiveActionError):
                _require_all(session, rollback, "Checkpoint rollback failed")
            else:
                # The status collective itself failed. Restore locally without another collective.
                rollback()
        except Exception as rollback_failure:
            raise RuntimeError(f"{failure}. Could not restore the live state ({rollback_failure}).") from failure
        raise
    return step


def prepare_engine(args, session, model, optimizer, dtype):
    if args.engine == "ddp":
        return session.wrap(model)

    def load_initializer():
        if session.device.type != "cuda" or session.backend != "nccl":
            raise RuntimeError("DeepSpeed ZeRO-2 comparison requires CUDA and an NCCL process group.")
        try:
            import deepspeed
        except ImportError as exc:
            raise RuntimeError("Install DeepSpeed in this CUDA environment for ZeRO-2.") from exc
        initialize = getattr(deepspeed, "initialize", None)
        if not callable(initialize):
            raise RuntimeError("DeepSpeed does not provide a callable initialize().")
        return initialize

    # Confirm every rank can load DeepSpeed before it enters engine collectives.
    initialize = (load_initializer() if session.world_size == 1 else
                  _require_all(session, load_initializer, "DeepSpeed setup failed"))
    # Both engines use FP32 master parameters and PyTorch autocast in the model.
    config = {"train_batch_size": args.global_batch, "gradient_accumulation_steps": 1,
              "train_micro_batch_size_per_gpu": args.global_batch // session.world_size,
              "zero_optimization": {"stage": 2}, "zero_allow_untested_optimizer": True,
              "communication_data_type": "fp32",
              "torch_autocast": {"enabled": dtype == torch.bfloat16, "dtype": "bfloat16",
                                 "lower_precision_safe_modules": []},
              "steps_per_print": 1000000}
    engine, _, _, _ = initialize(model=model, optimizer=optimizer, config=config, dist_init_required=False)
    return engine


def autocast(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype != torch.float32 else nullcontext()


def training_step(args, session, corpus, generator, engine, optimizer, dtype):
    # All ranks draw the same global batch, then each rank processes a disjoint slice.
    starts = torch.randint(len(corpus.train) - LENGTH, (args.global_batch,), generator=generator)
    local_starts = starts.chunk(session.world_size)[session.rank]
    tokens = corpus.train[local_starts[:, None] + corpus.offsets].to(session.device)
    engine.train()
    if args.engine == "ddp":
        optimizer.zero_grad(set_to_none=True)
    with autocast(session.device, dtype):
        logits = engine(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
    if args.engine == "zero2":
        engine.backward(loss)
        engine.step()
    else:
        loss.backward()
        optimizer.step()


def _local_validation_counts(model, session, corpus, dtype):
    model.eval()
    valid = corpus.valid
    losses = []
    local_n = 0
    # The final padded chunk uses the same context boundaries as the single-device benchmark.
    chunk = BATCH * LENGTH
    starts = range(session.rank * chunk, len(valid) - 1, session.world_size * chunk)
    # Include each chunk's last target once and upload the rank's chunks together.
    packets = [valid[start:start + chunk + 1] for start in starts]
    if packets and valid.device != session.device:
        sizes = [len(packet) for packet in packets]
        packets = torch.cat(packets).to(session.device).split(sizes)
    for packet in packets:
        n = len(packet) - 1
        x, y = packet[:-1], packet[1:]
        if n < chunk:
            x = F.pad(x, (0, chunk - n))
            y = F.pad(y, (0, chunk - n), value=-100)
        with autocast(session.device, dtype):
            logits = model(x.reshape(BATCH, LENGTH))
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), y, reduction="sum"))
        local_n += n
    loss_sum = (torch.stack(losses).double().sum() if losses
                else torch.zeros((), device=session.device, dtype=torch.float64))
    return torch.stack((loss_sum, loss_sum.new_tensor(local_n)))


@torch.no_grad()
def validation(model, session, corpus, dtype):
    def evaluate_shard():
        return _local_validation_counts(model, session, corpus, dtype)

    counts = (evaluate_shard() if session.world_size == 1 else
              _require_all(session, evaluate_shard, "Validation failed"))
    dist.all_reduce(counts)
    loss = (counts[0] / counts[1]).item()
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite validation loss ({loss}).")
    return loss


def synchronized_time(session):
    if session.device.type == "cuda":
        torch.cuda.synchronize(session.device)
    dist.barrier()
    return time.perf_counter()


def _check_training_options(args, session):
    options = dict(device=session.device.type, engine=args.engine, forest=args.forest, precision=args.precision,
                   steps=args.steps, warmup=args.warmup, global_batch=args.global_batch, seed=args.seed,
                   probe=args.probe, resume=bool(args.resume), save=bool(args.save),
                   output=bool(getattr(args, "output", None)))
    # Paths may be different local copies. The presence of an option controls which collectives run.
    observed = [None] * session.world_size
    dist.all_gather_object(observed, options)
    differences = []
    for name, first in observed[0].items():
        if any(row[name] != first for row in observed[1:]):
            ranks = ", ".join(f"rank {rank}={row[name]!r}" for rank, row in enumerate(observed))
            differences.append(f"--{name.replace('_', '-')} ({ranks})")
    if differences:
        raise ValueError("Workers disagree on distributed training options " + ", ".join(differences))


def run(args, session, origin):
    device = session.device
    enabled = args.forest == "on"
    check_bf16 = device.type == "cuda" and args.precision != "fp32"

    def preflight():
        if args.global_batch < 1 or args.global_batch % session.world_size:
            raise ValueError("Global batch must be positive and divisible by world size.")
        if enabled and device.type == "cuda":
            support = backend_info(device)
            if not support["device_supported"]:
                raise RuntimeError(support["reason"])
        corpus = Corpus(checked_data(args.data.read_bytes()))
        native_bf16 = (check_bf16 and torch.cuda.get_device_capability(device)[0] >= 8
                       and torch.cuda.is_bf16_supported())
        return corpus, native_bf16

    # A bad rank-local corpus or device must fail all ranks before model initialization.
    if session.world_size == 1:
        corpus, native_bf16 = preflight()
    else:
        corpus, native_bf16 = _require_all(session, preflight, "Training startup failed", preserve_value_error=True)
        _check_training_options(args, session)

    dtype = torch.float32
    if check_bf16:
        all_support = torch.tensor(int(native_bf16), device=device)
        dist.all_reduce(all_support, op=dist.ReduceOp.MIN)
        if all_support.item():
            dtype = torch.bfloat16

    def initialize_training_state():
        torch.manual_seed(args.seed)
        generator = torch.Generator().manual_seed(args.seed + 1)
        model = TinyDecoder(len(corpus.alphabet), enabled=enabled, activation_dtype=dtype).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, fused=device.type == "cuda")
        return model, optimizer, generator

    # A local allocation can fail before the distributed engine enters its own collectives.
    if session.world_size == 1:
        model, optimizer, generator = initialize_training_state()
    else:
        model, optimizer, generator = _require_all(session, initialize_training_state, "Training setup failed")
    engine = prepare_engine(args, session, model, optimizer, dtype)
    config = dict(engine=args.engine, world_size=session.world_size, global_batch=args.global_batch,
                  device=device.type, dtype=str(dtype), sha256=CORPUS_SHA, seed=args.seed, format=1)
    start = restore(args.resume, session, model, engine, optimizer, generator, config,
                    shared_sampler=True) if args.resume else 0
    if start >= args.steps:
        raise ValueError("--steps is the final absolute step and must exceed the restored step.")
    deepspeed_version = None
    if args.engine == "zero2":
        with suppress(PackageNotFoundError):  # A vendored DeepSpeed module can lack distribution metadata.
            deepspeed_version = version("deepspeed")
    result = dict(config, forest=enabled, steps=args.steps, backend=session.backend, start_step=start,
                  torch_version=str(torch.__version__), deepspeed=deepspeed_version,
                  cuda=torch.version.cuda, cpu_threads=torch.get_num_threads(), target_loss=2.50)
    if args.probe:
        if device.type != "cuda":
            raise ValueError("Device kernel profiling requires CUDA.")
        from torch.profiler import ProfilerActivity
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as events:
            training_step(args, session, corpus, generator, engine, optimizer, dtype)
            torch.cuda.synchronize(device)
        names = {e.name for e in events.events() if e.device_type == torch.autograd.DeviceType.CUDA}
        hits = [any(key in name for name in names) for key in ("residual_rms_forward", "residual_rms_backward")]
        if not names or any(hit != enabled for hit in hits):
            raise RuntimeError(f"CUDA profiler did not verify the expected forward/backward kernels: {hits}")
        return dict(result, probe=True, kernels=sorted(names))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    target_s = None
    curve = []
    seconds = 0.0
    warmup = min(args.warmup, args.steps - start - 1)
    begin = synchronized_time(session)
    for step in range(start + 1, args.steps + 1):
        training_step(args, session, corpus, generator, engine, optimizer, dtype)
        warm_end = step == start + warmup
        if step % 25 == 0 or step == args.steps:
            finish = synchronized_time(session)
            if step > start + warmup:
                seconds += finish - begin
            val = validation(model, session, corpus, dtype)
            begin = synchronized_time(session)
            curve.append(dict(step=step, loss=val, elapsed_s=begin-origin))
            if val <= 2.50 and target_s is None:
                target_s = begin - origin
        elif warm_end:
            begin = synchronized_time(session)
    # Use the slowest rank's measured duration. All global tokens are counted once.
    max_metrics = torch.tensor([seconds, torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0],
                               dtype=torch.float64, device=device)
    dist.all_reduce(max_metrics, op=dist.ReduceOp.MAX)
    seconds, peak = max_metrics.tolist()
    work = (args.steps - start - warmup) * args.global_batch * LENGTH
    if args.save:
        save_checkpoint(args.save, session, model, engine, optimizer, generator, config, args.steps)
    per_rank = work / seconds / session.world_size
    return dict(result, tokens_s=work/seconds, tokens_per_rank_s=per_rank,
                tokens_per_gpu_s=per_rank if device.type == "cuda" else None,
                peak_bytes=int(peak) if device.type == "cuda" else None, validation=curve,
                validation_loss=val, elapsed_s=curve[-1]["elapsed_s"], work_tokens=work,
                target_s=target_s, warmup_steps=warmup)


def main(argv=None):
    origin = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--engine", choices=("ddp", "zero2"), default="ddp")
    p.add_argument("--forest", choices=("on", "off"), default="off")
    p.add_argument("--precision", choices=("auto", "fp32"), default="auto")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--global-batch", type=int, default=BATCH)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--origin", type=float, help="monotonic launch time on the same host")
    p.add_argument("--rendezvous-file", type=Path, help="fresh shared file for local spawned workers")
    args = p.parse_args(argv)
    if args.steps <= 0 or args.warmup < 0:
        p.error("steps must be positive and warmup must be nonnegative")
    with distributed_session(args.device, rendezvous_file=args.rendezvous_file) as session:
        result = run(args, session, args.origin if args.origin is not None else origin)
        if args.output:
            rank_zero(session, lambda: write_json(args.output, result))
        if session.rank == 0:
            print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
