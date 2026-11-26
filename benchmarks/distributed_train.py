"""A torchrun worker for Tiny Shakespeare DDP and DeepSpeed ZeRO-2 training."""

import argparse
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch
from torch import distributed as dist
from torch.nn import functional as F

from benchmarks.tiny_decoder import BATCH, LENGTH, LR, Corpus, TinyDecoder
from benchmarks.train import CORPUS_SHA, checked_data
from forest_p import backend_info
from forest_p.distributed import distributed_session


def rank_zero(session, action):
    """Publish an I/O result or error to every rank before the next collective."""
    message = [None]
    if session.rank == 0:
        try:
            message[0] = (True, action())
        except (OSError, ValueError, RuntimeError) as exc:
            message[0] = (False, str(exc))
    dist.broadcast_object_list(message)
    success, value = message[0]
    if not success:
        raise RuntimeError(value)
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_checkpoint(path, session, model, engine, optimizer, generator, config, step):
    def staging():
        if path.exists():
            raise ValueError(f"Checkpoint destination already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent)

    stage = Path(rank_zero(session, staging))
    state = {"generator": generator.get_state(), "cpu_rng": torch.get_rng_state()}
    if session.device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(session.device)
    def require_all(action):
        error = None
        try:
            action()
        except (OSError, RuntimeError) as exc:
            error = f"rank {session.rank}: {exc}"
        errors = [None] * session.world_size
        dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("Checkpoint write failed: " + ", ".join(e for e in errors if e))

    try:
        require_all(lambda: torch.save(state, stage / f"rank-{session.rank}.pt"))
        if config["engine"] == "zero2":
            require_all(lambda: engine.save_checkpoint(str(stage), tag="zero2", save_latest=False))
        else:
            rank_zero(session, lambda: torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()},
                                                  stage / "training.pt"))

        def publish():
            write_json(stage / "manifest.json", dict(config=config, step=step))
            stage.rename(path)
        rank_zero(session, publish)
    except (OSError, RuntimeError):
        rank_zero(session, lambda: shutil.rmtree(stage, ignore_errors=True))
        raise


def restore(path, session, model, engine, optimizer, generator, config):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != config:
        raise ValueError("Checkpoint engine, precision, world size or workload does not match this job.")
    if config["engine"] == "zero2":
        loaded, _ = engine.load_checkpoint(str(path), tag="zero2")
        if loaded is None:
            raise RuntimeError("DeepSpeed could not restore the ZeRO-2 checkpoint.")
    else:
        train = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(train["model"])
        optimizer.load_state_dict(train["optimizer"])
    state = torch.load(path / f"rank-{session.rank}.pt", map_location="cpu", weights_only=True)
    generator.set_state(state["generator"])
    torch.set_rng_state(state["cpu_rng"])
    if session.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], session.device)
    return manifest["step"]


def prepare_engine(args, session, model, optimizer, dtype):
    if args.engine == "ddp":
        return session.wrap(model)
    if session.device.type != "cuda" or session.backend != "nccl":
        raise RuntimeError("DeepSpeed ZeRO-2 comparison requires CUDA and an NCCL process group.")
    try:
        import deepspeed
    except ImportError as exc:
        raise RuntimeError("Install DeepSpeed in this CUDA environment for ZeRO-2.") from exc
    # Both engines use FP32 master parameters and PyTorch autocast in the model.
    config = {"train_batch_size": args.global_batch, "gradient_accumulation_steps": 1,
              "train_micro_batch_size_per_gpu": args.global_batch // session.world_size,
              "zero_optimization": {"stage": 2}, "zero_allow_untested_optimizer": True,
              "communication_data_type": "fp32",
              "torch_autocast": {"enabled": dtype == torch.bfloat16, "dtype": "bfloat16",
                                 "lower_precision_safe_modules": []},
              "steps_per_print": 1000000}
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config,
                                           dist_init_required=False)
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


@torch.no_grad()
def validation(model, session, corpus, dtype):
    model.eval()
    total = len(corpus.valid) - 1
    losses = []
    local_n = 0
    # The final padded chunk uses the same context boundaries as the single-device benchmark.
    chunk = BATCH * LENGTH
    for start in range(session.rank * chunk, total, session.world_size * chunk):
        n = min(total - start, chunk)
        x = F.pad(corpus.valid[start:start+n], (0, chunk-n)).reshape(BATCH, LENGTH).to(session.device)
        y = F.pad(corpus.valid[start+1:start+n+1], (0, chunk-n), value=-100).to(session.device)
        with autocast(session.device, dtype):
            logits = model(x)
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), y, reduction="sum").double())
        local_n += n
    loss_sum = torch.stack(losses).sum() if losses else torch.zeros((), device=session.device, dtype=torch.float64)
    counts = torch.stack((loss_sum, loss_sum.new_tensor(local_n)))
    dist.all_reduce(counts)
    return (counts[0] / counts[1]).item()


def synchronized_time(session):
    if session.device.type == "cuda":
        torch.cuda.synchronize(session.device)
    dist.barrier()
    return time.perf_counter()


def run(args, session, origin):
    device = session.device
    if args.global_batch < 1 or args.global_batch % session.world_size:
        raise ValueError("Global batch must be positive and divisible by world size.")
    enabled = args.forest == "on"
    if enabled and device.type == "cuda" and not backend_info(device)["device_supported"]:
        raise RuntimeError(backend_info(device)["reason"])
    dtype = torch.float32
    if device.type == "cuda" and args.precision != "fp32":
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        all_support = torch.tensor(int(native_bf16), device=device)
        dist.all_reduce(all_support, op=dist.ReduceOp.MIN)
        if all_support.item():
            dtype = torch.bfloat16
    corpus = Corpus(checked_data(args.data.read_bytes()))
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    model = TinyDecoder(len(corpus.alphabet), enabled=enabled, activation_dtype=dtype).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, fused=device.type == "cuda")
    engine = prepare_engine(args, session, model, optimizer, dtype)
    config = dict(engine=args.engine, world_size=session.world_size, global_batch=args.global_batch,
                  device=device.type, dtype=str(dtype), sha256=CORPUS_SHA, seed=args.seed, format=1)
    start = restore(args.resume, session, model, engine, optimizer, generator, config) if args.resume else 0
    if start >= args.steps:
        raise ValueError("--steps is the final absolute step and must exceed the restored step.")
    result = dict(config, forest=enabled, steps=args.steps, backend=session.backend, start_step=start,
                  torch_version=str(torch.__version__), deepspeed=version("deepspeed") if args.engine == "zero2" else None,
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
