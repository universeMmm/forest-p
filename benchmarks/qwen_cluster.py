"""Offline Qwen2/2.5 Q/V rank-8 LoRA, one explicit device per node.

Run from the checkout with forest-p[lora] installed. All participants load the
same local safetensors, tokenizer and documents. No model code is downloaded.

  python benchmarks/qwen_cluster.py --model-dir MODEL --devices cpu --output single.json
  python benchmarks/qwen_cluster.py --model-dir MODEL --mode local-pair --devices mps cpu --output pair.json

For two trusted hosts use --mode physical --devices mps cuda:0 --node-rank 0
--master-addr ADDRESS --master-port PORT --prefix FRESH_NAME --output root.json.
On the other host change the rank to 1, and the local paths as needed. The
order of --devices is identical on both hosts. Use a private, trusted network.
For a separately established reverse SSH forward, pass --ssh-tunnel instead
of --master-addr on both hosts. This binds the Store to IPv4 loopback only.
Physical checks use OS hostnames, not user-provided aliases or hardware attestation.
Add --preflight to check tokenized documents, settings, device access and
local weight files without building a model or opening checkpoints. To rehearse
both launch commands on one host use --preflight --mode loopback without --master-addr.

For recovery pass --checkpoint-dir DIR --checkpoint-interval 8 on all hosts.
Only rank 0 needs filesystem access to the directory. Restart with --resume
and a fresh launch prefix, using the desired total steps. If the helper is
unavailable, restart on the original root with --mode single --allow-shrink.
Use --save-adapter DIR on rank 0 to export the final adapter for inference.
"""
import time

_SCRIPT_START = time.perf_counter() if __name__ == "__main__" else None

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


def _tokens(rows):
    digest = sha256()
    for key, tensor in sorted(rows.items()):
        digest.update(_json((key, list(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _identity():
    return socket.gethostname().casefold().rstrip(".")


def _exchange(ctx, phase, receipt):
    # Every worker checks the same evidence before continuing.
    keys = [f"qwen/{phase}/{rank}" for rank in range(ctx.world_size)]
    ctx.store.set(keys[ctx.rank], _json(receipt))
    return [json.loads(ctx.store.get(key)) for key in keys]


def _verify_start(receipts, mode, devices, members):
    if len(receipts) != len(devices) or len(members) != len(devices):
        raise ValueError("Missing Qwen participant")
    for rank, (row, device, member) in enumerate(zip(receipts, devices, members, strict=True)):
        if ((row["rank"], row["node_rank"], row["device"]) != (rank, rank, device)
                or (member.rank, member.node_rank, member.device) != (rank, rank, device)):
            raise ValueError("Unexpected worker or device")
        if mode == "physical" and row["host_sha256"] != _digest(member.host):
            raise ValueError("Local host does not match its registration")
        if row.get("ssh_tunnel", False) is not receipts[0].get("ssh_tunnel", False):
            raise ValueError("Qwen participants disagree on SSH tunnel mode")
        for name in ("contract", "checkpoint"):
            first, other = receipts[0].get(name, {}), row.get(name, {})
            if _json(first) != _json(other):
                fields = sorted(key for key in first.keys() | other.keys()
                                if key not in first or key not in other or _json(first[key]) != _json(other[key]))
                raise ValueError(f"Qwen {name} settings disagree at rank {rank} ({', '.join(fields)})")
    if mode == "physical" and len({r["host_sha256"] for r in receipts}) != 2:
        raise ValueError("Physical mode requires distinct OS hostnames")
    if mode == "loopback" and len({r["host_sha256"] for r in receipts}) != 1:
        raise ValueError("Loopback rehearsal requires the same OS hostname")


def _check_weights(ctx, args, config):
    import torch
    from benchmarks.qwen_weights import fingerprint

    # Report a local failure to the other participant before leaving the Store.
    error = None
    phase = "device"
    try:
        if torch.ones(2, device=ctx.device, dtype=torch.float32).sum().item() != 2:
            raise ValueError("Device failed a small float32 sum")
        phase = "weights"
        result = dict(weights=fingerprint(args.model_dir, config))
    except Exception as exc:
        error = exc
        result = dict(failed=phase)
    rows = _exchange(ctx, "weights", result)
    for rank, row in enumerate(rows):
        if "failed" in row:
            raise ValueError(f"Qwen {row['failed']} preflight failed at rank {rank}") from error
    if any(_json(row) != _json(rows[0]) for row in rows):
        raise ValueError("Qwen weight files disagree across participants")
    return rows[0]["weights"]


def _checkpoint_key(contract):
    # Extending the step budget and removing a trailing worker are allowed.
    # CheckpointSession separately checks the frozen fingerprint, alias map,
    # device and host prefix, optimizer, torch version and microbatch caps.
    return _digest(["qwen-adamw-qv8-v1", {k: v for k, v in contract.items()
                                         if k not in ("steps", "devices", "mode")}])


def _verify_end(contract, workers, history, *, cursor=0):
    if len(workers) != len(contract["devices"]) or len(history) != contract["steps"]:
        raise ValueError("Incomplete training")
    if type(cursor) is not int or not 0 <= cursor <= len(history):
        raise ValueError("Invalid checkpoint cursor")
    for rank, worker in enumerate(workers):
        if (worker["rank"] != rank or worker["frozen_sha256"] != contract["frozen_sha256"]
                or worker["adapter_sha256"] != workers[0]["adapter_sha256"]
                or worker["adapter_sha256"] == contract["initial_adapter_sha256"]):
            raise ValueError("Frozen parameters changed or final adapters are unchanged or inconsistent")
        if (worker.get("resumed_from_step", 0) != cursor or len(worker["samples"]) != len(history) - cursor
                or len(worker["starts"]) != len(history) - cursor
                or worker["trajectory_sha256"] != workers[0]["trajectory_sha256"]):
            raise ValueError("Worker step receipts disagree")
    width = 2
    for index, row in enumerate(history):
        allocations = row["allocations"]
        if (not len(workers) <= len(allocations) <= width
                or any(type(n) is not int or n < 1 for n in allocations)
                or sum(allocations) != contract["batch_size"] or type(row["valid_tokens"]) is not int
                or row["valid_tokens"] <= 0 or not math.isfinite(row["loss"])):
            raise ValueError("Invalid recorded Qwen update")
        width = len(allocations)
        if index < cursor:
            continue  # The old partitions were committed by the previous workers.
        samples = [worker["samples"][index - cursor] for worker in workers]
        starts = [worker["starts"][index - cursor] for worker in workers]
        if (min(samples) < 1 or sum(samples) != contract["batch_size"] or samples != row["allocations"]
                or starts != [sum(samples[:r]) for r in range(len(workers))]):
            raise ValueError("A worker did not process its assigned shard")


class _Measured:
    """Decorate a cluster context after native transport negotiation."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.rank, self.device, self.membership = ctx.rank, ctx.device, ctx.membership
        self.meter = None

    def __getattr__(self, name):
        # Checkpoints use the same membership, store and trainer counter.
        return getattr(self.ctx, name)

    def trainer(self, *args, **kwargs):
        from benchmarks._payload_meter import PayloadMeter

        start = time.perf_counter()
        session = self.ctx.trainer(*args, **kwargs)
        self.init_seconds = time.perf_counter() - start
        if self.rank:
            self.meter = PayloadMeter(session.store, time_values=True)
            session.store = self.meter
        self.started = time.perf_counter()
        return session


def _worker(ctx, args, stage, factory=None):
    entered = time.perf_counter()
    import peft
    import torch
    import transformers

    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
    from forest_p.hf import causal_lm_loss, qv_lora
    from forest_p.training import Checkpoints, TrainingJob

    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    options = dict(local_files_only=True, trust_remote_code=False)
    config = (factory.config if factory is not None else
              transformers.AutoConfig.from_pretrained(args.model_dir, **options))
    if (config.model_type != "qwen2" or getattr(config, "quantization_config", None) is not None
            or config.max_position_embeddings < args.max_length
            or config.attention_dropout):
        raise ValueError("Expected unquantized local Qwen2/2.5 with sufficient context and no attention dropout")
    tokenizer = (factory.tokenizer() if factory is not None else
                 transformers.AutoTokenizer.from_pretrained(args.model_dir, **options))
    data, valid = [encode(p, tokenizer, args.max_length, config.vocab_size) for p in (args.train, args.validation)]
    rows = len(data["input_ids"])
    if args.epochs and args.epochs * rows != args.steps * args.batch_size:
        raise ValueError("Training row count changed since launch")
    model_config = config.to_dict()
    model_config.pop("_name_or_path", None)
    contract = dict(model=config.model_type, config_sha256=_digest(model_config), mode=args.mode,
                    devices=args.devices, train_sha256=_tokens(data), validation_sha256=_tokens(valid),
                    steps=args.steps, seed=args.seed, lr=args.lr, batch_size=args.batch_size,
                    max_length=args.max_length, lora_rank=8, alpha=16, targets=["q_proj", "v_proj"],
                    dtype="float32", transformers=transformers.__version__, peft=peft.__version__)
    check = getattr(args, "preflight", False)
    settings = dict(enabled=bool(args.checkpoint_dir), resume=args.resume,
                    interval=args.checkpoint_interval, allow_shrink=args.allow_shrink)
    start = dict(rank=ctx.rank, node_rank=ctx.node_rank, device=str(ctx.device),
                 host_sha256=_digest(_identity()), contract=contract, checkpoint=settings,
                 ssh_tunnel=getattr(args, "ssh_tunnel", False))
    if check or args.mode != "single":
        _verify_start(_exchange(ctx, "preflight", start), args.mode, args.devices, ctx.devices)
    if check:
        weights = _check_weights(ctx, args, config)
        if ctx.rank == 0:
            payload = dict(kind="qwen-preflight-v1", passed=True, contract=contract,
                           checkpoint=settings, weights=weights, physical_hosts_checked=args.mode == "physical",
                           transport="TCPStore" if args.mode in ("physical", "loopback") else "FileStore")
            stage.write_text(_json(payload), encoding="utf-8")
        return
    measured = _Measured(ctx)
    checkpoint = None
    if args.checkpoint_dir:
        checkpoint = Checkpoints(args.checkpoint_dir, _checkpoint_key(contract), interval=args.checkpoint_interval,
                                 resume=args.resume, allow_shrink=args.allow_shrink, omit_frozen=True)
    samples = [0] * args.steps
    starts = [None] * args.steps
    timings = {}

    def build():
        if factory is None:
            model = qv_lora(load_qwen_base(args.model_dir, config)).train()
        else:
            model = factory()
            adapter = model.peft_config["default"]
            if (adapter.r, adapter.lora_alpha, set(adapter.target_modules)) != (8, 16, {"q_proj", "v_proj"}):
                raise ValueError("Series requires Q/V LoRA rank 8 and alpha 16")
        contract.update(frozen_sha256=parameter_digest(model, False),
                        initial_adapter_sha256=parameter_digest(model, True),
                        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        _verify_start(_exchange(ctx, "inputs", start), args.mode, args.devices, ctx.devices)
        return model

    def batch(step, first, last, device):
        if ctx.rank == 1 and step == args.interrupt_after:
            # This opt-in local fault test only terminates its own spawned
            # helper, just before the next batch after a completed commit.
            with (args.checkpoint_dir / "helper-interrupted").open("x", encoding="ascii") as marker:
                marker.write(str(step))
            os._exit(79)
        if starts[step] is None:
            starts[step] = first
        if first != starts[step] + samples[step] or not 0 < last - first <= args.microbatch_size:
            raise ValueError("Unexpected microbatch gap, overlap or width")
        samples[step] += last - first
        indices = (step * args.batch_size + torch.arange(first, last)) % rows
        return {k: v[indices].to(device) for k, v in data.items()}

    def evaluate(model):
        start = time.perf_counter()
        total = count = 0
        for i in range(0, len(valid["input_ids"]), args.microbatch_size):
            shard = {key: t[i:i + args.microbatch_size].to(ctx.device) for key, t in valid.items()}
            numerator, n = causal_lm_loss(model, shard)
            total += numerator.item()
            count += n.item()
        if not count or not math.isfinite(total):
            raise ValueError("Invalid validation objective")
        return total / count, count, time.perf_counter() - start

    def optimizer(model):
        with torch.no_grad():
            loss, _, seconds = evaluate(model.eval())
            timings.update(validation_before=loss, validation_before_seconds=seconds)
        model.train()
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, foreach=False, fused=False)

    def validate(model):
        timings["training_seconds"] = time.perf_counter() - measured.started
        loss, count, seconds = evaluate(model)
        timings.update(validation_tokens=count, validation_seconds=seconds)
        return loss

    job = TrainingJob(build, optimizer, batch, causal_lm_loss, steps=args.steps, seed=args.seed,
                      batch_size=args.batch_size, microbatch_size=args.microbatch_size,
                      normalization="tokens", frozen_base=True, validate=validate,
                      dynamic=checkpoint is None, checkpoints=checkpoint)
    result = job.run(measured)
    report = result.report
    history = [{k: step[k] for k in ("allocations", "loss", "valid_tokens")} for step in report["history"]]
    cursor = report.get("resumed_from_step", 0)
    if any(samples[:cursor]) or any(x is not None for x in starts[:cursor]):
        raise ValueError("A previously committed update was executed twice")
    effective = data["attention_mask"][:, 1:].sum(dim=1).tolist()
    for step, row in enumerate(history):
        expected = sum(effective[(step * args.batch_size + j) % rows] for j in range(args.batch_size))
        if row["valid_tokens"] != expected:
            raise ValueError(f"Token count mismatch at step {step + 1}")
    meter = measured.meter
    end = dict(rank=ctx.rank, node_rank=ctx.node_rank, device=str(ctx.device), torch=str(torch.__version__),
               host_sha256=_digest(_identity()), starts=starts[cursor:], samples=samples[cursor:],
               resumed_from_step=cursor, microbatch_size=args.microbatch_size,
               cpu_threads=torch.get_num_threads(), trainer_init_seconds=measured.init_seconds,
               frozen_sha256=parameter_digest(result.model, False), adapter_sha256=parameter_digest(result.model, True),
               trajectory_sha256=_digest(history),
               gradient_store_seconds=meter.seconds.get("gradient_upload") if meter else None,
               weight_store_seconds=meter.seconds.get("weights_download") if meter else None,
               gradient_upload_bytes=meter.bytes.get("gradient_upload") if meter else None,
               weights_download_bytes=meter.bytes.get("weights_download") if meter else None)
    workers = _exchange(ctx, "results", end)
    _verify_end(contract, workers, history, cursor=cursor)
    if ctx.rank == 0:
        if checkpoint:
            path = checkpoint.folder / report["checkpoint"]
            timings["recovery"] = dict(resumed_from_step=cursor, executed_steps=len(history) - cursor,
                                       interval=checkpoint.interval, checkpoint_bytes=path.stat().st_size,
                                       checkpoint_sha256=path.stem.split("-")[-1], omit_frozen=True,
                                       retired_samples_by_rank=report.get("retired_samples_by_rank", []))
        if args.save_adapter:
            from forest_p.hf import export_qv_adapter
            timings["adapter_export"] = export_qv_adapter(result.model, args.save_adapter)
        payload = dict(contract=contract, workers=workers, history=history, **timings,
                       optimizer_steps=report["optimizer_steps"], valid_tokens=report["valid_tokens"],
                       validation_loss=result.validation, physical_hosts_checked=args.mode == "physical",
                       transport="TCPStore" if args.mode == "physical" else "FileStore",
                       byte_scope="Peer Store values during optimizer steps, including frame metadata. "
                                  "Excludes initialization, control traffic outside step frames and network headers. "
                                  "Null means unobserved. No physical bandwidth estimate.",
                       time_scope="Rank 0 training includes updates and synchronization. Wall time includes launch, "
                                  "waiting for peers, model setup, hashing, validation and worker exit, "
                                  "excluding interpreter startup and final output publication.")
        if checkpoint or args.save_adapter:
            payload["time_scope"] += (" Includes any checkpoint and export operations from this launch."
                                      " Training covers only newly executed steps and their commits.")
        elif args.mode == "single":
            # Same-host perf_counter values stay in the private staging file.
            payload["_phase_marks"] = [entered, measured.started]
        stage.write_text(_json(payload), encoding="utf-8")


def run(args, *, inline=False, factory=None):
    started = time.perf_counter()
    import torch

    from forest_p.cluster import AutoDevices, launch

    if inline and args.mode != "single":
        raise ValueError("Inline Qwen execution needs a single device")
    if factory is not None and (not inline or args.checkpoint_dir):
        raise ValueError("Use the shared base only for fresh inline jobs")
    if (args.model_dir / "adapter_config.json").is_file():
        raise ValueError("Use a clean Qwen2 base directory without adapter_config.json")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.node_rank == 0:
        if args.output.exists():
            raise FileExistsError("Use a fresh output file")
        if args.save_adapter and (args.save_adapter.exists() or args.save_adapter.is_symlink()):
            raise FileExistsError("Use a fresh adapter directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    workload = "qwen-qv8-fp32"
    if getattr(args, "preflight", False):
        workload += "-preflight-v2"
    elif args.mode != "single":
        workload += "-inputs-v2"
    policy = AutoDevices(None, steps=args.steps, workload=workload, fixed_devices=tuple(args.devices),
                         root_node=0, inline_single=inline)
    with tempfile.TemporaryDirectory(dir=args.output.parent if args.node_rank == 0 else None) as tmp:
        stage = Path(tmp) / "worker.json"
        pair = args.mode == "local-pair"
        local = None
        if args.mode not in ("physical", "loopback"):
            local = torch.distributed.FileStore(str(Path(tmp).resolve() / "store"), -1)
            local.set_timeout(timedelta(seconds=args.timeout))

        def start(node):
            host = "logical-helper" if (pair or args.mode == "loopback") and node else _identity()
            launch(_worker, node_rank=node, num_nodes=len(args.devices), host=host, prefix=args.prefix,
                   master_addr=args.master_addr, master_port=args.master_port, store=local,
                   args=(args, stage) if factory is None else (args, stage, factory),
                   device_selection=policy, timeout_seconds=args.timeout)

        if pair:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(start, (0, 1)))
        else:
            start(args.node_rank)
        local = None  # Release the FileStore before Windows removes its directory.
        if args.node_rank == 0:
            result = json.loads(stage.read_bytes())
            if getattr(args, "ssh_tunnel", False):
                result["ssh_tunnel"] = True
            result["wall_seconds"] = time.perf_counter() - started
            if "_phase_marks" in result:
                from benchmarks.qwen_phases import record_phases

                record_phases(result, _SCRIPT_START, started, *result.pop("_phase_marks"))
            stage.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.link(stage, args.output)
            return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("single", "local-pair", "loopback", "physical"), default="single")
    parser.add_argument("--preflight", action="store_true", help="Inspect inputs and devices only. No training.")
    parser.add_argument("--devices", nargs="+", default=["cpu"], help="One of cpu, mps or cuda:N per node, in node order.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=ROOT / "examples/data/forest-train.txt")
    parser.add_argument("--validation", type=Path, default=ROOT / "examples/data/forest-valid.txt")
    parser.add_argument("--output", type=Path, help="New report file on node 0.")
    parser.add_argument("--save-adapter", type=Path, help="New PEFT adapter directory on node 0.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Trusted checkpoint directory on node 0.")
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--resume", action="store_true", help="Continue to the specified total step budget.")
    parser.add_argument("--allow-shrink", action="store_true", help="Resume without the former helper.")
    parser.add_argument("--interrupt-after", type=int, help="Local test only. Exit the helper after a committed step.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int)
    budget.add_argument("--epochs", type=int, help="Full passes. Requires a multiple of the batch size.")
    parser.add_argument("--seed", type=int, default=737)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.e-4)
    parser.add_argument("--node-rank", type=int, choices=(0, 1))
    parser.add_argument("--host", help="Optional assertion of this machine's OS hostname.")
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--master-addr")
    endpoint.add_argument("--ssh-tunnel", action="store_true",
                          help="Physical hosts only. Use an existing loopback SSH forward on --master-port.")
    parser.add_argument("--master-port", type=int)
    parser.add_argument("--prefix", help="Fresh shared namespace for both physical launchers.")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    if args.ssh_tunnel:
        if args.mode != "physical":
            parser.error("--ssh-tunnel requires two physical hosts")
        args.master_addr = "127.0.0.1"
    if args.preflight and (args.save_adapter or args.interrupt_after is not None):
        parser.error("Preflight cannot export adapters or interrupt training")
    if args.mode in ("physical", "loopback"):
        if args.mode == "loopback":
            if not args.preflight or args.master_addr is not None:
                parser.error("Loopback requires --preflight and uses 127.0.0.1 automatically")
            args.master_addr = "127.0.0.1"
        if (args.node_rank is None or not args.master_addr or not args.prefix or not args.prefix.strip()
                or not args.master_port or not 1 <= args.master_port <= 65535):
            parser.error("Supply --node-rank, --master-port, a fresh --prefix and (physical) --master-addr or --ssh-tunnel")
        if args.mode == "physical" and not args.ssh_tunnel:
            from benchmarks.qwen_endpoint import validate_address

            try:
                validate_address(args.master_addr)
            except ValueError as exc:
                parser.error(str(exc))
    else:
        if any(x is not None for x in (args.master_addr, args.master_port, args.node_rank, args.prefix)):
            parser.error("Local modes do not accept rendezvous options")
        args.node_rank, args.prefix = 0, "qwen"
    if args.host and args.host.casefold().rstrip(".") != _identity():
        parser.error("The local OS hostname does not match --host")
    if args.node_rank == 0 and args.output is None:
        parser.error("Node 0 needs --output")
    count = 1 if args.mode == "single" else 2
    if len(args.devices) != count or not all(re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", d) for d in args.devices):
        parser.error("Specify exactly one cpu, mps or cuda:N per node")
    if (args.batch_size < count or min(args.max_length - 1, args.microbatch_size, args.cpu_threads, args.timeout) < 1
            or not 0 < args.lr < math.inf or not 0 <= args.seed < 2**64):
        parser.error("Invalid training limits or insufficient batch size for all participants")
    if not args.model_dir.is_dir() or not args.train.is_file() or not args.validation.is_file():
        parser.error("Use a local model directory and local UTF-8 training and validation files")
    if args.train.samefile(args.validation):
        parser.error("Supply separate training and validation files")
    if args.epochs is not None:
        rows = sum(bool(s.strip()) for s in args.train.read_text(encoding="utf-8").splitlines())
        if args.epochs <= 0 or not rows or rows % args.batch_size:
            parser.error("Positive epochs need whole batches of nonempty training documents")
        args.steps = args.epochs * (rows // args.batch_size)
    elif args.steps is None:
        args.steps = 2
    if args.steps < 1:
        parser.error("Use positive steps")
    if (args.resume or args.checkpoint_interval is not None) and not args.checkpoint_dir:
        parser.error("Use --checkpoint-dir with --resume or --checkpoint-interval")
    if args.allow_shrink and (not args.resume or args.mode != "single"):
        parser.error("--allow-shrink needs --resume on the original single root")
    if args.checkpoint_interval is None:
        args.checkpoint_interval = 8
    if args.checkpoint_interval < 1:
        parser.error("Use a positive checkpoint interval")
    if args.interrupt_after is not None and (args.mode != "local-pair" or not args.checkpoint_dir or args.resume
            or not 0 < args.interrupt_after < args.steps or args.interrupt_after % args.checkpoint_interval
            or args.checkpoint_dir.exists()):
        parser.error("Interrupt a fresh local-pair run after an intermediate commit in a new checkpoint directory")
    if args.save_adapter and (args.node_rank or args.save_adapter.resolve() == args.output.resolve()):
        parser.error("Use a separate --save-adapter directory on node 0 only")
    return args


if __name__ == "__main__":
    report = run(parse_args())
    if report:
        keys = (("wall_seconds", "passed", "transport", "weights") if "passed" in report else
                ("wall_seconds", "training_seconds", "validation_loss", "valid_tokens"))
        print(_json({key: report[key] for key in keys}))
