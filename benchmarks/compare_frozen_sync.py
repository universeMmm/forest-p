"""Local FP32 adapter synchronization check using two threads and a HashStore.

No physical network is involved. The small byte-level model exercises both
full and compact transfers. With --model-dir, the single and paired Qwen
runs both require frozen_base=True. The full Qwen transfer is never run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.hybrid_decoder_scaling import PayloadMeter
from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
from forest_p.hf import causal_lm_loss, qv_lora
from forest_p.hybrid import HybridTrainer


class SmallAdapter(torch.nn.Module):
    """Frozen byte embedding and projection plus a rank-8 update."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(256, 512).requires_grad_(False)
        self.base = torch.nn.Linear(512, 512, bias=False).requires_grad_(False)
        self.a = torch.nn.Linear(512, 8, bias=False)
        self.b = torch.nn.Linear(8, 512, bias=False)
        torch.nn.init.zeros_(self.b.weight)
        self.register_buffer("scale", torch.tensor(512 ** -.5))

    def forward(self, input_ids, **kwargs):
        x = self.embedding(input_ids)
        y = self.base(x) + self.b(self.a(x))
        return SimpleNamespace(logits=torch.nn.functional.linear(y * self.scale, self.embedding.weight))


def workload(args):
    paths = [ROOT / "examples" / "data" / f"forest-{split}.txt" for split in ("train", "valid")]
    if args.model_dir is None:
        def byte_rows(path):
            rows = [torch.tensor(list(s.encode()[:args.max_length])) for s in path.read_text(encoding="utf-8").splitlines() if s]
            ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            return dict(input_ids=ids, attention_mask=ids.ne(0).long())

        return SmallAdapter, *map(byte_rows, paths)

    from transformers import AutoConfig, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(args.model_dir, **options)
    if config.model_type != "qwen2" or config.max_position_embeddings < args.max_length or config.attention_dropout:
        raise ValueError("Expected local Qwen2 weights with enough context and zero attention dropout")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, **options)

    def factory():
        return qv_lora(load_qwen_base(args.model_dir, config)).train()

    return factory, *(encode(p, tokenizer, args.max_length, config.vocab_size) for p in paths)


@torch.no_grad()
def validation(model, rows, device):
    model.eval()
    total = count = 0
    for i in range(len(rows["input_ids"])):
        loss, n = causal_lm_loss(model, {k: v[i:i + 1].to(device) for k, v in rows.items()})
        total += loss.item()
        count += n.item()
    if not count or not math.isfinite(total):
        raise ValueError("Invalid validation objective")
    return total / count


def run(args, factory, data, valid, mode):
    compact = mode != "full"
    if args.model_dir is not None and not compact:
        raise ValueError("Full Qwen synchronization is disabled")
    devices = [args.device] if mode == "single" else [args.device, "cpu"]
    started = time.perf_counter()
    # Construct replicas serially under separate CPU RNG scopes. Both models
    # are deterministic during training, including the zero-dropout LoRA.
    replicas = []
    for device in devices:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(args.seed)
            replicas.append(factory().to(device))
    model = replicas[0]
    initial = [parameter_digest(model, trainable) for trainable in (False, True)]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1.e-4, foreach=False, fused=False)
    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(seconds=180))

    def worker(rank):
        replica, device = replicas[rank], devices[rank]
        meter = PayloadMeter(store)
        meter.begin_step("sync/init/result")
        # Distinct logical nodes force observable Store frames instead of
        # shared memory slots. Both threads still run on this same machine.
        trainer = HybridTrainer(replica, None if rank else optimizer, meter, rank=rank, world_size=len(devices),
                                prefix="sync", device=device, dynamic=False, frozen_base=compact,
                                _cluster_nodes=tuple(range(len(devices))))
        try:
            startup = dict(meter.bytes)
            frames = []
            trainer._sync()
            begin = time.perf_counter()
            for i in range(args.steps):
                meter.begin_step(f"sync/{i}/result")

                def compute(first, last):
                    idx = (i * args.batch_size + torch.arange(first, last)) % len(data["input_ids"])
                    return causal_lm_loss(replica, {k: v[idx].to(device) for k, v in data.items()})

                trainer.step(args.batch_size, compute, normalization="tokens", microbatch_size=1)
                frames.append(dict(meter.bytes))
            trainer._sync()
            elapsed = time.perf_counter() - begin
            return trainer.report(), elapsed, startup, frames
        finally:
            trainer.close()

    if len(devices) == 1:
        report, elapsed, startup, frames = worker(0)
    else:
        with ThreadPoolExecutor(2) as threads:
            (report, elapsed, _, _), (peer, _, startup, frames) = threads.map(worker, (0, 1))
        if peer["history"] != report["history"] or any(
                not f.get("gradient_upload") or not f.get("weights_download") for f in frames):
            raise ValueError("Missing transfer or inconsistent training history")
    modified = parameter_digest(model, True)
    if modified == initial[1] or any(parameter_digest(m, False) != initial[0] or
                                     parameter_digest(m, True) != modified for m in replicas):
        raise ValueError("Missing update, changed frozen weights or inconsistent replicas")
    loss = validation(model, valid, args.device)
    weights = [p.detach().cpu().clone() for p in params]
    history = report["history"]
    summary = dict(mode=mode, devices=devices, initial_sha256=initial, final_adapter_sha256=modified,
                   frozen_base=report.get("frozen_base"), trainable_parameters=sum(p.numel() for p in params),
                   training_seconds=elapsed, run_seconds=time.perf_counter() - started, validation_loss=loss,
                   valid_tokens=[s["valid_tokens"] for s in history], allocations=[s["allocations"] for s in history],
                   training_losses=[s["loss"] for s in history], startup_store_bytes=startup, step_store_bytes=frames)
    return summary, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local Qwen2 directory with tokenizer and safetensors")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu", help="Root and single device")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=737)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--loss-tolerance", type=float, default=2.e-4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new report path")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error("--model-dir must be a local directory")
    if (min(args.batch_size, args.max_length) < 2 or min(args.steps, args.cpu_threads) < 1
            or not 0 <= args.loss_tolerance < math.inf):
        parser.error("Use positive steps and threads, batch and length >= 2 and a nonnegative finite loss tolerance")
    torch.set_num_threads(args.cpu_threads)
    factory, data, valid = workload(args)
    rows = []
    for mode in (("single", "compact") if args.model_dir else ("single", "full", "compact")):
        row, weights = run(args, factory, data, valid, mode)
        if not rows:
            reference = weights
        else:
            if any(row[k] != rows[0][k] for k in ("initial_sha256", "valid_tokens", "trainable_parameters")):
                raise ValueError("Initial weights or token counts differ")
            row["max_adapter_difference"] = max((p - q).abs().max().item() for p, q in zip(weights, reference, strict=True))
            row["validation_difference"] = abs(row["validation_loss"] - rows[0]["validation_loss"])
            row["quality_passed"] = row["validation_difference"] <= args.loss_tolerance
        rows.append(row)
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
    result = dict(model="Qwen2" if args.model_dir else "SmallAdapter", seed=args.seed, torch=str(torch.__version__),
                  steps=args.steps, batch_size=args.batch_size, microbatch_size=1, max_length=args.max_length,
                  cpu_threads=args.cpu_threads, loss_tolerance=args.loss_tolerance,
                  token_sha256=sha256(b"".join(t.numpy().tobytes() for rows_ in (data, valid) for t in rows_.values())).hexdigest(),
                  payload="HashStore values, framing included, observed at the CPU peer. No physical network.",
                  timing="Root training and synchronization. Run time also includes model setup, hashing and validation.",
                  runs=rows)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(text + "\n")
    print(text)
    if not all(row["quality_passed"] for row in rows[1:]):
        raise SystemExit("Validation loss exceeded tolerance")


if __name__ == "__main__":
    main()
