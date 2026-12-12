"""Shared Tiny Shakespeare workload for both benchmark configurations."""

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import forest_p
from forest_p import gelu_mlp, residual_rms_norm
from benchmarks.devices import activation_dtype


def _measured_m5(device):
    if device.type != "mps" or not torch.backends.mps.is_available():
        return False
    name = getattr(torch.backends.mps, "get_name", None)
    try:
        return name is not None and name() == "Apple M5"
    except (RuntimeError, OSError):
        return False


@dataclass(frozen=True)
class Workload:
    name: str
    layers: int
    width: int
    heads: int
    ffn: int
    length: int
    batch: int
    max_steps: int
    target: float
    quality_cap: int | None = None

    def fused_adamw(self, device, dtype=None):
        if device.type == "cuda" or (self.name == "medium" and device.type == "mps"):
            return True
        if self != TINY or device.type != "mps" or dtype != torch.float32:
            return False
        try:
            from forest_p.optim import _supports_fused_m5
        except ImportError:  # The previous package used single-tensor AdamW on this workload.
            return False
        return _supports_fused_m5(torch)


TINY = Workload("tiny", layers=4, width=256, heads=4, ffn=1024, length=128, batch=16,
                max_steps=1000, target=2.50)
MEDIUM = Workload("medium", layers=8, width=512, heads=8, ffn=2048, length=512, batch=4,
                  max_steps=400, target=2.40, quality_cap=1200)
WORKLOADS = {spec.name: spec for spec in (TINY, MEDIUM)}
# Existing scripts import these dimensions for the original tiny workload.
BATCH, LENGTH = TINY.batch, TINY.length
LAYERS, WIDTH, HEADS, FFN = TINY.layers, TINY.width, TINY.heads, TINY.ffn
EPS = 1e-5
LR = 3e-4


def model_source_sha256():
    """Identify the actual model, sampling and update code used for a measurement."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_qkv_projection = getattr(forest_p, "qkv_projection", None)


class _QKVLinear(nn.Linear):
    def forward(self, input):
        if self.bias is None and self.training and input.device.type == "mps":
            return _qkv_projection(input, self.weight)
        return super().forward(input)


class DecoderBlock(nn.Module):
    def __init__(self, enabled, config=TINY, norm_layout="legacy"):
        super().__init__()
        self.enabled = enabled
        self.heads = config.heads
        self.chain_residual = norm_layout in ("chain", "combined")
        self.standalone_norm = norm_layout in ("standalone", "combined")
        self.competitor_norm = None
        self.attention_norm = nn.RMSNorm(config.width, eps=EPS)
        qkv_linear = _QKVLinear if enabled and _qkv_projection is not None and config == TINY else nn.Linear
        self.qkv = qkv_linear(config.width, config.width * 3, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)
        self.ffn_norm_weight = nn.Parameter(torch.ones(config.width))
        self.ffn = nn.Sequential(
            nn.Linear(config.width, config.ffn, bias=False),
            nn.GELU(),
            nn.Linear(config.ffn, config.width, bias=False),
        )

    def forward(self, x):
        if isinstance(x, tuple):
            update, residual = x
            normalized, x = residual_rms_norm(update, residual, self.attention_norm.weight,
                                               self.attention_norm.eps, enabled=self.enabled)
        elif self.standalone_norm and self.enabled:
            normalized = forest_p.rms_norm(x, self.attention_norm.weight, self.attention_norm.eps)
        else:
            normalized = self.attention_norm(x)
        batch, length, _ = x.shape
        qkv = self.qkv(normalized).reshape(batch, length, 3, self.heads, x.shape[-1] // self.heads)
        if self.enabled and qkv.device.type == "mps" and hasattr(forest_p, "packed_causal_attention"):
            attention = forest_p.packed_causal_attention(qkv)
        else:
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attention = F.scaled_dot_product_attention(query, key, value, is_causal=True).transpose(1, 2)
        update = self.proj(attention.reshape(batch, length, x.shape[-1]))
        if self.competitor_norm is None:
            normalized, residual = residual_rms_norm(update, x, self.ffn_norm_weight, EPS, enabled=self.enabled)
        else:
            normalized, residual = self.competitor_norm(update, x, self.ffn_norm_weight, EPS)
        if self.enabled and normalized.device.type == "mps":
            update = gelu_mlp(normalized, self.ffn[0].weight, self.ffn[2].weight)
            if self.chain_residual:
                return update, residual
            return residual + update
        return residual + self.ffn(normalized)


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size, *, enabled, activation_dtype=torch.float32, config=TINY, norm_layout="legacy"):
        super().__init__()
        self.activation_dtype = activation_dtype
        self.config = config
        self.tokens = nn.Embedding(vocab_size, config.width)
        self.positions = nn.Embedding(config.length, config.width)
        self.blocks = nn.Sequential(*(DecoderBlock(enabled, config, norm_layout) for _ in range(config.layers)))
        self.final_norm = nn.RMSNorm(config.width, eps=EPS)
        self.head = nn.Linear(config.width, vocab_size, bias=False)

    def forward(self, ids):
        position_ids = torch.arange(ids.shape[1], device=ids.device)
        x = (self.tokens(ids) + self.positions(position_ids)).to(self.activation_dtype)
        x = self.blocks(x)
        if isinstance(x, tuple):
            update, residual = x
            normalized, _ = residual_rms_norm(update, residual, self.final_norm.weight, self.final_norm.eps)
        elif self.blocks[-1].standalone_norm and self.blocks[-1].enabled:
            normalized = forest_p.rms_norm(x, self.final_norm.weight, self.final_norm.eps)
        else:
            normalized = self.final_norm(x)
        return self.head(normalized)


class Corpus:
    def __init__(self, text, config=TINY):
        self.config = config
        self.alphabet = sorted(set(text))
        self.offsets = torch.arange(config.length + 1)
        if text and text.isascii():
            # Translate the bytes in bulk before widening to the model's int64 IDs.
            table = bytes.maketrans("".join(self.alphabet).encode("ascii"), bytes(range(len(self.alphabet))))
            packed = bytearray(text, "ascii").translate(table)
            encoded = torch.frombuffer(packed, dtype=torch.uint8).to(dtype=torch.long, device=self.offsets.device)
        else:
            ids = {char: index for index, char in enumerate(self.alphabet)}
            encoded = torch.tensor([ids[char] for char in text], dtype=torch.long)
        cut = len(encoded) * 9 // 10
        self.train = encoded[:cut]
        self.valid = encoded[cut:]

    def batch(self, generator, device):
        starts = torch.randint(len(self.train) - self.config.length, (self.config.batch,), generator=generator)
        samples = self.rows(starts, device)
        return samples[:, :-1], samples[:, 1:]

    def rows(self, starts, device):
        # Unfold is a view. Gather only the sampled rows, without a batch-sized index tensor.
        windows = self.train.unfold(0, self.config.length + 1, 1)
        samples = windows.index_select(0, starts)
        # Each gather owns its storage. The forward consumes the copy on the same CUDA stream.
        return samples.to(device, non_blocking=torch.device(device).type == "cuda")


def validation_losses(forward, packets, batch, length, device, autocast):
    """Score context-aligned packets with one extra token for the last target."""
    chunk = batch * length
    losses = []
    count = 0
    # Keep CUDA's autocast cache alive only while the parameters are constant.
    # The next optimizer update must never inherit a validation weight cast.
    shared = device.type == "cuda"
    per_packet = nullcontext if shared else autocast
    with autocast() if shared else nullcontext():
        for packet in packets:
            used = len(packet) - 1
            x, y = packet[:-1], packet[1:]
            if used < chunk:
                x = F.pad(x, (0, chunk - used))
                y = F.pad(y, (0, chunk - used), value=-100)
            with per_packet():
                logits = forward(x.reshape(batch, length))
                losses.append(F.cross_entropy(logits.flatten(0, 1).float(), y, reduction="sum"))
            count += used
    return losses, count


class Training:
    def __init__(self, corpus, *, seed, enabled=True, device="auto", compiled=False, dtype=None, competitor=None,
                 norm_layout="auto", adamw="workload"):
        torch.manual_seed(seed)
        self.generator = torch.Generator().manual_seed(seed + 1)
        self.corpus = corpus
        self.config = corpus.config
        self.device = forest_p.select_device(device)
        self.dtype = dtype if dtype is not None else activation_dtype(self.device)
        if norm_layout not in ("auto", "legacy", "standalone", "chain", "combined"):
            raise ValueError(f"Unknown decoder normalization layout: {norm_layout}")
        if not enabled or competitor or self.device.type != "mps":
            norm_layout = "legacy"
        elif norm_layout == "auto":
            measured = (not compiled and self.config == TINY and self.dtype == torch.float32
                        and hasattr(forest_p, "rms_norm") and _measured_m5(self.device))
            norm_layout = "standalone" if measured else "legacy"
        self.norm_layout = norm_layout
        self.model = TinyDecoder(len(corpus.alphabet), enabled=enabled, activation_dtype=self.dtype,
                                 config=self.config, norm_layout=norm_layout).to(self.device)
        self.competitor_info = None
        if competitor:
            from benchmarks.competitors import configure_competitor
            self.competitor_info = configure_competitor(self.model, competitor)
        if (adamw == "workload" and enabled and not competitor and self.config == TINY
                and self.device.type == "mps" and self.config.fused_adamw(self.device, self.dtype)):
            adamw = "forest-p"
        if adamw == "forest-p":
            from forest_p.optim import adamw as build_adamw
            self.optimizer = build_adamw(self.model.parameters(), lr=LR)
        elif adamw == "workload":
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LR,
                                               fused=self.config.fused_adamw(self.device, self.dtype))
        elif adamw in ("single", "foreach", "fused"):
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LR, fused=adamw == "fused",
                                               foreach=adamw == "foreach")
        else:
            raise ValueError(f"Unknown AdamW implementation: {adamw}")
        self.forward = torch.compile(self.model, fullgraph=True) if compiled else self.model

    def autocast(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def step(self):
        self.model.train()
        x, y = self.corpus.batch(self.generator, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            logits = self.forward(x)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), y.reshape(-1))
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def validation(self):
        """Evaluate each held-out next-character target exactly once; pad only the tail."""
        self.model.eval()
        valid = self.corpus.valid.to(self.device, non_blocking=self.device.type == "cuda")
        batch, length = self.config.batch, self.config.length
        chunk = batch * length
        packets = (valid[begin:begin + chunk + 1] for begin in range(0, len(valid) - 1, chunk))
        chunk_losses, count = validation_losses(self.forward, packets, batch, length, self.device, self.autocast)
        return torch.stack(chunk_losses).cpu().double().sum().item() / count
