"""Single-node and multi-node PyTorch data parallelism under torchrun."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import os
from pathlib import Path

from . import select_device
from ._detect import pytorch_status
from ._optional import require_torch

torch = require_torch()
dist = torch.distributed
DistributedDataParallel = torch.nn.parallel.DistributedDataParallel


@dataclass(frozen=True)
class DistributedSession:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str

    def wrap(self, model: torch.nn.Module) -> DistributedDataParallel:
        """Wrap a model already placed on this worker's device."""
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=devices)


@contextmanager
def distributed_session(device="auto", *, rendezvous_file=None):
    """Join a training group. A fresh shared rendezvous file enables local spawn without TCPStore."""
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include torch.distributed.")
    selected = select_device(device)
    rank_env = os.environ.get("LOCAL_RANK")
    local_rank = int(rank_env) if rank_env is not None else 0
    if device == "auto" and selected.type == "cpu" and rank_env is not None and torch.version.cuda is not None:
        cuda_errors = [e for e in pytorch_status()["device_errors"] if not e.startswith("MPS:")]
        if cuda_errors:
            # One worker must not choose Gloo while the other ranks enter NCCL.
            detail = "; ".join(cuda_errors)
            raise RuntimeError(f"Cannot automatically bind distributed rank {local_rank}: {detail}. "
                               "To train all ranks on CPU, request cpu explicitly.")
    if device == "auto" and selected.type == "mps":
        selected = torch.device("cpu")
    if selected.type == "mps":
        raise ValueError("Use single-device MPS on Apple Silicon, or --device cpu for Gloo workers.")
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA device for distributed training.")
        explicit = None if device == "auto" else selected.index
        if rank_env is None:
            local_rank = explicit if explicit is not None else torch.cuda.current_device()
        elif explicit is not None and local_rank != explicit:
            raise ValueError(f"Requested cuda:{explicit} differs from LOCAL_RANK={local_rank}.")
        if not 0 <= local_rank < torch.cuda.device_count():
            raise RuntimeError(f"No visible CUDA device for LOCAL_RANK={local_rank}.")
        selected = torch.device("cuda", local_rank)
        torch.cuda.set_device(selected)
    backend = "nccl" if selected.type == "cuda" and dist.is_nccl_available() else "gloo"
    owned = not dist.is_initialized()
    if owned:
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("Launch workers with torchrun or initialize a PyTorch process group first.")
        if backend == "gloo" and not dist.is_gloo_available():
            raise RuntimeError("This PyTorch build does not include the Gloo collective backend.")
        if rendezvous_file is None:
            dist.init_process_group(backend=backend, init_method="env://", timeout=timedelta(minutes=5))
        else:
            world_size = int(os.environ["WORLD_SIZE"])
            # Direct FileStore accepts native paths, including drive letters, spaces and Unicode.
            store = dist.FileStore(str(Path(rendezvous_file).absolute()), world_size)
            dist.init_process_group(backend=backend, store=store, rank=int(os.environ["RANK"]),
                                    world_size=world_size, timeout=timedelta(minutes=5))
    try:
        if selected.type == "cuda" and str(dist.get_backend()) == "gloo":
            sample = torch.ones(1, device=selected)
            try:
                dist.broadcast(sample, src=0)
                dist.all_reduce(sample)
                dist.all_gather([torch.empty_like(sample) for _ in range(dist.get_world_size())], sample)
                torch.cuda.synchronize(selected)
            except RuntimeError as exc:
                raise RuntimeError(
                    "CUDA distributed training requires Gloo broadcast, all-reduce and all-gather "
                    "on GPU tensors. The installed PyTorch/Gloo build could not run these operations. "
                    "Use a build with CUDA collective support, or run single-GPU CUDA training."
                ) from exc
        yield DistributedSession(dist.get_rank(), local_rank, dist.get_world_size(), selected, str(dist.get_backend()))
    finally:
        if owned:
            dist.destroy_process_group()
