"""Opt-in synchronization of mutable state on identical, immutable replicas."""
from bisect import bisect_left
import ctypes
from hashlib import sha256
import json


def _span(tensor):
    storage = tensor.untyped_storage()
    address = storage.data_ptr()
    # MPS pointers are object handles. CPU and CUDA wrappers may overlap
    # despite different starting addresses, e.g. two frombuffer offsets.
    length = storage.nbytes() if tensor.device.type in ("cpu", "cuda") else 1
    return address, address + length


def _identity(t):
    return (id(t), t._version, _span(t), t.storage_offset(), t.stride())


def _bindings(model, params, buffers):
    # A tied name can silently point at a different registered parameter
    # without changing the order returned by the deduplicating iterator.
    pi = {id(p): i for i, p in enumerate(params)}
    bi = {id(b): i for i, b in enumerate(buffers)}
    return ([(name, pi[id(p)]) for name, p in model.named_parameters(remove_duplicate=False)],
            [(name, bi[id(b)]) for name, b in model.named_buffers(remove_duplicate=False)])


def _digest(parameters):
    digest = sha256()
    for tensor in parameters:
        raw = tensor.detach().resolve_conj().resolve_neg().reshape(-1).contiguous()
        for part in raw.split(max(1, 4 * 1024 * 1024 // tensor.element_size())):
            cpu = part.cpu()
            if cpu.numel():
                # update consumes the buffer synchronously. Keep cpu alive until
                # it returns, without allocating a second 4 MiB bytes object.
                buf = ctypes.c_ubyte * (cpu.numel() * cpu.element_size())
                digest.update(buf.from_address(cpu.data_ptr()))
    return digest.hexdigest()


def _check_optimizer(optimizer):
    if optimizer is not None and any(not p.requires_grad for group in optimizer.param_groups
                                     for p in group["params"]):
        raise ValueError("frozen_base requires an optimizer containing only trainable parameters")


class FrozenBase:
    """Require fixed trainability, tracked in-place writes and disjoint mutable storage."""

    def __init__(self, model, optimizer):
        params = list(model.parameters())
        frozen = [p for p in params if not p.requires_grad]
        if not frozen:
            raise ValueError("frozen_base requires at least one frozen parameter")
        _check_optimizer(optimizer)
        self.mask = tuple(p.requires_grad for p in params)
        self.identity = tuple(map(_identity, frozen))
        self.starts, self.ends = [], []
        for start, end in sorted(_span(p) for p in frozen if p.numel()):
            self.starts.append(start)
            self.ends.append(max(end, self.ends[-1] if self.ends else end))
        buffers = list(model.buffers())
        self.bindings = _bindings(model, params, buffers)
        self.check(model, params, buffers)
        self.omitted_bytes = sum(p.numel() * p.element_size() for p in frozen)
        self.fingerprint = sha256(json.dumps([self.bindings, _digest(frozen)]).encode()).hexdigest()

    def check_model(self, model, optimizer):
        """Recheck the current model after user callbacks without rereading its weights."""
        _check_optimizer(optimizer)
        self.check(model, list(model.parameters()), list(model.buffers()))

    def check(self, model, params, buffers):
        if _bindings(model, params, buffers) != self.bindings:
            raise ValueError("Frozen base parameter or buffer bindings changed")
        if tuple(p.requires_grad for p in params) != self.mask:
            raise ValueError("Frozen base trainability changed, start a new session")
        if tuple(_identity(p) for p in params if not p.requires_grad) != self.identity:
            raise ValueError("Frozen base modified during training")
        for t in [*(p for p in params if p.requires_grad), *buffers]:
            if t.numel():
                start, end = _span(t)
                i = bisect_left(self.starts, end)
                if i and self.ends[i - 1] > start:
                    raise ValueError("Frozen base and mutable tensors share storage")
