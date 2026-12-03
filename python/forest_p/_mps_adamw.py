"""Private Apple M5 AdamW dispatch inside the inherited PyTorch step lifecycle."""

from hashlib import sha256
from math import prod

import torch

from . import _mps_adamw_shader as metal

TORCH_COMMIT = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
SHADER_SHA256 = "db6dff1d372caeb5846a9dd4ec0aa4ef81120529a1f436173657158544d8b038"
MODEL_SHAPES = (((65, 512), (512, 512))
                + ((512,), (512,), (1536, 512), (512, 512), (2048, 512), (512, 2048)) * 8
                + ((512,), (65, 512)))
QUALIFIED_HYPER = (3e-4, 0.9, 0.999, 1e-2, 1e-8)


def supported_build():
    if torch.version.git_version != TORCH_COMMIT:
        return False
    try:
        return (torch.backends.mps.is_available() and torch.backends.mps.get_name() == "Apple M5"
                and callable(getattr(torch.mps, "compile_shader", None)))
    except (AttributeError, RuntimeError, OSError, TypeError):
        return False


def _eligible_options(group):
    unsupported = ("amsgrad", "maximize", "capturable", "differentiable", "foreach")
    if (group["fused"] is not True or group["decoupled_weight_decay"] is not True
            or any(group[name] for name in unsupported)):
        return False
    hyper = (group["lr"], *group["betas"], group["weight_decay"], group["eps"])
    return all(type(value) in (int, float) for value in hyper) and hyper == QUALIFIED_HYPER


def _compatible_buffer(value, device, shape):
    return (type(value) in (torch.Tensor, torch.nn.Parameter) and value.device == device
            and value.dtype == torch.float32 and value.layout == torch.strided and value.shape == shape
            and value.is_contiguous() and (not shape or value.storage_offset() % metal.VECTOR == 0)
            and not value.is_neg() and not value.is_inference())


def _distinct_storage(tensors):
    buffers = {}
    for value in tensors:
        begin = value.storage_offset()
        end = begin + value.numel()
        identity = value.untyped_storage()._cdata
        regions = buffers.setdefault(identity, [])
        if any(begin < other_end and other_begin < end for other_begin, other_end in regions):
            return False
        regions.append((begin, end))
    return True


def _eligible_buffers(params, grads, first, second, steps):
    if tuple(tuple(p.shape) for p in params) != MODEL_SHAPES:
        return False
    device = params[0].device
    if device.type != "mps":
        return False
    for p, g, m, v, step, shape in zip(params, grads, first, second, steps, MODEL_SHAPES, strict=True):
        if (not all(_compatible_buffer(tensor, device, shape) for tensor in (p, g, m, v))
                or not _compatible_buffer(step, device, ())):
            return False
    return _distinct_storage((*params, *grads, *first, *second, *steps))


class _Plan:
    def __init__(self, device):
        sizes = tuple(map(prod, MODEL_SHAPES))
        source = metal.render()
        if sha256(source.encode()).hexdigest() != SHADER_SHA256:
            raise ValueError("The Metal update does not match the qualified source.")
        scalars, updates, rows = metal.geometry(sizes)
        self.library = torch.mps.compile_shader(source)
        self.advance = self.library.advance_all
        self.update = self.library.update_all
        if (self.update.thread_execution_width != 32 or self.update.max_threads_per_threadgroup < metal.LANES
                or self.advance.max_threads_per_threadgroup < metal.STEPS_PER_LAUNCH):
            raise ValueError("Unexpected launch limits for the shared AdamW pipelines.")
        self.scales = torch.empty((len(sizes), 2), dtype=torch.float32, device=device)
        self.constants = torch.tensor(QUALIFIED_HYPER, dtype=torch.float32, device=device)
        self.records = torch.tensor(rows, dtype=torch.int32, device=device)
        metadata = self.records.unbind()
        self.scalar_rows = tuple(zip(scalars, metadata[:len(scalars)], strict=True))
        self.update_rows = tuple((group, sum(sizes[i] // metal.VECTOR for i in group), record)
                                 for group, record in zip(updates, metadata[len(scalars):], strict=True))
        self.padding = torch.empty(metal.ELEMENTS, dtype=torch.float32, device=device)

    def step(self, params, grads, first, second, steps):
        # Host validation and pointer preparation finish before the first mutation.
        advances = [(tuple(steps[i] for i in group), record) for group, record in self.scalar_rows]
        updates = [(tuple(column[i] for i in group for column in (params, grads, first, second)), threads, record)
                   for group, threads, record in self.update_rows]
        for inputs, record in advances:
            padding = (self.padding,) * (metal.STEPS_PER_LAUNCH - len(inputs))
            self.advance(*inputs, *padding, self.scales, self.constants, record, threads=len(inputs))
        for inputs, threads, record in updates:
            padding = (self.padding,) * (metal.PER_LAUNCH * 4 - len(inputs))
            self.update(*inputs, *padding, self.scales, self.constants, record, threads=threads, group_size=metal.LANES)
        torch.autograd.graph.increment_version((*params, *first, *second, *steps))


class M5AdamW(torch.optim.AdamW):
    """Use the narrow Metal route after native closure and lazy-state handling."""

    def _init_group(self, group, params, grads, first, second, maxes, steps):
        complex_values = super()._init_group(group, params, grads, first, second, maxes, steps)
        if (complex_values or maxes or len(self.param_groups) != 1 or not _eligible_options(group)
                or torch.compiler.is_compiling() or torch.is_inference_mode_enabled()
                or getattr(self, "grad_scale", None) is not None or getattr(self, "found_inf", None) is not None
                or not _eligible_buffers(params, grads, first, second, steps)):
            return complex_values
        plan = getattr(self, "_m5_adamw_plan", None)
        if plan is None:
            if not supported_build():
                return complex_values
            try:
                plan = _Plan(params[0].device)
            except (RuntimeError, OSError, TypeError, AttributeError, ValueError, SyntaxError, MemoryError):
                self._m5_adamw_plan = False
                return complex_values
            self._m5_adamw_plan = plan
        if plan is False:
            return complex_values
        plan.step(params, grads, first, second, steps)
        # Native AdamW still returns the closure result and runs its original post-hooks.
        # Its fused functional sees no tensors because this group was already updated.
        for values in (params, grads, first, second, steps):
            values.clear()
        return complex_values
