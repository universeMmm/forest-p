"""PyTorch optimizers with device-specific defaults for measured parameter layouts."""

from weakref import ref

from ._optional import require_torch


def _supports_fused_m5(torch):
    """Require the measured chip and a registered MPS implementation in this build."""
    if not callable(getattr(torch, "_fused_adamw_", None)):
        return False
    try:
        return (torch.backends.mps.get_name() == "Apple M5"
                and torch._C._dispatch_has_kernel_for_dispatch_key("aten::_fused_adamw_", "MPS"))
    except (AttributeError, RuntimeError, OSError, TypeError):
        return False


def _disjoint_update_storage(writes, reads=()):
    # The fused update may access regions in parallel. Shared gradients are
    # safe as long as the update does not also write their bytes.
    first_write, shared = {}, {}
    try:
        for values, writable in ((writes, True), (reads, False)):
            for value in values:
                address = value.untyped_storage().data_ptr()
                if not address:
                    if value.numel():
                        return False
                    continue
                previous = first_write.get(address)
                if previous is not None:
                    shared.setdefault(address, [(previous, True)]).append((value, writable))
                elif writable:
                    first_write[address] = value
    except (AttributeError, RuntimeError, TypeError):
        return False
    for group in shared.values():
        spans = []
        for value, writable in group:
            count = value.numel()
            if count:
                if not value.is_contiguous():
                    return False
                size = value.element_size()
                offset = value.storage_offset() * size
                spans.append((offset, offset + count * size, writable))
        spans.sort()
        last_end = last_write_end = 0
        for begin, end, writable in spans:
            if begin < last_write_end or (writable and begin < last_end):
                return False
            last_end = max(last_end, end)
            if writable:
                last_write_end = end
    return True


def _use_fused_m5(group, torch):
    params = group["params"]
    if (len(params) < 8 or group["fused"] is not None or group["foreach"] is not None
            or group["differentiable"] or group["capturable"] or group["amsgrad"] or group["maximize"]):
        return False
    scalars = (group["lr"], *group["betas"], group["weight_decay"], group["eps"])
    if not all(isinstance(value, (int, float)) for value in scalars):
        return False

    active = active_elements = largest = 0
    for param in params:
        if (type(param) not in (torch.Tensor, torch.nn.Parameter) or param.device.type != "mps"
                or param.dtype != torch.float32 or param.layout != torch.strided
                or not param.is_contiguous() or param.is_neg()):
            return False
        size = param.numel()
        if not 0 < size <= 1_048_576:
            return False
        largest = max(largest, size)
        if param.requires_grad:
            active += 1
            active_elements += size
    # Eight tensors amortized fusion for the tested vector, embedding and
    # projection groups. Larger matrices were measured in the wider decoder.
    if largest <= 262_144:
        return active >= 8
    return active >= 52 and active_elements <= active * 524_288


def _guard_auto_groups(optimizer, indices):
    """Keep an auto-fused update valid when layouts or storage sharing change."""
    def check_buffers(opt, group, params, gradients=()):
        moments, steps = [], []
        off_device_step = False
        for param in params:
            state = opt.state.get(param)
            if state:
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if (moment := state.get(name)) is not None:
                        moments.append(moment)
                if (step := state.get("step")) is not None:
                    steps.append(step)
                    off_device_step |= getattr(step, "device", None) != param.device
        if not _disjoint_update_storage((*params, *moments, *steps), gradients):
            group["fused"] = group["foreach"] = False
        elif off_device_step or any(not value.is_contiguous() or value.is_neg()
                                    for value in (*params, *gradients, *moments)):
            # Adam increments steps before the MPS kernel checks devices and layouts.
            group["fused"] = None

    initialize = type(optimizer)._init_group
    owner = ref(optimizer)

    def checked_init_group(group, *args, **kwargs):
        opt = owner()
        # Native AdamW reaches this point after all pre-hooks and the closure.
        if group["fused"] and any(group is opt.param_groups[index] for index in indices):
            params, gradients = [], []
            for param in group["params"]:
                if (grad := param.grad) is not None:
                    params.append(param)
                    gradients.append(grad)
            if params:
                check_buffers(opt, group, params, gradients)
        return initialize(opt, group, *args, **kwargs)

    def after_load(opt):
        for index in indices:
            group = opt.param_groups[index]
            if group["fused"]:
                check_buffers(opt, group, group["params"])

    optimizer._init_group = checked_init_group
    optimizer.register_load_state_dict_post_hook(after_load)


def adamw(params, *args, mps_direct=False, **kwargs):
    """Return native AdamW with a measured M5 backend for eligible FP32 groups.

    Explicit fused and foreach values, including False, pass through to PyTorch.
    The optimizer retains its native group, scheduler and checkpoint interfaces.
    ``mps_direct`` opts into the qualified M5 layout when available.
    """
    torch = require_torch()
    factory = torch.optim.AdamW
    if mps_direct:
        from ._mps_adamw import M5AdamW, supported_build

        if supported_build():
            factory = M5AdamW
    optimizer = factory(params, *args, **kwargs)
    if optimizer.defaults["fused"] is not None or optimizer.defaults["foreach"] is not None:
        return optimizer
    # PyTorch has normalized iterators, named parameters and group overrides.
    # State is still empty. A per-group flag leaves defaults for future groups intact.
    indices = [i for i, group in enumerate(optimizer.param_groups) if _use_fused_m5(group, torch)]
    if indices and _supports_fused_m5(torch):
        for index in indices:
            group = optimizer.param_groups[index]
            if _disjoint_update_storage(group["params"]):
                group["fused"] = True
            else:
                group["fused"] = group["foreach"] = False
        _guard_auto_groups(optimizer, indices)
    return optimizer
