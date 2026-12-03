"""PyTorch optimizers with device-specific defaults for measured parameter layouts."""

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
    """Keep a native AdamW update valid if gradients or restored moments change layout."""
    def check_gradients(opt):
        for index in indices:
            group = opt.param_groups[index]
            if not group["fused"]:
                continue
            for p in group["params"]:
                grad = p.grad
                if grad is not None and (not grad.is_contiguous() or grad.is_neg()
                                         or not p.is_contiguous() or p.is_neg()):
                    # Adam increments steps before the MPS kernel checks layouts.
                    group["fused"] = None
                    break

    def before_step(opt, args, kwargs):
        closure = args[1] if len(args) > 1 else kwargs.get("closure")
        if closure is None:
            check_gradients(opt)
            return

        def checked_closure():
            loss = closure()
            check_gradients(opt)
            return loss

        if len(args) > 1:
            return (args[0], checked_closure, *args[2:]), kwargs
        return args, dict(kwargs, closure=checked_closure)

    def after_load(opt):
        for index in indices:
            group = opt.param_groups[index]
            if group["fused"] and any(
                not value.is_contiguous() or value.is_neg()
                for p in group["params"] for key, value in opt.state.get(p, {}).items()
                if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
            ):
                group["fused"] = None

    optimizer.register_step_pre_hook(before_step)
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
            optimizer.param_groups[index]["fused"] = True
        _guard_auto_groups(optimizer, indices)
    return optimizer
