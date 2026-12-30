"""Model inspection without tracing, calling forward or changing training state."""

from collections import Counter, defaultdict

from ._optional import require_torch


def _module_inventory(model, torch, warnings):
    from .nn import GELUMLP, ResidualRMSNorm, TokenEmbedding

    counts = {key: Counter() for key in ("forest_p", "pytorch", "custom")}
    limits = {}
    for path, layer in model.named_modules():
        name = path or "<root>"
        kind = type(layer)
        if kind in (GELUMLP, ResidualRMSNorm, TokenEmbedding):
            counts["forest_p"][kind.__name__] += 1
            if kind is GELUMLP:
                if not layer.training or layer._route_token is None:
                    limits[name] = "GELUMLP requires training mode and an attached compiled route."
            elif not layer.enabled:
                limits[name] = "The forest-p dispatcher is disabled on this module."
            elif kind is ResidualRMSNorm:
                if layer.weight is None or layer.eps is None:
                    limits[name] = "ResidualRMSNorm needs a weight and explicit epsilon for fused kernels."
                elif layer.weight.device.type not in ("mps", "cuda"):
                    limits[name] = "Fused ResidualRMSNorm requires MPS or CUDA."
            elif layer.weight.device.type != "mps":
                limits[name] = "The specialized TokenEmbedding backward requires MPS."
            elif (not layer.weight.requires_grad or layer.padding_idx is not None or layer.max_norm is not None
                  or layer.scale_grad_by_freq or layer.sparse):
                limits[name] = "TokenEmbedding requires a trainable weight and default embedding options."
        elif kind.__module__.startswith("torch."):
            counts["pytorch"][kind.__name__] += 1
        else:
            counts["custom"][f"{kind.__module__}.{kind.__qualname__}"] += 1

        if (isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
                and (layer.training or not layer.track_running_stats)):
            warnings.append(f"{name} uses batch statistics. HybridTrainer does not aggregate BatchNorm "
                            "statistics across shards and broadcasts rank 0 buffers.")
        if (isinstance(layer, (torch.nn.Embedding, torch.nn.EmbeddingBag))
                and layer.sparse and layer.weight.requires_grad):
            warnings.append(f"{name} can produce sparse gradients. Multi-rank reduction needs dense gradients.")

    return dict({key: dict(value) for key, value in counts.items()}, limitations=limits)


def model_compatibility(model) -> dict:
    """Inspect a torch.nn.Module and return a JSON-serializable static report.

    Counts include each registered module and Parameter object once. Shared
    names refer to the same Parameter object. Counts by dtype are elements.
    Payloads are per non-root replica per update, assuming all trainable
    gradients are present, before framing, grouping and compression. The
    download includes frozen parameters and all registered buffers.

    Static checks cannot see functional calls or prove kernel execution.
    For observed routing, consult HybridTrainer.report() or training_report().
    """
    torch = require_torch()
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    errors, warnings = [], []
    modules = _module_inventory(model, torch, warnings)
    names = defaultdict(list)
    for name, p in model.named_parameters(remove_duplicate=False):
        names[id(p)].append(name)
    shared = [aliases for aliases in names.values() if len(aliases) > 1]
    params = list(model.named_parameters())
    trainable = [(name, p) for name, p in params if p.requires_grad]
    state = params + list(model.named_buffers())
    devices = sorted({str(t.device) for _, t in state})
    if not trainable:
        errors.append("HybridTrainer needs at least one trainable parameter.")
    if len(devices) > 1 or any(t.device.type not in ("cpu", "cuda", "mps") for _, t in state):
        errors.append("Move all parameters and buffers to one CPU, CUDA or MPS device.")

    lazy = [name for name, t in state if torch.nn.parameter.is_lazy(t)]
    if lazy:
        errors.append(f"Initialize lazy tensors before training ({', '.join(lazy)}).")
    unsupported = [name for name, t in state if t.layout != torch.strided]
    if unsupported:
        errors.append(f"HybridTrainer needs dense strided state ({', '.join(unsupported)}).")
    invalid = [name for name, p in trainable if not p.is_floating_point()]
    if invalid:
        errors.append(f"Trainable parameters must be real floating point ({', '.join(invalid)}).")
    if any(not p.requires_grad for _, p in params):
        warnings.append("Frozen parameters still contribute to the full state download on every update.")
    if any(p.dtype != torch.float32 for _, p in trainable):
        warnings.append("Multi-rank reduction uses FP32 gradients before casting to each parameter's dtype.")

    total = active = frozen = by_dtype = upload = download = None
    if not lazy:
        by_dtype = Counter()
        for _, p in params:
            by_dtype[str(p.dtype)] += p.numel()
        total = sum(by_dtype.values())
        active = sum(p.numel() for _, p in trainable)
        frozen = total - active
        by_dtype = dict(by_dtype)
        upload = 4 * active
        if not unsupported:
            download = sum(t.numel() * t.element_size() for _, t in state)
    return dict(
        scope="static",
        execution="Functional calls and actual kernel dispatch are unobserved. "
                  "See HybridTrainer.report() or training_report() for recorded routing.",
        modules=modules,
        parameters=dict(total=total, trainable=active, frozen=frozen, by_dtype=by_dtype, shared=shared),
        hybrid=dict(devices=devices, errors=errors, warnings=warnings,
                    payload_basis="Uncompressed bytes per update per non-root replica with all gradients present.",
                    gradient_upload_bytes=upload, state_download_bytes=download),
    )
