"""Optional single-GPU comparisons at one hotspot or across the same decoder."""

from importlib.metadata import version

import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.tiny_decoder import EPS, TinyDecoder


class _LigerResidualNorm(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, update, residual, weight, eps):
        # offset=0 preserves ordinary RMSNorm. "gemma" multiplies the scale
        # in FP32, then casts the output back. Preserve upstream gradients.
        return self.function.apply(update, residual, weight, eps, 0.0, "gemma", False)


class _TransformerEngineResidualNorm(nn.Module):
    def __init__(self, norm, weight):
        super().__init__()
        norm.weight = weight
        # The decoder owns this same Parameter under its original checkpoint
        # key. TE must also see it in its own parameters to compute its VJP.
        object.__setattr__(self, "_norm", norm)

    def train(self, mode=True):
        self._norm.train(mode)
        return super().train(mode)

    def forward(self, update, residual, weight, eps):
        if self._norm.weight is not weight:
            self._norm.weight = weight
        summed = update + residual
        return self._norm(summed).to(summed.dtype), summed


class _LigerRMSNorm(nn.Module):
    def __init__(self, native, function):
        super().__init__()
        self.weight = native.weight
        self.eps = native.eps
        self.function = function

    def forward(self, x):
        return self.function.apply(x, self.weight, self.eps, 0.0, "gemma", False, None)


class _TransformerEngineLayer(nn.Module):
    """Expose the original weight/checkpoint key while the vendor owns its execution state."""

    def __init__(self, native, op):
        super().__init__()
        self.weight = native.weight
        op.weight = self.weight
        object.__setattr__(self, "_op", op)

    def train(self, mode=True):
        self._op.train(mode)
        return super().train(mode)

    def forward(self, x):
        if self._op.weight is not self.weight:
            self._op.weight = self.weight
        return self._op(x)


def _model_layers(model, vendor):
    """Build adapters for all remaining RMSNorms, plus the aligned TE GEMMs."""
    replacements = {}
    for path, layer in model.named_modules():
        if isinstance(layer, nn.RMSNorm):
            if vendor == "liger":
                from liger_kernel.ops.rms_norm import LigerRMSNormFunction

                replacement = _LigerRMSNorm(layer, LigerRMSNormFunction)
            else:
                from transformer_engine.pytorch import RMSNorm

                op = RMSNorm(layer.weight.numel(), eps=layer.eps, device=layer.weight.device,
                             params_dtype=layer.weight.dtype, zero_centered_gamma=False)
                replacement = _TransformerEngineLayer(layer, op)
            replacements[path] = replacement
        elif vendor == "transformer-engine" and isinstance(layer, nn.Linear) and path.startswith("blocks."):
            from transformer_engine.pytorch import Linear

            op = Linear(layer.in_features, layer.out_features, bias=False, device=layer.weight.device,
                        params_dtype=layer.weight.dtype, init_method=lambda weight: weight)
            replacements[path] = _TransformerEngineLayer(layer, op)
    return replacements


def configure_competitor(model, name):
    """Install a vendor implementation before optimizer construction/compilation."""
    if name not in ("liger", "transformer-engine", "liger-model", "transformer-engine-model"):
        raise ValueError(f"Unknown training competitor: {name}")
    if next(model.parameters()).device.type != "cuda":
        raise RuntimeError(f"{name} comparison requires the model on a CUDA device")
    return _install_competitor(model, name)


def _install_competitor(model, name):
    vendor = name.removesuffix("-model")
    blocks = list(model.blocks)
    try:
        if vendor == "liger":
            from liger_kernel.ops.fused_add_rms_norm import LigerFusedAddRMSNormFunction

            package = "liger-kernel"
            method = "LigerFusedAddRMSNormFunction (offset=0, gemma casting, out-of-place)"
            adapters = [_LigerResidualNorm(LigerFusedAddRMSNormFunction) for _ in blocks]
        else:
            from transformer_engine.pytorch import RMSNorm

            package = "transformer-engine"
            method = "PyTorch residual add + transformer_engine.pytorch.RMSNorm"
            adapters = []
            for block in blocks:
                weight = block.ffn_norm_weight
                norm = RMSNorm(weight.numel(), eps=EPS, device=weight.device, params_dtype=weight.dtype,
                               zero_centered_gamma=False)
                adapters.append(_TransformerEngineResidualNorm(norm, weight))
        replacements = {f"blocks.{i}.competitor_norm": adapter for i, adapter in enumerate(adapters)}
        if name.endswith("-model"):
            replacements.update(_model_layers(model, vendor))
        installed = version(package)
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"{name} dependency or CUDA adapter unavailable: {exc}") from exc
    for path, adapter in replacements.items():
        parent, _, attr = path.rpartition(".")
        setattr(model.get_submodule(parent), attr, adapter.train(model.training))
    model.competitor_name = name
    model.competitor_sites = tuple(replacements)
    return {"name": name, "package": package, "version": installed, "residual_method": method,
            "scope": "model" if name.endswith("-model") else "residual_norm",
            "replaced": len(replacements), "modules": list(replacements)}


def check_competitor_trace(name, events):
    """Require vendor forward and backward kernel launches in an untimed training step."""
    device_events = {event.name for event in events if event.device_type == torch.autograd.DeviceType.CUDA}
    vendor = name.removesuffix("-model")
    if vendor == "liger":
        candidates = device_events
        names = ("fused_add_rms_norm_forward", "fused_add_rms_norm_backward")
    elif vendor == "transformer-engine":
        candidates = {kernel for kernel in device_events if "transformer_engine" in kernel.lower()}
        names = ("rmsnorm_fwd", "rmsnorm_bwd")
    else:
        raise ValueError(f"Unknown training competitor: {name}")
    hits = {phase: sorted(kernel for kernel in candidates if marker in kernel.lower())
            for phase, marker in zip(("forward", "backward"), names)}
    if name == "liger-model":
        standalone = {k for k in candidates if "fused_add" not in k.lower()}
        for phase in ("forward", "backward"):
            hits["rms_norm_" + phase] = sorted(k for k in standalone if f"rms_norm_{phase}" in k.lower())
    if not all(hits.values()):
        raise RuntimeError(f"Missing identifiable {name} forward/backward device kernels: {hits}")
    return hits


def check_competitor_numerics(model):
    """Compare both outputs and all three gradients at the actual configured site."""
    block = model.blocks[0]
    weight = block.ffn_norm_weight
    dtype = model.activation_dtype
    device = weight.device
    rng = torch.Generator(device=device).manual_seed(617)

    def sample():
        return torch.randn(4, 7, weight.numel(), device=device, dtype=dtype, generator=rng)

    x, residual = sample().requires_grad_(), sample().requires_grad_()
    upstream = (sample(), sample())
    with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
        actual = block.competitor_norm(x, residual, weight, EPS)
        summed = x + residual
        reference = (F.rms_norm(summed, (weight.numel(),), weight, EPS).to(dtype), summed)
    inputs = (x, residual, weight)
    got = (*actual, *torch.autograd.grad(actual, inputs, upstream))
    want = (*reference, *torch.autograd.grad(reference, inputs, upstream))
    names = ("normalized", "summed", "grad_update", "grad_residual", "grad_weight")
    errors = {}
    for label, a, b in zip(names, got, want):
        atol, rtol = (0.08, 0.03) if dtype == torch.bfloat16 else (2e-5, 2e-5)
        if label == "summed":
            atol = rtol = 0
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=lambda msg: f"{label}: {msg}")
        errors[label] = (a - b).abs().max().item()
    result = {"dtype": str(dtype), "max_abs_error": errors}
    if getattr(model, "competitor_name", "").endswith("-model"):
        result["model"] = _check_model(model)
    return result


def _check_model(model):
    """Check logits, per-parameter gradients and each installed module's participation."""
    device = next(model.parameters()).device
    dtype = model.activation_dtype
    vocab = model.tokens.num_embeddings
    native = TinyDecoder(vocab, enabled=False, activation_dtype=dtype, config=model.config).to(device)
    native.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(vocab, (2, 64), device=device, generator=torch.Generator(device=device).manual_seed(618))
    observations = {path: {"forward": 0, "backward": 0} for path in model.competitor_sites}

    def observer(counts):
        def forward(module, args, output):
            counts["forward"] += 1
            y = output[0] if isinstance(output, tuple) else output
            def backward(gradient):
                counts["backward"] += 1
            y.register_hook(backward)
        return forward

    def run(network):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
            logits = network(ids)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab).float(), ids[:, 1:].reshape(-1))
        names, parameters = zip(*network.named_parameters())
        return logits.detach(), dict(zip(names, torch.autograd.grad(loss, parameters)))

    handles = []
    try:
        for path, counts in observations.items():
            adapter = model.get_submodule(path)
            # Observe the actual TE module. Liger calls its Triton autograd
            # function directly; check_competitor_trace checks those kernel launches.
            op = getattr(adapter, "_op", getattr(adapter, "_norm", adapter))
            handles.append(op.register_forward_hook(observer(counts)))
        actual, grads = run(model)
    finally:
        for handle in handles:
            handle.remove()
    expected, refs = run(native)
    if grads.keys() != refs.keys() or any(min(counts.values()) < 1 for counts in observations.values()):
        raise RuntimeError(f"Vendor model parameter set or execution evidence incomplete: {observations}")
    torch.testing.assert_close(actual, expected, rtol=.04 if dtype == torch.bfloat16 else 1e-3,
                               atol=.08 if dtype == torch.bfloat16 else 5e-4)
    differences = {}
    for name, grad in grads.items():
        reference = refs[name]
        difference = (grad - reference).norm() / reference.norm().clamp_min(1e-8)
        torch.testing.assert_close(difference, torch.zeros_like(difference), rtol=0,
                                   atol=.10 if dtype == torch.bfloat16 else .002,
                                   msg=lambda text: f"{name} gradient: {text}")
        differences[name] = difference.item()
    return {"logits_max_abs_error": (actual - expected).abs().max().item(),
            "gradient_relative_l2_errors": differences, "module_calls": observations}
