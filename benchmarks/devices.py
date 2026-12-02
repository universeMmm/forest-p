"""Device validation, synchronization and untimed evidence for the training benchmark."""

import os
import platform
import subprocess
import sys
from contextlib import nullcontext
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from unittest.mock import patch

import forest_p
import torch
from forest_p import backend_info, select_device


def activation_dtype(device, precision="auto"):
    if device.type == "cuda" and precision in ("auto", "bf16"):
        with torch.cuda.device(device):
            if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
                return torch.bfloat16
        if precision == "bf16":
            raise RuntimeError("The selected NVIDIA GPU does not support native BF16; select fp32.")
    return torch.bfloat16 if precision == "bf16" else torch.float32


def select(name, precision, *, require_fast_path=False):
    device = select_device(name)
    name = device.type
    info = backend_info(device)
    if not info["available"]:
        raise RuntimeError(f"{name} is unavailable: {info['reason']}")
    if require_fast_path and name != "cpu" and not info["device_supported"]:
        raise RuntimeError(f"Cannot benchmark the forest-p {name} operator: {info['reason']}")
    dtype = activation_dtype(device, precision)
    if require_fast_path and name == "mps" and ("bfloat16" if dtype == torch.bfloat16 else "float32") not in info["dtypes"]:
        raise RuntimeError(f"forest-p Metal does not support {dtype} on this host")
    if name == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device, dtype


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _mps_attention_operator(qkv):
    for suffix in ("", "_d16"):
        module = "forest_p._mps_attention" + suffix
        try:
            attention = import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                raise
            continue  # Previous wheels can lack one or both Metal routes.
        if attention.supports(qkv):
            s512_training = getattr(attention, "s512_training", None)
            if s512_training is not None and s512_training(qkv):
                suffix = "_s512"
            return "forest_p::mps_packed_causal_attention" + suffix
    return None


def profile(session, enabled, competitor=None):
    from torch.profiler import ProfilerActivity

    device = session.device
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    routes = nullcontext()
    if enabled and device.type == "mps":
        ops = import_module("forest_p._torch_ops")
        if hasattr(ops, "_route"):
            # This untimed backend probe verifies every eligible kernel even when
            # the session's live learner would currently choose a native candidate.
            routes = patch.object(ops, "_route", lambda *args: True)
    with routes:
        session.step()  # Exclude compilation-generated events.
        sync(device)
        with torch.profiler.profile(activities=activities) as trace:
            session.step()
            sync(device)
    events = trace.events()
    if device.type == "cuda":
        durations = {}
        for event in events:
            if event.device_type == torch.autograd.DeviceType.CUDA:
                durations[event.name] = durations.get(event.name, 0.0) + event.time_range.elapsed_us()
        if not durations:
            raise RuntimeError("No CUDA device events recorded; check CUPTI and profiler permissions.")
        hits = {part: [name for name in durations if part in name]
                for part in ("residual_rms_forward", "residual_rms_backward")}
        evidence = {"source": "CUDA device kernel events", "kernels_us": durations}
    else:
        # These dispatcher ops have MPS implementations only. Waiting on MPS completes
        # the submitted work. CPU event duration is not Metal kernel execution time.
        if not events:
            raise RuntimeError("PyTorch profiler returned no training events")
        names = ("forest_p::mps_residual_rms_norm", "forest_p::mps_residual_rms_norm_backward")
        hits = {name: sum(event.name == name for event in events) for name in names}
        evidence = {"source": "MPS dispatcher calls and device synchronization" if device.type == "mps"
                    else "PyTorch CPU native control"}
    expected = enabled and device.type != "cpu"
    if any(bool(hit) != expected for hit in hits.values()):
        raise RuntimeError(f"Training backend evidence mismatch on {device} (enabled={enabled}): {hits}")
    if device.type == "mps":
        from forest_p._mps_mlp import supports

        fp32_ffn = ("forest_p::mps_gelu_mlp", "forest_p::mps_gelu_mlp_backward")
        half_ffn = ("forest_ffn_half::forward", "forest_ffn_half::backward")
        mlp_hits = {name: sum(event.name == name for event in events) for name in fp32_ffn + half_ffn}
        config = session.config
        block = session.model.blocks[0]
        x = block.ffn[0].weight.new_empty((config.batch, config.length, config.width), dtype=session.dtype,
                                         requires_grad=True)
        layout = getattr(session, "norm_layout", "legacy")
        plain_count = 0
        if enabled and layout in ("standalone", "combined"):
            from forest_p._mps_plain_norm import supports as supports_plain_norm

            input_grad = session.model.tokens.weight.requires_grad or session.model.positions.weight.requires_grad
            for layer in session.model.blocks:
                norm = layer.attention_norm
                plain_count += input_grad and norm.weight.requires_grad and supports_plain_norm(x, norm.weight, norm.eps)
                if layout == "combined":
                    break  # Every subsequent norm consumes a carried residual.
                input_grad = input_grad or any(p.requires_grad for p in layer.parameters())
            if layout == "standalone":
                norm = session.model.final_norm
                plain_count += input_grad and norm.weight.requires_grad and supports_plain_norm(x, norm.weight, norm.eps)
        plain_name = "forest_p::mps_rms_norm"
        hits[plain_name] = sum(event.name == plain_name for event in events)
        if hits[plain_name] != plain_count:
            raise RuntimeError(f"Expected {plain_count} MPS RMSNorm forward calls in {layout}, observed {hits[plain_name]}")
        # Plain and residual RMSNorm share the same backward dispatcher op.
        if (all(p.requires_grad for p in session.model.parameters())
                and hits["forest_p::mps_residual_rms_norm_backward"] != hits["forest_p::mps_residual_rms_norm"] + plain_count):
            raise RuntimeError(f"MPS RMSNorm forward and backward call counts differ: {hits}")
        evidence.update(norm_layout=layout, dispatch="fixed eligible operators" if enabled else "native")
        expected_mlp = dict.fromkeys(mlp_hits, 0)
        if enabled and not torch.is_autocast_enabled("mps"):
            scaled = getattr(ops, "_mps_mlp_scaled_half", None)
            for layer in session.model.blocks:
                up, down = layer.ffn[0].weight, layer.ffn[2].weight
                if supports(x, up, down):
                    half = (scaled is not None and x.shape == scaled.SHAPE
                            and up.requires_grad and down.requires_grad and scaled.available())
                    for name in (half_ffn if half else fp32_ffn):
                        expected_mlp[name] += 1
        if mlp_hits != expected_mlp:
            raise RuntimeError(f"MPS FFN call mismatch: expected {expected_mlp}, observed {mlp_hits}")
        hits.update(mlp_hits)
        operator = None
        if enabled:
            qkv = x.new_empty((config.batch, config.length, 3, config.heads, config.width // config.heads),
                              requires_grad=True)
            operator = _mps_attention_operator(qkv)
        expected_attention = {}
        for suffix in ("", "_s512", "_d16"):
            name = "forest_p::mps_packed_causal_attention" + suffix
            calls = config.layers if name == operator else 0
            expected_attention[name] = expected_attention[name + "_backward"] = calls
        attention_hits = {name: sum(event.name == name for event in events) for name in expected_attention}
        if attention_hits != expected_attention:
            raise RuntimeError(f"MPS attention call mismatch: expected {expected_attention}, observed {attention_hits}")
        hits.update(attention_hits)
    if competitor:
        from benchmarks.competitors import check_competitor_trace
        evidence["competitor_kernels"] = check_competitor_trace(competitor, events)
    return {**evidence, "forest_hits": hits}


def metadata(device):
    module_path = Path(forest_p.__file__).resolve()
    try:
        dist = distribution("forest-p")
        installed = Path(dist.locate_file("forest_p/__init__.py")).resolve() == module_path
        package_version = dist.version if installed else None
    except PackageNotFoundError:
        package_version = None
    info = dict(python=sys.version, os=platform.platform(), machine=platform.machine(), torch=str(torch.__version__),
                forest_p=package_version, forest_p_module=str(module_path), backend=backend_info(device), device=str(device),
                cpu_threads=torch.get_num_threads())
    if device.type == "cuda":
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,name,driver_version,power.limit", "--format=csv,noheader"],
                text=True, timeout=10).splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            driver = [f"nvidia-smi unavailable: {exc}"]
        props = torch.cuda.get_device_properties(device)
        info.update(cuda=torch.version.cuda, gpu=props.name, gpu_uuid=str(getattr(props, "uuid", "unavailable")),
                    vram=props.total_memory, sm=torch.cuda.get_device_capability(device), driver_inventory=driver,
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    elif device.type == "mps":
        info["pytorch_enable_mps_fallback"] = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
        info["recommended_max_memory_bytes"] = torch.mps.recommended_max_memory()
    if sys.platform == "darwin":
        try:
            info["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                   text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return info
