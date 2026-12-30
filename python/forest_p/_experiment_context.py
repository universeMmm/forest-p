"""Local identity for reusing measurements of the same experiment workload."""

from hashlib import sha256
from importlib import metadata
import json
import os
import platform
import socket
import sys


_PACKAGES = ("forest-p", "torch", "transformers", "peft")
_VARIABLES = (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY",
    "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS", "MKL_NUM_THREADS", "MKL_DOMAIN_NUM_THREADS",
    "MKL_DYNAMIC", "GOMP_CPU_AFFINITY", "KMP_AFFINITY", "KMP_BLOCKTIME", "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
    "TOKENIZERS_PARALLELISM", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
    "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    "FOREST_P_STATIC_DISPATCH", "FOREST_P_MPS_FFN_SCALED_FP16", "LOCAL_RANK", "WORLD_SIZE",
    "PYTHONHASHSEED", "PYTHON_CPU_COUNT",
)


def _version(name):
    try:
        return metadata.version(name)
    except (metadata.PackageNotFoundError, OSError, KeyError, ValueError, NotImplementedError):
        # Base installations and source checkouts can lack distribution metadata.
        return None


def _read(probe, *args):
    """A restricted host can deny individual queries. Keep the remaining evidence."""
    if probe is None:
        return None
    try:
        return probe(*args)
    except (OSError, NotImplementedError):
        return None


def _cpu():
    # platform.processor() may launch a child process on Unix.
    affinity = _read(getattr(os, "sched_getaffinity", None), 0)
    logical = _read(os.cpu_count)
    # Python 3.13+ can query affinity again inside process_cpu_count().
    available = _read(os.process_cpu_count) if hasattr(os, "process_cpu_count") else logical
    return dict(identifier=os.environ.get("PROCESSOR_IDENTIFIER"), logical=logical,
                available=available, affinity=sorted(affinity) if affinity is not None else None)


def context_key(workload: str, environment: str) -> str:
    """Hash the workload, caller's environment revision and local runtime.

    Include device models, link conditions and other changes specific to the
    deployment in environment. Only the digest is returned. No device probes
    or training library imports are needed to read distribution versions.
    """
    for field, value in (("workload", workload), ("environment", environment)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a nonempty string")
    data = dict(
        schema="forest-p.experiment.v1", workload=workload, environment=environment,
        host=_read(socket.gethostname) or _read(platform.node), system=_read(platform.system),
        release=_read(platform.release), version=_read(platform.version), architecture=_read(platform.machine),
        cpu=_cpu(),
        python=dict(implementation=sys.implementation.name, version=sys.version, executable=sys.executable,
                    prefix=sys.prefix, base_prefix=sys.base_prefix, flags=tuple(sys.flags),
                    options=getattr(sys, "_xoptions", {})),
        source=__file__, packages={name: _version(name) for name in _PACKAGES},
        variables={name: os.environ.get(name) for name in _VARIABLES},
    )
    # Spawned interpreters can read an existing bytecode cache even with -B.
    # Keep the default digest unchanged. Only the active prefix affects the
    # key, without inspecting cache contents or exposing a path in reports.
    if sys.pycache_prefix:
        data["python"]["pycache_prefix"] = _read(os.path.abspath, sys.pycache_prefix) or sys.pycache_prefix
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("ascii")).hexdigest()
