import json
import os
import re
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


version = "0.4.0"
# Only users selecting the tensor adapter need PyTorch.
torch_requirement = "torch>=2.7"
extensions = []
commands = {}
options = {}
build_rice = os.environ.get("FOREST_P_BUILD_RICE") == "1"
build_exact_gradient = os.environ.get("FOREST_P_BUILD_EXACT_GRADIENT") == "1"
rice_name = "forest_p._exponent_rice"
exact_gradient_name = "forest_p._exact_gradient_planes"

if build_rice:
    if sys.implementation.name != "cpython":
        raise RuntimeError("Building the optional Rice codec requires CPython.")
    extensions.append(Extension(rice_name, ["csrc/exponent_rice.c"]))

if build_exact_gradient:
    if sys.implementation.name != "cpython":
        raise RuntimeError("Building the optional exact gradient transform requires CPython.")
    extensions.append(Extension(exact_gradient_name, ["csrc/exact_gradient_planes.c"]))

if os.environ.get("FOREST_P_BUILD_CUDA") == "1":
    if sys.platform not in {"linux", "win32"}:
        raise RuntimeError("Build the NVIDIA CUDA wheel on Linux or Windows. On macOS install the native wheel.")
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("Building the optional CUDA extension requires an installed CUDA-enabled PyTorch.") from exc
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 7):
        raise RuntimeError("forest-p requires PyTorch 2.7 or newer.")
    if torch.version.cuda is None:
        raise RuntimeError("Install a CUDA-enabled PyTorch build before building the CUDA wheel.")
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        if not torch.cuda.is_available():
            raise RuntimeError("Set TORCH_CUDA_ARCH_LIST when building without a visible GPU.")
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    targets = os.environ["TORCH_CUDA_ARCH_LIST"].replace(";", " ").split()
    if not targets or any(not re.fullmatch(r"[1-9][0-9]*\.[0-9](?:\+PTX)?", item) for item in targets):
        raise ValueError("Use numeric TORCH_CUDA_ARCH_LIST targets such as '8.0 8.6+PTX'.")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(targets)
    build_info = {
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "arch_list": os.environ["TORCH_CUDA_ARCH_LIST"],
    }
    if sys.platform == "linux":
        build_info["cxx11_abi"] = torch.compiled_with_cxx11_abi()
    # A CUDA wheel uses the C++ ABI of the PyTorch build that produced it.
    torch_requirement = f"torch=={torch.__version__}"
    torch_release = str(torch.__version__).split("+", 1)[0]
    version += f"+torch{torch_release}.cu{torch.version.cuda.replace('.', '')}"
    for target in sorted(set(targets)):
        version += ".sm" + target.replace(".", "").replace("+PTX", "ptx")
    # Keep distinct targets and Linux libstdc++ ABIs in separate wheel and build paths.
    if "cxx11_abi" in build_info:
        version += f".abi{int(build_info['cxx11_abi'])}"
    extensions.append(CUDAExtension(
        "forest_p._C",
        ["csrc/residual_rms_norm.cu"],
        extra_compile_args={"nvcc": ["-O3"]},
    ))

    class CudaBuildPy(build_py):
        def run(self):
            super().run()
            target = Path(self.build_lib) / "forest_p" / "_cuda_build.json"
            target.write_text(json.dumps(build_info), encoding="utf-8")

    class DispatcherBuildExt(BuildExtension):
        def get_export_symbols(self, ext):
            # Windows setuptools normally requests PyInit__C. The dispatcher is
            # registered by static initializers when torch.ops.load_library loads the DLL.
            if sys.platform == "win32" and ext.name == "forest_p._C":
                return ext.export_symbols
            if ext.name in {rice_name, exact_gradient_name}:
                return build_ext.get_export_symbols(self, ext)
            return super().get_export_symbols(ext)

    commands = {"build_ext": DispatcherBuildExt, "build_py": CudaBuildPy}

# Separate build paths keep optional binaries out of subsequent pure-Python builds.
if build_rice:
    version += ".rice" if "+" in version else "+rice"
if build_exact_gradient:
    version += ".exactgrad" if "+" in version else "+exactgrad"
if "+" in version:
    options["build"] = {"build_base": f"build/{version}"}

setup(version=version, extras_require={"torch": [torch_requirement]}, ext_modules=extensions,
      cmdclass=commands, options=options)
