import json
import os
import re
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


version = "0.5.0.dev54"
# Only users selecting the tensor adapter need PyTorch.
torch_requirement = "torch>=2.7"
extensions = []
commands = {}
options = {}
build_rice = os.environ.get("FOREST_P_BUILD_RICE") == "1"
build_exact_gradient = os.environ.get("FOREST_P_BUILD_EXACT_GRADIENT") == "1"
rice_name = "forest_p._exponent_rice"
exact_gradient_name = "forest_p._exact_gradient_planes"

# CPython's macOS compiler flags enable debug information. In a release
# wheel the linker would retain local object paths and build timestamps.
reproducible_macos = sys.platform == "darwin" and "SOURCE_DATE_EPOCH" in os.environ
codec_flags = ["-g0"] if reproducible_macos else []

if build_rice:
    if sys.implementation.name != "cpython":
        raise RuntimeError("Building the optional Rice codec requires CPython.")
    extensions.append(Extension(rice_name, ["csrc/exponent_rice.c"], extra_compile_args=codec_flags.copy()))

if build_exact_gradient:
    if sys.implementation.name != "cpython":
        raise RuntimeError("Building the optional exact gradient transform requires CPython.")
    extensions.append(Extension(exact_gradient_name, ["csrc/exact_gradient_planes.c"], extra_compile_args=codec_flags.copy()))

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
    # Do not reuse debug objects built without SOURCE_DATE_EPOCH.
    suffix = "-release" if reproducible_macos else ""
    options["build"] = {"build_base": f"build/{version}{suffix}"}

if "SOURCE_DATE_EPOCH" in os.environ:
    import gzip
    import tarfile
    import tempfile
    from setuptools.command.sdist import sdist

    class ReproducibleSdist(sdist):
        """Keep setuptools' release tree and normalize the PEP 517 archive."""

        def make_archive(self, base_name, format, root_dir=None, base_dir=None, owner=None, group=None):
            if format != "gztar":
                return super().make_archive(base_name, format, root_dir, base_dir, owner, group)
            raw = os.environ["SOURCE_DATE_EPOCH"]
            if not re.fullmatch(r"[0-9]+", raw) or int(raw) > 0xffffffff:
                raise ValueError("SOURCE_DATE_EPOCH must be an integer in [0, 4294967295] for gzip")
            epoch = int(raw)

            def normalize(member):
                if not (member.isdir() or member.isfile()):
                    raise ValueError(f"Unexpected source archive entry: {member.name}")
                member.mtime = epoch
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
                return member

            tree = Path(root_dir or ".") / base_dir
            target = Path(f"{base_name}.tar.gz")
            if not self.dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                    staged = Path(tmp) / target.name
                    with staged.open("wb") as dest, gzip.GzipFile(filename="", mode="wb", fileobj=dest,
                                                                  mtime=epoch, compresslevel=9) as stream:
                        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
                            # tarfile recursively visits directory entries in sorted order.
                            archive.add(tree, arcname=tree.name, filter=normalize)
                    staged.replace(target)
            return str(target)

    commands["sdist"] = ReproducibleSdist

hf_requirements = [torch_requirement, "transformers>=4.51,<5"]
setup(version=version, extras_require={"torch": [torch_requirement], "hf": hf_requirements,
                                      "ddp": [torch_requirement, "numpy"],
                                      "lora": [*hf_requirements, "peft>=0.17,<0.19"],
                                      "load": ["psutil>=5.9"]},
      ext_modules=extensions, cmdclass=commands, options=options)
