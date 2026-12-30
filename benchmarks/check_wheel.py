"""Check a forest-p wheel against this checkout without importing it or installing dependencies.

Run with python -B -S benchmarks/check_wheel.py path/to/forest_p-....whl
"""
import argparse
import ast
from email.parser import BytesParser
from email.policy import default
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PREPARE_MODULE = "forest_p_prepare"
PREPARE_ENTRY = ("console_scripts", "forest-p-prepare-imports", PREPARE_MODULE + ":main")
CLI_ENTRY = ("console_scripts", "forest-p", "forest_p.__main__:main")
ENTRY_POINTS = (CLI_ENTRY, PREPARE_ENTRY)


def _release():
    # setup.py can load build tools or PyTorch. Read only its literal base version.
    for stmt in ast.parse((ROOT / "setup.py").read_text(encoding="utf-8")).body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "version" for t in stmt.targets):
            return ast.literal_eval(stmt.value)
    raise ValueError("Missing base version in setup.py")


def _dependencies(metadata, torch_spec):
    # Deliberately limited to the simple extra markers and ranges used by this project.
    # Reject any unconditional dependency to keep the base install self-contained.
    expected = {"torch": {"torch": (torch_spec,)}}
    expected["ddp"] = dict(expected["torch"], numpy=())
    expected["hf"] = dict(expected["torch"], transformers=("<5", ">=4.51"))
    expected["lora"] = dict(expected["hf"], peft=("<0.19", ">=0.17"))
    expected["load"] = {"psutil": (">=5.9",)}
    extras = metadata.get_all("Provides-Extra", [])
    if sorted(extras) != sorted(expected):
        raise ValueError(f"Unexpected Provides-Extra declarations: {extras}")
    found = {extra: {} for extra in extras}
    for line in metadata.get_all("Requires-Dist", []):
        match = re.fullmatch(r"""([\w.-]+)([^;]*);extra==(["'])([\w.-]+)\3""", "".join(line.split()))
        if match is None:
            raise ValueError(f"Unexpected Requires-Dist declaration: {line}")
        name, spec, _, extra = match.groups()
        name = name.lower()
        if extra not in found or name in found[extra]:
            raise ValueError(f"Unexpected extra or repeated requirement: {line}")
        if spec.startswith("(") and spec.endswith(")"):
            spec = spec[1:-1]
        found[extra][name] = tuple(sorted(spec.split(","))) if spec else ()
    if found != expected:
        raise ValueError(f"Incorrect optional dependencies: expected {expected}, found {found}")
    return found


def check_wheel(wheel, *, source=ROOT / "python" / "forest_p"):
    """Compare every Python module byte-for-byte and enforce the optional dependency contract."""
    wheel = Path(wheel)
    with ZipFile(wheel) as archive:
        entries = archive.namelist()
        files = set(entries)
        if len(files) != len(entries):
            raise ValueError("Duplicate entries in wheel")
        metas = [n for n in files if n.endswith(".dist-info/METADATA")]
        if len(metas) != 1:
            raise ValueError("Expected a single dist-info/METADATA file")
        metadata = BytesParser(policy=default).parsebytes(archive.read(metas[0]), headersonly=True)
        version = metadata.get("Version", "")
        prefix = f"forest_p-{version}"
        if (metadata.get_all("Name") != ["forest-p"] or metadata.get_all("Version") != [version]
                or version.partition("+")[0] != _release() or metadata.get_all("Requires-Python") != [">=3.10"]
                or not wheel.name.startswith(prefix + "-") or wheel.suffix != ".whl"
                or metas[0] != f"{prefix}.dist-info/METADATA"):
            raise ValueError("Wheel name, version or Python compatibility does not match this checkout")

        modules = {f"forest_p/{p.relative_to(source).as_posix()}": p for p in source.rglob("*.py")}
        if "forest_p/__init__.py" not in modules:
            raise ValueError(f"Missing forest_p sources under {source}")
        if "forest_p/__main__.py" not in modules:
            raise ValueError("Missing forest-p CLI source")
        launcher = source.parent / (PREPARE_MODULE + ".py")
        if not launcher.is_file() or "forest_p/prepare_imports.py" not in modules:
            raise ValueError("Missing preparation launcher or script source")
        modules[launcher.name] = launcher
        packaged = {n for n in files if n.endswith(".py")}
        if packaged != modules.keys():
            raise ValueError(f"Missing Python modules {sorted(modules.keys() - packaged)}. "
                             f"Unexpected modules {sorted(packaged - modules.keys())}")
        for name, path in sorted(modules.items()):
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"Stale Python module {name}")
        entry_file = f"{prefix}.dist-info/entry_points.txt"
        if entry_file not in files:
            raise ValueError("Missing wheel entry points")
        lines = archive.read(entry_file).decode("utf-8").splitlines()
        declaration = [line.strip() for line in lines if line.strip()]
        commands = [tuple(part.strip() for part in line.split("=")) for line in declaration[1:]]
        if (declaration[:1] != ["[console_scripts]"]
                or sorted(commands) != sorted((name, target) for _, name, target in ENTRY_POINTS)):
            raise ValueError("Unexpected wheel entry points")

        # Native builds carry a local version tag for each requested extension.
        tags = version.partition("+")[2].split(".")
        binaries = []
        torch_spec = ">=2.7"
        payload = {n for n in files - packaged if not n.startswith(prefix + ".dist-info/") and not n.endswith("/")}
        if tags[0].startswith("torch"):
            build = "forest_p/_cuda_build.json"
            if build not in payload:
                raise ValueError("Missing CUDA build metadata")
            cuda = json.loads(archive.read(build))
            if not isinstance(cuda, dict) or not isinstance(cuda.get("torch_version"), str):
                raise ValueError("Missing CUDA torch_version")
            torch_spec = "==" + cuda["torch_version"]
            payload.remove(build)
            binaries.append("_C")
        for tag, stem in (("rice", "_exponent_rice"), ("exactgrad", "_exact_gradient_planes")):
            if tag in tags:
                binaries.append(stem)
        for stem in binaries:
            matches = {n for n in payload if re.fullmatch(rf"forest_p/{stem}(?:\.[^/]+)?\.(?:so|pyd)", n)}
            if len(matches) != 1:
                raise ValueError(f"Expected one extension {stem}")
            path, = matches
            if path.endswith("-darwin.so") and b"/Users/" in archive.read(path):
                raise ValueError("macOS extension contains a local user path. Rebuild with SOURCE_DATE_EPOCH.")
            payload -= matches
        if payload:
            raise ValueError(f"Unexpected wheel payload: {sorted(payload)}")
        extras = _dependencies(metadata, torch_spec)
    digest = sha256()
    with wheel.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return dict(wheel=wheel.name, version=version, sha256=digest.hexdigest(), modules=len(modules),
                extensions=binaries, extras=extras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    try:
        report = check_wheel(args.wheel)
    except (BadZipFile, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
