"""Validate a wheel installation on one explicit device, offline.

Run from the extracted source bundle with forest-p and torch installed.
Each example runs in a fresh invocation of this Python interpreter.
CUDA targets are checked before training. With an explicit CUDA wheel
the extension must load and cover the requested device architecture.
These checks do not execute the optional fused kernel.
Before the first training job the script tests checkpoint publication
and cleanup using a fresh temporary directory under the chosen work path.
The receipt compares final training and validation losses. It does not
compare model weights or measure throughput.

  python benchmarks/validate_platform.py --device cpu
  python benchmarks/validate_platform.py --device mps --hf bert --output receipt.json
  python benchmarks/validate_platform.py --device cuda:0 --wheel FILE.whl
"""
import argparse
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_installation import check_installation
from benchmarks.check_wheel import ROOT
from benchmarks.compare_qwen_cluster import _finite, _unique
from benchmarks.report import write_json_atomic
from benchmarks.validate_qwen_recovery import snapshot


TOLERANCE = 2.e-4
MODELS = ("bert", "gpt2", "qwen2", "llama", "deepseek_v2", "deepseek_v3")


class _Rejected(Exception):
    """Only fixed, public reason codes may be included in receipts."""


def _require(condition, code):
    if not condition:
        raise _Rejected(code)


def _version(value):
    # Exclude arbitrary local build tags from shareable receipts.
    public = value.partition("+")[0] if isinstance(value, str) else ""
    return public if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:\.?[a-z]{1,4}[0-9]+)?", public) else None


_VERIFY_INSTALLATION = """
import json, runpy, sys
from importlib import metadata, util
from pathlib import Path
origin, versions = sys.argv[1:3]
sys.argv = sys.argv[3:]
if sys.path and sys.path[0] == "":
    sys.path[0] = str(Path(sys.argv[0]).parent)
spec = util.find_spec("forest_p")
if not spec or not spec.origin or Path(spec.origin).resolve() != Path(origin):
    sys.exit(86)
try:
    if any(metadata.version(name) != v for name, v in json.loads(versions).items()):
        sys.exit(86)
except metadata.PackageNotFoundError:
    sys.exit(86)
"""

_RUN_VERIFIED = _VERIFY_INSTALLATION + """
runpy.run_path(sys.argv[0], run_name="__main__")
"""

# Use the example's import path but stop before running it. CUDA initialization
# stays in a disposable process. Never forward arbitrary driver or loader errors.
_CUDA_PREFLIGHT = _VERIFY_INSTALLATION + """
try:
    import torch
except Exception:
    sys.exit(87)
device = sys.argv[2]
index = int(device[5:])
row = dict(device=device, torch_cuda_version=torch.version.cuda, available=False)
if torch.version.cuda is not None and torch.cuda.is_available():
    row.update(available=True, device_count=torch.cuda.device_count())
    if index < row["device_count"]:
        row["compute_capability"] = torch.cuda.get_device_capability(index)
        import forest_p
        backend = forest_p.backend_info(device)
        row.update(extension_loaded=backend["extension_loaded"], device_supported=backend["device_supported"])
print(json.dumps(row))
"""


def _child(script, flags, timeout, info, *, probe=False):
    versions = {"forest-p": info["version"], "torch": info["optional_versions"]["torch"]}
    if script == "train_hf.py":
        versions["transformers"] = info["optional_versions"]["transformers"]
    cmd = [sys.executable, "-B", "-c", _CUDA_PREFLIGHT if probe else _RUN_VERIFIED,
           info["import_path"], json.dumps(versions), str(ROOT / "examples" / script), *flags]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    # Both single-device examples run in-process. run() kills and reaps the
    # direct child on timeout. No cluster launcher or worker pool is started.
    child = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    _require(child.returncode != 86, "child_installation_mismatch")
    if probe:
        _require(child.returncode != 87, "torch_import_failed")
    _require(child.returncode == 0, "cuda_probe_failed" if probe else "example_failed")
    invalid = "invalid_cuda_probe" if probe else "invalid_example_json"
    try:
        row = json.loads(child.stdout.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=_finite, parse_constant=_finite)
    except (ValueError, OverflowError, RecursionError):
        raise _Rejected(invalid) from None
    _require(isinstance(row, dict), invalid)
    return row


def _example(script, device, steps, flags, timeout, info):
    return _child(script, ["--device", device, "--steps", str(steps), *flags], timeout, info)


def _cuda_preflight(device, timeout, info, receipt):
    row = _child("train_transformer.py", ["--device", device], timeout, info, probe=True)
    _require(row.get("device") == device, "device_mismatch")
    version, available = row.get("torch_cuda_version"), row.get("available")
    _require("torch_cuda_version" in row and type(available) is bool and (
        (version is None and not available) or
        (isinstance(version, str) and re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}(?:\.[0-9]{1,3})?", version))),
        "invalid_cuda_probe")
    receipt.update(torch_cuda_version=version, available=available)
    _require(version is not None, "torch_no_cuda")
    _require(available, "cuda_unavailable")
    count = row.get("device_count")
    _require(type(count) is int and 0 <= count <= sys.maxsize, "invalid_cuda_probe")
    receipt["device_count"] = count
    _require(count > 0, "cuda_unavailable")
    _require(int(device[5:]) < count, "cuda_index_out_of_range")
    capability = row.get("compute_capability")
    loaded, supported = row.get("extension_loaded"), row.get("device_supported")
    _require(type(capability) is list and len(capability) == 2
             and all(type(x) is int and 0 <= x <= 999 for x in capability) and capability[0] > 0
             and type(loaded) is bool and type(supported) is bool and (loaded or not supported),
             "invalid_cuda_probe")
    receipt.update(compute_capability=capability, extension_loaded=loaded, device_supported=supported)
    if receipt["extension_required"]:
        _require(loaded, "cuda_extension_not_loaded")
        _require(supported, "cuda_extension_unsupported")


def _loss(value):
    _require(type(value) in (int, float) and 0 <= value <= sys.float_info.max, "invalid_loss")
    return value


def _device(actual, expected):
    _require(actual == expected or (expected == "mps" and actual == "mps:0"), "device_mismatch")
    return actual


def _storage_error(exc, code):
    if exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206:
        return "checkpoint_path_too_long"
    return code


def _checkpoint_preflight(folder):
    """Exercise publication at full path depth in the disposable training workspace."""
    directory = folder / ("forest-p-v1-" + "0" * 64)
    staging = directory / ".pending-precheck"
    other = directory / ".pending-conflict"
    blob = b"checkpoint-test"
    target = directory / f"{0:020d}-{0:020d}-{sha256(blob).hexdigest()}.pt"
    error = "checkpoint_write_failed"
    try:
        directory.mkdir(mode=0o700)
        with staging.open("xb") as output:
            output.write(blob)
            output.flush()
            os.fsync(output.fileno())
        with other.open("xb") as output:
            output.write(b"different")
        error = "checkpoint_hardlink_failed"
        os.link(staging, target)
        _require(not target.is_symlink() and staging.samefile(target), error)
        if os.name == "posix":
            error = "checkpoint_sync_failed"
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        error = "checkpoint_conflict_check_failed"
        try:
            os.link(other, target)
        except FileExistsError:
            pass
        else:
            raise _Rejected(error)
        error = "checkpoint_cleanup_failed"
        staging.unlink()
        other.unlink()
        error = "checkpoint_read_failed"
        _require(target.read_bytes() == blob, error)
        error = "checkpoint_cleanup_failed"
        target.unlink()
        directory.rmdir()
    except OSError as exc:
        raise _Rejected(_storage_error(exc, error)) from None


def _checkpoint(folder, step):
    try:
        path, digest = snapshot(folder, step)
        _require(re.fullmatch(r"forest-p-v1-[0-9a-f]{64}", path.parent.name)
                 and re.fullmatch(r"[0-9]{20}-[0-9]{20}-[0-9a-f]{64}", path.stem)
                 and path.stat().st_size > 0, "invalid_checkpoint")
        return path, digest
    except (OSError, ValueError):
        raise _Rejected("invalid_checkpoint") from None


def _transformer(device, steps, cursor, folder, timeout, info):
    flags = ["--checkpoint-dir", str(folder)] if cursor is not None else []
    if cursor:
        flags.append("--resume")
    row = _example("train_transformer.py", device, steps, flags, timeout, info)
    devices = row.get("devices")
    _require(isinstance(devices, list) and len(devices) == 1 and "selection" in row
             and row["selection"] is None, "unexpected_device_selection")
    observed = _device(devices[0], device)
    _require(type(row.get("steps")) is int and row["steps"] == steps
             and "resumed_from_step" in row and type(row["resumed_from_step"]) is type(cursor)
             and row["resumed_from_step"] == cursor, "invalid_progress")
    return dict(device=observed, steps=steps, resumed_from_step=cursor,
                loss=_loss(row.get("loss")), validation=_loss(row.get("validation")))


def _hf(model, device, timeout, info):
    row = _example("train_hf.py", device, 2, ["--model", model], timeout, info)
    observed = _device(row.get("device"), device)
    # Five classification targets or 7 + 4 + 0 + 2 + 6 shifted tokens per step.
    expected = 10 if model == "bert" else 38
    _require(row.get("model") == model and row.get("local_weights") is False
             and type(row.get("optimizer_steps")) is int and row["optimizer_steps"] == 2
             and type(row.get("valid_targets")) is int and row["valid_targets"] == expected
             and type(row.get("trainable_parameters")) is int and row["trainable_parameters"] > 0,
             "invalid_hf_progress")
    return dict(status="passed", model=model, device=observed, steps=2, valid_targets=expected,
                validation_loss=_loss(row.get("validation_loss")))


def validate(device, *, wheel=None, hf=None, timeout=180, work_dir=None):
    """Return a path-free success or failure receipt, preserving completed stages."""
    result = dict(passed=False, stage="arguments", runs={}, tolerance=TOLERANCE,
                  hf=dict(status="skipped", reason="not_requested"))
    try:
        _require(isinstance(device, str) and re.fullmatch(r"cpu|mps|cuda:(0|[1-9][0-9]{0,2})", device)
                 and (not device.startswith("cuda:") or int(device[5:]) <= 127), "invalid_device")
        _require(type(timeout) in (int, float) and 0 < timeout < math.inf, "invalid_timeout")
        _require(hf is None or hf in MODELS, "invalid_hf_model")
        if hf:
            result["hf"] = dict(status="not_run", model=hf)
        result.update(device=device, stage="installation")
        info = check_installation(wheel, skip_replay=True)
        _require(info["passed"] is True, "installation_mismatch")
        versions = info["optional_versions"]
        installed = dict(forest_p=_version(info["version"]), modules=info["modules"],
                         torch=_version(versions["torch"]), python=".".join(map(str, sys.version_info[:3])),
                         platform=sys.platform)
        result["installation"] = installed
        if wheel is not None:
            installed["wheel_sha256"] = info["wheel"]["sha256"]
        _require(versions["torch"], "torch_not_installed")

        runs = result["runs"]
        result["stage"] = "workspace"
        _require(work_dir is None or Path(work_dir).is_dir(), "invalid_work_dir")
        if device.startswith("cuda:"):
            result["stage"] = "cuda_preflight"
            result["cuda"] = dict(extension_required=wheel is not None and "_C" in info["wheel"]["extensions"])
            _cuda_preflight(device, timeout, info, result["cuda"])
        result["stage"] = "checkpoint_preflight"
        with TemporaryDirectory(dir=work_dir) as tmp:
            folder = Path(tmp)
            _checkpoint_preflight(folder)
            result["checkpoint_preflight"] = "passed"
            for stage, target, steps, cursor in (("cpu_reference", "cpu", 5, None), ("target", device, 5, None),
                                                  ("checkpoint", device, 2, 0), ("resume", device, 5, 2)):
                result["stage"] = stage
                runs[stage] = _transformer(target, steps, cursor, folder, timeout, info)
                if stage == "checkpoint":
                    committed = _checkpoint(folder, 2)
                elif stage == "resume":
                    _require(_checkpoint(folder, 2) == committed, "checkpoint_replaced")
                    for step in (4, 5):
                        path, _ = _checkpoint(folder, step)
                        _require(path.parent == committed[0].parent, "checkpoint_directory_changed")
                    result["verified_checkpoint_steps"] = [2, 4, 5]
            result["stage"] = "cleanup"

        result["stage"] = "comparison"
        gaps = result["max_abs_difference"] = {}
        for key in ("loss", "validation"):
            values = [runs[name][key] for name in ("cpu_reference", "target", "resume")]
            gaps[key] = max(values) - min(values)
        _require(max(gaps.values()) <= TOLERANCE, "loss_tolerance_exceeded")
        _require(runs["resume"]["validation"] < runs["checkpoint"]["validation"],
                 "validation_did_not_improve")

        if hf:
            result["stage"] = "hf"
            installed["transformers"] = _version(versions["transformers"])
            if not versions["transformers"]:
                result["hf"].update(status="skipped", reason="transformers_not_installed")
            else:
                result["hf"] = _hf(hf, device, timeout, info)
        result.update(passed=True, stage="complete")
    except _Rejected as exc:
        result["error"] = str(exc)
    except subprocess.TimeoutExpired:
        result["error"] = "timeout"
    except KeyboardInterrupt:
        result["error"] = "interrupted"
    except Exception as exc:
        # Exceptions and child logs can contain paths, account names and tokens.
        if result["stage"] == "checkpoint_preflight" and isinstance(exc, OSError):
            result["error"] = _storage_error(exc, "checkpoint_write_failed")
        else:
            result["error"] = "installation_mismatch" if result["stage"] == "installation" else "stage_failed"
    if result["stage"] == "hf" and not result["passed"]:
        result["hf"]["status"] = "failed"
    return result


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _Rejected("invalid_arguments")


def main(argv=None):
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                     allow_abbrev=False)
    parser.add_argument("--device", required=True, help="cpu, mps, or cuda:N with an explicit device index.")
    parser.add_argument("--wheel", type=Path, help="Verify the installed payload. For a CUDA target and a wheel "
                        "with _C, also require the extension to load and support the target.")
    parser.add_argument("--hf", nargs="?", const="bert", choices=MODELS,
                        help="Run a tiny random model if Transformers is installed (default bert).")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per example or preflight process.")
    parser.add_argument("--work-dir", type=Path, help="Existing parent for temporary checkpoints. "
                        "Prefer a short path on Windows. The filesystem must support hard links.")
    parser.add_argument("--output", type=Path, help="Also write the receipt to a new JSON file.")
    try:
        args = parser.parse_args(argv)
    except _Rejected:
        print(json.dumps(dict(passed=False, stage="arguments", error="invalid_arguments")))
        return 2
    target = args.output
    try:
        valid_target = target is None or (not target.exists() and not target.is_symlink() and target.parent.is_dir())
    except (OSError, ValueError):
        valid_target = False
    if not valid_target:
        print(json.dumps(dict(passed=False, stage="output", error="need_new_file_in_existing_directory")))
        return 1
    result = validate(args.device, wheel=args.wheel, hf=args.hf, timeout=args.timeout, work_dir=args.work_dir)
    if target is not None:
        try:
            write_json_atomic(target, result, overwrite=False, indent=2, trailing_newline=True)
        except (OSError, ValueError):
            if result["passed"]:
                result.update(passed=False, stage="output", error="publication_failed")
            else:
                result["publication_failed"] = True
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
