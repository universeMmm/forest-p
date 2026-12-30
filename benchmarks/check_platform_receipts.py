"""Audit successful validate_platform receipts against one wheel, using only Python's standard library.

This checks consistency and requested coverage. Receipts are self-reported
measurements, not proof of hardware, identity, or independent machines.
"""
import argparse
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_wheel import check_wheel
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_platform import MODELS, TOLERANCE, _device, _loss, _Rejected, _version


def _expect(condition, message):
    if not condition:
        raise ValueError(message)


def _installation(install, wheel):
    _expect(install.get("wheel_sha256") == wheel["sha256"], "missing or different wheel digest")
    _expect(install["forest_p"] == wheel["version"].partition("+")[0] and type(install["modules"]) is int
            and install["modules"] == wheel["modules"] and install["torch"]
            and _version(install["torch"]) == install["torch"], "installation mismatch")
    python, platform = install["python"], install["platform"]
    _expect(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", python)
            and tuple(map(int, python.split("."))) >= (3, 10, 0), "invalid Python version")
    _expect(platform in ("darwin", "linux", "win32"), "unknown platform")
    if wheel["extensions"]:
        # Match the interpreter and OS tags produced by this project's native
        # builds. The receipt does not reveal CPU architecture or ABI flags.
        _, interpreter, _, tags = wheel["wheel"].removesuffix(".whl").rsplit("-", 3)
        prefixes = dict(darwin=("macosx_",), linux=("linux_", "manylinux", "musllinux_"), win32=("win",))
        _expect(interpreter == "cp" + "".join(python.split(".")[:2]) and any(
            tag.startswith(prefixes[platform]) for tag in tags.split(".")), "native wheel target mismatch")
    if "_C" in wheel["extensions"]:
        _expect(install["torch"] == _version(wheel["cuda_build"]["torch_version"]), "CUDA wheel torch mismatch")


def _cuda(evidence, index, wheel):
    required = "_C" in wheel["extensions"]
    count = evidence["device_count"]
    version = evidence["torch_cuda_version"]
    capability = evidence["compute_capability"]
    loaded, supported = evidence["extension_loaded"], evidence["device_supported"]
    _expect(evidence["available"] is True and type(count) is int and index < count <= sys.maxsize
            and isinstance(version, str) and re.fullmatch(r"\d{1,3}\.\d{1,3}(?:\.\d{1,3})?", version, re.ASCII)
            and type(capability) is list and len(capability) == 2 and capability[0] > 0
            and all(type(v) is int and 0 <= v <= 999 for v in capability), "invalid CUDA preflight")
    _expect(evidence["extension_required"] is required and loaded is required and supported is required,
            "invalid CUDA extension evidence")
    if required:
        build = wheel["cuda_build"]
        _expect(version == build["cuda_version"], "CUDA runtime mismatch")
        # Mirror forest_p._backend._supports_capability without importing PyTorch.
        targets = build["arch_list"].split(";")
        _expect(all(re.fullmatch(r"[1-9][0-9]*\.[0-9](?:\+PTX)?", item) for item in targets),
                "invalid CUDA build targets")
        actual = tuple(capability)
        for target in targets:
            arch = tuple(map(int, target.removesuffix("+PTX").split(".")))
            if actual == arch or target.endswith("+PTX") and actual >= arch:
                break
        else:
            raise ValueError("capability not included in wheel")


def _hf(row, device, installation):
    if row["status"] == "skipped":
        if row["reason"] == "not_requested":
            _expect(set(row) == {"reason", "status"} and "transformers" not in installation, "inconsistent model skip")
        else:
            _expect(set(row) == {"reason", "status", "model"}
                    and row["reason"] == "transformers_not_installed" and row["model"] in MODELS
                    and installation["transformers"] is None, "invalid model skip")
        return None
    model = row["model"]
    _expect(set(row) == {"status", "model", "device", "steps", "valid_targets", "validation_loss"}
            and row["status"] == "passed" and model in MODELS and installation["transformers"]
            and _version(installation["transformers"]) == installation["transformers"]
            and type(row["steps"]) is int and row["steps"] == 2 and type(row["valid_targets"]) is int
            and row["valid_targets"] == (10 if model == "bert" else 38), "invalid model evidence")
    _device(row["device"], device)
    _loss(row["validation_loss"])
    return model


def _audit(receipt, wheel):
    _expect(receipt["passed"] is True and receipt["stage"] == "complete" and "error" not in receipt,
            "incomplete platform validation")
    install = receipt["installation"]
    _installation(install, wheel)
    platform, device = install["platform"], receipt["device"]
    _expect(re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]{0,2})", device), "invalid target")
    if device.startswith("cuda:"):
        index = int(device[5:])
        _expect(index <= 127 and platform in ("win32", "linux"), "invalid CUDA target")
        _cuda(receipt["cuda"], index, wheel)
    else:
        _expect("cuda" not in receipt and (device != "mps" or platform == "darwin"), "inconsistent target")

    _expect(receipt["checkpoint_preflight"] == "passed" and receipt["verified_checkpoint_steps"] == [2, 4, 5]
            and all(type(v) is int for v in receipt["verified_checkpoint_steps"]), "invalid checkpoint evidence")
    runs = receipt["runs"]
    required = {"cpu_reference": ("cpu", 5, None), "target": (device, 5, None),
                "checkpoint": (device, 2, 0), "resume": (device, 5, 2)}
    _expect(set(runs) == set(required), "incomplete run sequence")
    for name, (target, steps, cursor) in required.items():
        row = runs[name]
        _device(row["device"], target)
        _expect(type(row["steps"]) is int and row["steps"] == steps and type(row["resumed_from_step"]) is type(cursor)
                and row["resumed_from_step"] == cursor, "invalid step counts")
        for field in ("loss", "validation"):
            _loss(row[field])
    _expect(receipt["tolerance"] == TOLERANCE and runs["resume"]["validation"] < runs["checkpoint"]["validation"],
            "invalid tolerance or no validation improvement")
    gaps = {}
    for field in ("loss", "validation"):
        values = [runs[key][field] for key in ("cpu_reference", "target", "resume")]
        gaps[field] = max(values) - min(values)
        _expect(gaps[field] <= TOLERANCE, "quality threshold exceeded")
    _expect(receipt["max_abs_difference"] == gaps and all(type(x) in (int, float)
            for x in receipt["max_abs_difference"].values()), "inconsistent differences")
    return platform + "/" + device.split(":")[0], _hf(receipt["hf"], device, install), gaps


def summarize(receipts, wheel, *, require=(), hf=None):
    """Count environments by OS and device family, never by machine or GPU count."""
    _expect(receipts and (hf is None or hf in MODELS), "missing receipts or unknown model")
    groups = {}
    for i, row in enumerate(receipts, 1):
        try:
            key, model, gaps = _audit(row, wheel)
        except (_Rejected, KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, (_Rejected, ValueError)) else "malformed receipt"
            raise ValueError(f"receipt {i} failed verification ({reason})") from exc
        item = groups.setdefault(key, dict(receipts=0, models=[], skipped_hf=0, max_loss_gap=0., max_validation_gap=0.))
        item["receipts"] += 1
        if model is None:
            item["skipped_hf"] += 1
        elif model not in item["models"]:
            item["models"].append(model)
            item["models"].sort()
        item["max_loss_gap"] = max(item["max_loss_gap"], gaps["loss"])
        item["max_validation_gap"] = max(item["max_validation_gap"], gaps["validation"])
    wanted = set(require or groups)
    missing = sorted(wanted - groups.keys())
    missing_model = sorted(k for k in wanted.intersection(groups) if hf and hf not in groups[k]["models"])
    return dict(passed=not missing and not missing_model, version=wheel["version"], wheel_sha256=wheel["sha256"],
                coverage=groups, missing_targets=missing, requested_hf=hf, missing_hf=missing_model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--require", action="append", choices=("darwin/cpu", "darwin/mps", "linux/cpu", "linux/cuda",
                                                               "win32/cpu", "win32/cuda"),
                        help="Require a target family. Repeat for more than one.")
    parser.add_argument("--hf", choices=MODELS, help="Require this model on each requested or supplied target.")
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        wheel = check_wheel(args.wheel)
        if "_C" in wheel["extensions"]:
            with ZipFile(args.wheel) as archive:
                wheel["cuda_build"] = json.loads(archive.read("forest_p/_cuda_build.json"))
        reports = [_load(path) for path in args.receipts]
        result = summarize(reports, wheel, require=args.require, hf=args.hf)
    except (OSError, ValueError, RecursionError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
