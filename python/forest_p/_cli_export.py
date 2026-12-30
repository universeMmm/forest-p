"""Output path checks and offline byte verification for CLI training exports."""

from hashlib import sha256
import importlib.util
import math
from pathlib import Path
import re
import sys
import unicodedata


def _key(path):
    name = str(path.resolve())
    if sys.platform in ("win32", "darwin"):
        name = unicodedata.normalize("NFC", name).casefold()
    return Path(name)


def check_paths(args):
    """Reject predictable conflicts before importing or training the recipe."""
    if args.omit_frozen and args.checkpoint_dir is None:
        raise ValueError("--omit-frozen requires --checkpoint-dir")
    seen = set()
    for label, path in (("--output", args.output), ("--export-weights", args.export_weights),
                        ("--export-adapter", args.export_adapter)):
        if path is None:
            continue
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Use a new {label} destination")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"Create the {label} parent directory first")
        target = _key(path)
        if args.command == "resume-root" and target.is_relative_to(_key(args.checkpoint_dir)):
            raise ValueError(f"Keep {label} outside the original checkpoint directory")
        if target in seen:
            raise ValueError("Use separate paths for --output and the model export")
        seen.add(target)
        for folder in (args.checkpoint_dir, args.history_dir):
            if folder and _key(folder).is_relative_to(target):
                raise ValueError(f"{label} conflicts with the checkpoint or history directory")
        if args.history_dir:
            from ._selection_history import _FILE
            if target.parent == _key(args.history_dir) and target.name.casefold().startswith(_FILE):
                raise ValueError(f"{label} conflicts with the timing database")
    if args.export_adapter and importlib.util.find_spec("peft") is None:
        raise ImportError("Install forest-p[lora] to export PEFT adapters")


def export(model, args):
    if args.export_weights:
        from .training import export_weights
        return export_weights(model, args.export_weights)
    from .hf import export_qv_adapter
    return dict(format="peft_qv", **export_qv_adapter(model, args.export_adapter, include_base_path=False))


def _verify_bytes(path, expected, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular export file")
    digest = sha256()
    count = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            count += len(block)
    if digest.hexdigest() != expected or (size is not None and count != size):
        raise ValueError("Exported bytes do not match the training receipt")


def inspect_export(data, path):
    """The caller supplies the location. Never follow paths stored in a receipt."""
    if "export" not in data:
        if path is not None or "export_seconds" in data:
            raise ValueError("This receipt has no model export")
        return {}
    item = data["export"]
    seconds = data.get("export_seconds")
    if (not isinstance(item, dict) or item.get("format") not in ("peft_qv", "state_dict")
            or type(seconds) not in (float, int) or not math.isfinite(seconds)
            or not 0 <= seconds <= data["elapsed_seconds"]):
        raise ValueError("Invalid export details")
    adapter = item["format"] == "peft_qv"
    hashes = ["sha256", "config_sha256"] if adapter else ["sha256"]
    counts = ["bytes", "tensor_count", "parameter_count"] if adapter else ["bytes", "tensors"]
    if (set(item) != {"format", *hashes, *counts}
            or any(type(item[k]) is not str or not re.fullmatch("[a-f0-9]{64}", item[k]) for k in hashes)
            or any(type(item[k]) is not int or item[k] <= 0 for k in counts)):
        raise ValueError("Invalid export metadata")
    if path is not None:
        if adapter:
            if (path.is_symlink() or not path.is_dir() or
                    {p.name for p in path.iterdir()} != {"adapter_config.json", "adapter_model.safetensors"}):
                raise ValueError("Expected the original two-file PEFT directory")
            _verify_bytes(path / "adapter_config.json", item["config_sha256"])
            path = path / "adapter_model.safetensors"
        _verify_bytes(path, item["sha256"], item["bytes"])
    return dict(export=item, export_seconds=seconds, export_verified=True if path is not None else None)

