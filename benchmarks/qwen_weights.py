"""Inspect trusted local Qwen2 safetensors without constructing a model.

The fingerprint covers the sorted shard basenames, sizes and complete file
digests. Relocating a snapshot, using HF cache symlinks or reformatting the
index leaves it unchanged. Repacking equivalent tensors can change it.
Only weight files count toward files and bytes. The index is checked against
the actual keys and does not contribute a separate file to the fingerprint.
Check required dense Qwen2/2.5 parameter shapes even if both hosts have
the same incomplete snapshot. Extra tensors are included in the digest.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import stat


_BLOCK = 1024 * 1024
_MAX_METADATA = 16 * _BLOCK
_WEIGHTS = "model.safetensors"
_INDEX = "model.safetensors.index.json"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in Qwen weight metadata")
        result[key] = value
    return result


def _stamp(path):
    info = path.stat()  # HF snapshots normally link to blobs outside the snapshot.
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular local Qwen weight file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _metadata(path, size, *, header=False):
    # safe_open verifies offsets and shapes, but parsed keys alone cannot
    # disclose duplicate JSON names in the original header.
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little") if header else size
        if not 0 < length <= min(_MAX_METADATA, size - (8 if header else 0)):
            raise ValueError("Invalid or oversized Qwen weight metadata")
        content = bytearray()
        while len(content) < length:
            block = stream.read(min(_BLOCK, length - len(content)))
            if not block:
                raise ValueError("Truncated Qwen weight metadata")
            content.extend(block)
    data = json.loads(content.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("Invalid Qwen weight metadata")
    return data


def _shards(folder, stamps):
    single, index = folder / _WEIGHTS, folder / _INDEX
    if single.exists() or single.is_symlink():
        if index.exists() or index.is_symlink():
            raise ValueError("Ambiguous single and indexed Qwen weights")
        return {_WEIGHTS: None}
    stamps[index] = _stamp(index)
    data = _metadata(index, stamps[index][2])
    # Transformers adds the key list and weight map to this object when loading.
    if not isinstance(data.get("metadata"), dict):
        raise ValueError("Expected a Qwen shard metadata object")
    mapping = data.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a nonempty Qwen weight_map")
    shards = defaultdict(set)
    for key, name in mapping.items():
        # Direct portable basenames only. No subdirectories, Windows drive
        # names, alternate streams, device files or case aliases.
        if (not key or not isinstance(name, str)
                or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.safetensors", name)
                or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name.split(".")[0].lower())):
            raise ValueError("Invalid Qwen shard name or tensor key")
        shards[name].add(key)
    if len({name.lower() for name in shards}) != len(shards):
        raise ValueError("Ambiguous Qwen shard names")
    return shards


def _check_shapes(shapes, config):
    vocab, width, layers = config.vocab_size, config.hidden_size, config.num_hidden_layers
    intermediate, heads = config.intermediate_size, config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None)
    if kv_heads is None:
        kv_heads = heads
    if any(type(n) is not int or n < 1 for n in (vocab, width, layers, intermediate, heads, kv_heads)):
        raise ValueError("Invalid Qwen model dimensions")
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim, remainder = divmod(width, heads)
        if remainder:
            raise ValueError("Invalid Qwen attention dimensions")
    if type(head_dim) is not int or head_dim < 1 or heads % kv_heads:
        raise ValueError("Invalid Qwen attention dimensions")
    q, kv = heads * head_dim, kv_heads * head_dim
    if shapes.get("model.embed_tokens.weight") != (vocab, width):
        raise ValueError("Missing or mismatched Qwen token embeddings")
    if "lm_head.weight" in shapes or not config.tie_word_embeddings:
        if shapes.get("lm_head.weight") != (vocab, width):
            raise ValueError("Missing or mismatched Qwen output head")
    if shapes.get("model.norm.weight") != (width,):
        raise ValueError("Missing or mismatched Qwen final normalization")
    # Full and sliding-window attention use the same parameters. Only Q/K/V
    # have biases in Transformers' Qwen2ForCausalLM.
    required = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
        "self_attn.q_proj.weight": (q, width),
        "self_attn.q_proj.bias": (q,),
        "self_attn.k_proj.weight": (kv, width),
        "self_attn.k_proj.bias": (kv,),
        "self_attn.v_proj.weight": (kv, width),
        "self_attn.v_proj.bias": (kv,),
        "self_attn.o_proj.weight": (width, q),
        "mlp.gate_proj.weight": (intermediate, width),
        "mlp.up_proj.weight": (intermediate, width),
        "mlp.down_proj.weight": (width, intermediate),
    }
    for i in range(layers):
        for name, expected in required.items():
            if shapes.get(f"model.layers.{i}.{name}") != expected:
                raise ValueError(f"Missing or mismatched Qwen layer {i} {name}")


def fingerprint(folder: Path, config) -> dict:
    """Read each payload once, streaming hashes only after all headers pass."""
    from safetensors import SafetensorError, safe_open

    stamps, shapes, files = {}, {}, []
    try:
        shards = _shards(folder, stamps)
        for name, expected in shards.items():
            path = folder / name
            stamps[path] = _stamp(path)
            _metadata(path, stamps[path][2], header=True)
            with safe_open(str(path), framework="numpy") as reader:
                keys = set(reader.keys())
                if not keys or (expected is not None and keys != expected) or keys.intersection(shapes):
                    raise ValueError("Qwen shard tensors disagree with the index")
                for key in keys:
                    shapes[key] = tuple(reader.get_slice(key).get_shape())
        _check_shapes(shapes, config)
        for name in sorted(shards):
            path = folder / name
            digest = sha256()
            with path.open("rb") as stream:
                while block := stream.read(_BLOCK):
                    digest.update(block)
                if stream.tell() != stamps[path][2]:
                    raise ValueError("Qwen weight size changed while reading")
            files.append((name, stamps[path][2], digest.hexdigest()))
        if any(_stamp(p) != stamp for p, stamp in stamps.items()):
            raise ValueError("Qwen weight files changed during inspection")
    except (OSError, SafetensorError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Missing or unreadable local Qwen weights or index") from None
    payload = json.dumps(["qwen-safetensors-v1", files], separators=(",", ":")).encode()
    return dict(sha256=sha256(payload).hexdigest(), files=len(files),
                bytes=sum(size for _, size, _ in files), tensors=len(shapes))
