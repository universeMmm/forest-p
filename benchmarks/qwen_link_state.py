"""Audit trusted, local dev51 Qwen recovery checkpoints, without loading a base.

inspect_states needs PyTorch. verify_states replays the published fingerprints
against the four completion reports with the standard library alone.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _checkpoint_key, _digest
from benchmarks.report import write_json_atomic


CURSORS = dict(reference=32, fault=16, same=32, shrink=32)
EXACT = ("model", "nonpersistent", "optimizer", "rng")
GENERATION = re.compile(r"([0-9]{20})-[0-9]{20}-([a-f0-9]{64})\.pt")


def _generation(folder, cursor):
    candidates = list(folder.glob("forest-p-v1-*/" + f"{cursor:020d}-*.pt"))
    _require(len(candidates) == 1, f"Expected a unique generation at {cursor}")
    path, = candidates
    match = GENERATION.fullmatch(path.name)
    _require(match and not folder.is_symlink() and not path.parent.is_symlink()
             and path.is_file() and not path.is_symlink(), "Invalid checkpoint path")
    for other in folder.glob("forest-p-v1-*/*.pt"):
        row = GENERATION.fullmatch(other.name)
        _require(row and path.parent == other.parent and int(row[1]) <= cursor, "Unexpected generation")
    with path.open("rb") as source:
        actual = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            actual.update(chunk)
    _require(actual.hexdigest() == match[2], "Corrupt checkpoint")
    return path, match[2]


def _content(torch, value):
    """Canonical tensor/structure fingerprints independent of torch.save metadata."""
    if isinstance(value, torch.Tensor):
        cpu = value.detach().reshape(-1).contiguous()
        return ["tensor", str(value.dtype), list(value.shape), sha256(cpu.view(torch.uint8).numpy()).hexdigest()]
    if isinstance(value, dict):
        return ["dict", [[key, _content(torch, value[key])] for key in sorted(value)]]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_content(torch, v) for v in value]]
    return value


def _history(rows, phase):
    cursor = CURSORS[phase]
    _require(len(rows) == cursor, "Wrong training cursor")
    history = [{key: row[key] for key in ("allocations", "loss", "valid_tokens")} for row in rows]
    for step, row in enumerate(history):
        _number(row["loss"], "loss")
        _integer(row["valid_tokens"], "token count")
        _require(row["allocations"] == ([2] if phase == "shrink" and step >= 16 else [1, 1]),
                 "Wrong committed allocation")
    return dict(history_sha256=_digest(history), prefix_sha256=_digest(history[:16]),
                valid_tokens=sum(row["valid_tokens"] for row in history))


def _adapter(torch, data):
    """Match finetune_qwen.parameter_digest, in model parameter order."""
    params = data["schema"]["params"]
    frozen = {name for name, _, _, trainable in params if not trainable}
    names = [name for name, _, _, trainable in params if trainable]
    model = data["model"]
    _require(frozen and frozen.isdisjoint(model) and frozen.isdisjoint(data["nonpersistent"])
             and len(names) == len(set(names)) == 96 and data["schema"]["groups"] == [names]
             and sum(model[name].numel() for name in names) == 540672, "Invalid compact adapter state")
    _require(set(model).union(data["nonpersistent"]) == set(names) | {r[0] for r in data["schema"]["buffers"]},
             "Unexpected compact state keys")
    digest = sha256()
    for name, shape, dtype, trainable in params:
        if trainable:
            value = model[name]
            _require(tuple(value.shape) == shape and str(value.dtype) == dtype == "torch.float32"
                     and torch.isfinite(value).all().item(), "Invalid adapter tensor")
            digest.update(json.dumps([name, dtype, list(shape)]).encode())
            digest.update(value.reshape(-1).contiguous().view(torch.uint8).numpy())
    return digest.hexdigest(), names


def _optimizer(torch, data, names):
    schema = data["schema"]
    _require(schema["optimizer"][-1] == "AdamW" and data["scheduler"] is None
             and schema["scheduler"][-1] == "NoneType", "Expected AdamW without a scheduler")
    group, = data["optimizer"]["param_groups"]
    states = data["optimizer"]["state"]
    _require(group["lr"] == 1.e-4 and group["params"] == list(range(len(names)))
             and set(states) == set(group["params"]), "Missing AdamW parameter state")
    for idx, name in enumerate(names):
        state = states[idx]
        _require(state["step"].item() == data["cursor"], "AdamW counter differs from cursor")
        for field in ("exp_avg", "exp_avg_sq"):
            tensor = state[field]
            _require(tensor.shape == data["model"][name].shape and tensor.dtype == torch.float32
                     and torch.isfinite(tensor).all().item(), "Bad AdamW moments")


def _check(summary):
    _require(summary["kind"] == "qwen-link-state-v1" and summary["scheduler"] is None
             and summary["same_topology_exact"] == list(EXACT)
             and summary["frozen_parameters_omitted"] is True, "Unexpected state audit")
    phases = summary["phases"]
    _require(phases.keys() == CURSORS.keys(), "Missing checkpoint audit")
    reference = phases["reference"]
    for phase, cursor in CURSORS.items():
        row = phases[phase]
        for field in ("checkpoint", "adapter", "history", "prefix", "base", *EXACT):
            _hash(row[field + "_sha256"], field)
        _integer(row["checkpoint_bytes"], "checkpoint bytes")
        _integer(row["valid_tokens"], "valid tokens")
        _require(row["cursor"] == row["adamw_step"] == cursor and row["adamw_states"] == 96
                 and row["rng_ranks"] == (1 if phase == "shrink" else 2), "Incomplete optimizer or RNG")
        _require(row["prefix_sha256"] == phases["fault"]["history_sha256"]
                 and row["base_sha256"] == reference["base_sha256"], "Changed prefix or frozen base")
    for field in ("history", "adapter", *EXACT):
        key = field + "_sha256"
        _require(reference[key] == phases["same"][key], f"Same-topology {field} mismatch")


def inspect_states(root):
    import torch

    phases = {}
    for phase, cursor in CURSORS.items():
        path, sha = _generation(root / phase, cursor)
        data = torch.load(path, weights_only=True, map_location="cpu")
        config = data["config"]
        ranks = 1 if phase == "shrink" else 2
        _require(data["cursor"] == cursor and config["omit_frozen"] is True and config["frozen_base"] is True
                 and config["normalization"] == "tokens" and config["dynamic"] is False and config["batch_size"] == 2
                 and path.parent.name == "forest-p-v1-" + config["key"], "Wrong saved training configuration")
        if phase == "reference":
            original = config
            schema = data["schema"]
            topology = original["topology"]
            _require(len(topology) == 2 and topology[0][2] != topology[1][2]
                     and all(r[0] == i and r[3] == "mps" for i, r in enumerate(topology)), "Invalid physical hosts")
        _require(data["schema"] == schema and data["initial_topology"] == topology
                 and config == dict(original, topology=topology[:ranks], rank_settings=original["rank_settings"][:ranks]),
                 "Schema or topology changed unexpectedly")
        _require(len(data["rng"]) == ranks and all({"python", "cpu", "accelerator", "numpy"} <= r.keys()
                 for r in data["rng"]), "Missing RNG state")
        adapter, names = _adapter(torch, data)
        _optimizer(torch, data, names)
        fields = {key + "_sha256": _digest(_content(torch, data[key])) for key in EXACT}
        phases[phase] = dict(cursor=cursor, checkpoint_sha256=sha, checkpoint_bytes=path.stat().st_size,
                             base_sha256=data["base_fingerprint"], adapter_sha256=adapter,
                             adamw_states=len(names), adamw_step=cursor, rng_ranks=ranks,
                             **_history(data["history"], phase), **fields)
        del data
    summary = dict(kind="qwen-link-state-v1", seed=original["seed"], workload_sha256=original["key"],
                   frozen_parameters_omitted=True, scheduler=None, same_topology_exact=list(EXACT), phases=phases)
    _check(summary)
    return summary


def verify_states(summary, reports):
    """Bind sanitized audit rows to delivered reports without loading a model."""
    _check(summary)
    phases = summary["phases"]
    for phase in ("reference", "same", "shrink", "repeat"):
        report = reports[phase]
        key = "shrink" if phase == "repeat" else phase
        row = phases[key]
        contract = {k: v for k, v in report["contract"].items()
                    if k not in ("frozen_sha256", "initial_adapter_sha256", "trainable_parameters")}
        actual = sha256(_checkpoint_key(contract).encode()).hexdigest()
        _require(contract["seed"] == summary["seed"] and actual == summary["workload_sha256"], "Workload changed")
        state = report["recovery"]
        _require(state["checkpoint_sha256"] == row["checkpoint_sha256"]
                 and state["checkpoint_bytes"] == row["checkpoint_bytes"] and state["omit_frozen"] is True,
                 "Wrong checkpoint receipt")
        _require(len(report["workers"]) == row["rng_ranks"]
                 and all(w["adapter_sha256"] == row["adapter_sha256"] for w in report["workers"]),
                 "Adapter fingerprint mismatch")
        _require(all(row[k] == v for k, v in _history(report["history"], key).items())
                 and report["valid_tokens"] == row["valid_tokens"], "Training history mismatch")
    _require(all(phases["fault"][k] == v for k, v in _history(reports["reference"]["history"][:16], "fault").items()),
             "Committed history mismatch")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    torch.set_num_threads(2)
    result = inspect_states(args.root)
    write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(dict(seed=result["seed"], exact=result["same_topology_exact"])))


if __name__ == "__main__":
    main()
