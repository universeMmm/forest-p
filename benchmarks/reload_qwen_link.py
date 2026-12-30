"""Verify PEFT exports from the dev51 link or dev52 dual SSH loss study."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_deliveries import CONFIG, WEIGHTS, _result
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest, _tokens
from benchmarks.qwen_queue_quality import _RECIPE
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


PHASES = ("reference", "same", "shrink", "damaged")
RECONNECT_PHASES = ("reference", "same", "shrink")
VERSIONS = dict(torch="2.15.0", peft=_RECIPE["peft"], transformers=_RECIPE["transformers"])


def _kind(reconnect):
    return "qwen-reconnect-reload-v1" if reconnect else "qwen-link-reload-v1"


def _job(root, seed, phase, reconnect):
    trial = root / str(seed)
    if not reconnect:
        return trial / "jobs" / phase
    stage = "job" if phase == "reference" else "restart"
    return trial / phase / stage / ("single" if phase == "shrink" else "pair")


def _check_report(report, seed, phase):
    contract = report["contract"]
    _require(contract["seed"] == seed and all(contract[k] == v for k, v in _RECIPE.items()),
             "Different seed or Qwen recipe")
    _require(report["recovery"]["resumed_from_step"] == dict(reference=0, same=16, shrink=16, damaged=8)[phase]
             and report["optimizer_steps"] == 32 and report["validation_tokens"] == 375,
             "Wrong recovery endpoint")
    export = report["adapter_export"]
    _require(export["tensor_count"] == 96 and export["parameter_count"] == contract["trainable_parameters"],
             "Incorrect adapter size")
    _hash(export["sha256"], "weights hash")
    _hash(export["config_sha256"], "configuration hash")
    expected = report["workers"][0]["adapter_sha256"]
    _hash(expected, "training parameter fingerprint")
    _require(all(w["adapter_sha256"] == expected and w["frozen_sha256"] == contract["frozen_sha256"]
                 for w in report["workers"]), "Workers disagree about final parameters")
    _number(report["validation_loss"], "reported validation loss")


def verify_reloads(receipt, reports_by_seed, *, reconnect=False):
    """Check a portable receipt against raw or anonymized per-seed reports."""
    _require(reports_by_seed and receipt["kind"] == _kind(reconnect)
             and receipt["device"] in ("cpu", "mps") and receipt["versions"] == VERSIONS
             and receipt["frozen_sha256"] == _RECIPE["frozen_sha256"]
             and receipt["tolerance"] == TOLERANCE, "Invalid reload environment or frozen base")
    phases = RECONNECT_PHASES if reconnect else PHASES
    pending = {(seed, phase) for seed in reports_by_seed for phase in phases}
    _require(receipt["count"] == len(receipt["deliveries"]) == len(pending), "Incomplete reload set")
    gaps = []
    for row in receipt["deliveries"]:
        seed, phase = row["seed"], row["phase"]
        _integer(seed, "seed", 0)
        _require((seed, phase) in pending, "Unexpected or duplicate seed and phase")
        pending.remove((seed, phase))
        report = reports_by_seed[seed][phase]
        _check_report(report, seed, phase)
        export = report["adapter_export"]
        _number(row["validation_loss"], "reloaded loss")
        _number(row["gap"], "reload gap")
        gap = abs(row["validation_loss"] - report["validation_loss"])
        _require(row["sha256"] == export["sha256"] and row["config_sha256"] == export["config_sha256"]
                 and row["adapter_sha256"] == report["workers"][0]["adapter_sha256"],
                 "Reloaded adapter differs from training")
        _require(row["validation_tokens"] == report["validation_tokens"]
                 and row["reported_loss"] == report["validation_loss"]
                 and row["gap"] == gap and gap <= TOLERANCE, "Wrong reloaded validation")
        gaps.append(gap)
    _require(not pending and receipt["max_gap"] == max(gaps), "Incorrect maximum reload gap")
    return receipt


def _discover(root, *, reconnect=False):
    from benchmarks.qwen_delivery import verify_export

    if reconnect:
        seeds = sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdecimal())
        _require(len(seeds) == 3 and seeds == list(range(seeds[0], seeds[0] + 3)),
                 "Expected three consecutive reconnect seeds")
    else:
        seeds = _load(root / "manifest.json")["seeds"]
    _require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
             and len(set(seeds)) == len(seeds), "Missing or repeated seeds")
    reports = {s: {} for s in seeds}
    expected = None
    for seed in seeds:
        for phase in (RECONNECT_PHASES if reconnect else PHASES):
            folder = _job(root, seed, phase, reconnect)
            path = folder / "report.json"
            _require(not folder.is_symlink() and path.is_file() and not path.is_symlink(), "Missing receipt")
            report = _load(path)
            _check_report(report, seed, phase)
            adapter = folder / "adapter"
            verify_export(report, adapter)
            config = _load(adapter / CONFIG)
            config.pop("base_model_name_or_path", None)
            if expected is None:
                expected = config
            _require(config == expected and config["task_type"] == "CAUSAL_LM", "Different PEFT settings")
            reports[seed][phase] = report
    return reports


def reload_all(root, model_dir, fixture, device, *, reconnect=False):
    reports = _discover(root, reconnect=reconnect)
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    import peft
    import torch
    import transformers
    from safetensors.torch import load
    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
    from forest_p.hf import causal_lm_loss

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    options = dict(local_files_only=True, trust_remote_code=False)
    cfg = transformers.AutoConfig.from_pretrained(model_dir, **options)
    settings = cfg.to_dict()
    settings.pop("_name_or_path", None)
    _require(_digest(settings) == _RECIPE["config_sha256"], "Wrong base configuration")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, **options)
    batch = encode(fixture / "validation.txt", tokenizer, _RECIPE["max_length"], cfg.vocab_size)
    _require(_tokens(batch) == _RECIPE["validation_sha256"], "Wrong held-out input")
    base = load_qwen_base(model_dir, cfg)
    first = _job(root, next(iter(reports)), "reference", reconnect) / "adapter"
    # Match the training parameter partition for parameter_digest. No gradients
    # or optimizer are used. Every load replaces the complete Q/V state.
    model = peft.PeftModel.from_pretrained(base, first, local_files_only=True, is_trainable=True).eval()
    frozen = parameter_digest(model, False)
    _require(frozen == _RECIPE["frozen_sha256"], "Wrong frozen parameters")
    model.to(device)
    params = {k.removesuffix(".default.weight") + ".weight": p
              for k, p in model.named_parameters() if p.requires_grad}
    _require(len(params) == 96 and sum(t.numel() for t in params.values()) == 540672, "Wrong Q/V tensors")
    deliveries = []
    with torch.no_grad():
        for seed, jobs in reports.items():
            for phase, report in jobs.items():
                export = report["adapter_export"]
                adapter = _job(root, seed, phase, reconnect) / "adapter"
                raw = (adapter / WEIGHTS).read_bytes()
                _require(sha256(raw).hexdigest() == export["sha256"]
                         and sha256((adapter / CONFIG).read_bytes()).hexdigest() == export["config_sha256"],
                         "Adapter changed during verification")
                state = load(raw)
                _require(state.keys() == params.keys() and all(
                    value.shape == params[k].shape and value.dtype == params[k].dtype for k, value in state.items()),
                    "Missing or mismatched adapter tensors")
                if deliveries:
                    peft.set_peft_model_state_dict(model, state.copy())
                _require(all(torch.equal(params[k].cpu(), v) for k, v in state.items()), "PEFT load mismatch")
                total = count = 0
                for i in range(len(batch["input_ids"])):
                    loss, n = causal_lm_loss(model, {k: t[i:i + 1].to(device) for k, t in batch.items()})
                    total += loss.item()
                    count += n.item()
                _require(count == 375, "Missing validation tokens")
                result = _result(root, adapter, report, export, parameter_digest(model, True), total / count, count)
                result.pop("path")
                deliveries.append(dict(phase=phase, **result))
    _require(parameter_digest(model, False) == frozen, "Frozen base changed during validation")
    receipt = dict(kind=_kind(reconnect), device=device, count=len(deliveries), frozen_sha256=frozen,
                   versions=dict(torch=str(torch.__version__), peft=peft.__version__, transformers=transformers.__version__),
                   deliveries=deliveries, max_gap=max(d["gap"] for d in deliveries), tolerance=TOLERANCE)
    return verify_reloads(receipt, reports, reconnect=reconnect)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model-dir", "fixture", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    p.add_argument("--reconnect", action="store_true", help="Read run_qwen_reconnect.py trial directories")
    args = p.parse_args()
    if os.path.lexists(args.output):
        p.error("Use a fresh output file")
    summary = reload_all(args.root, args.model_dir, args.fixture, args.device, reconnect=args.reconnect)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, summary, overwrite=False, trailing_newline=True, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "deliveries"}, allow_nan=False))


if __name__ == "__main__":
    main()
