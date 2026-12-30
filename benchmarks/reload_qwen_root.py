"""Reload the nine dev53 two-Mac and resume-root Qwen exports on one device.

The offline verifier uses only the standard library and the benchmark sources.
Only reload_all needs a trusted local study, model, fixture and LoRA environment.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_deliveries import CONFIG, WEIGHTS
from benchmarks.check_qwen_macs import VERSIONS as BASE_VERSIONS
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _checkpoint_key, _digest, _json, _tokens
from benchmarks.qwen_link_quality import _boundary
from benchmarks.qwen_queue_quality import _RECIPE
from benchmarks.reload_qwen_link import RECONNECT_PHASES as PHASES, _check_report
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


SEEDS = (96001, 96002, 96003)
VERSIONS = {**BASE_VERSIONS, "forest-p": "0.5.0.dev53"}
KIND = "qwen-root-reload-v1"


def _target(trial, phase):
    """Read the actual export and numerical checks from either receipt format."""
    seed, jobs = trial["seed"], trial["jobs"]
    report = jobs[phase]["report"]
    ref = jobs["reference"]["report"]
    if phase == "shrink":
        check, export = report["check"], report["export"]
        contract = ref["contract"].copy()
        for name in ("initial_adapter_sha256", "trainable_parameters", "frozen_sha256"):
            del contract[name]
        expected = dict(initial_ranks=2, executed_steps=16, batch_size=2, checkpoint_interval=8,
                        samples_by_rank=[48], retired_samples_by_rank=[16])
        _require(report["sha256"] == _digest({k: v for k, v in report.items() if k != "sha256"})
                 and report["command"] == "resume-root" and report["trainer_version"] == VERSIONS["forest-p"]
                 and report["workload"] == sha256(_checkpoint_key(contract).encode()).hexdigest()
                 and report["seed"] == seed and report["devices"] == ["mps"] and report["omit_frozen"] is True
                 and report["resumed_from_step"] == 16 and report["steps"] == 32
                 and _json(report["recovery"]) == _json(expected), "Unexpected resume-root receipt")
        _require(report["has_check"] is report["quality_ok"] is check["quality_ok"] is True
                 and check["executed_steps"] == 16 and check["validation_tokens"] == 375
                 and check["adapter_parameters"] == 540672 and check["frozen_sha256"] == _RECIPE["frozen_sha256"]
                 and check["validation_before"] == ref["validation_before"]
                 and export["format"] == "peft_qv" and export["tensor_count"] == 96
                 and export["parameter_count"] == 540672, "Wrong resumed model, export or validation")
        loss, params = report["validation"], check["adapter_sha256"]
    else:
        _check_report(report, seed, phase)
        _boundary(report, phase, False)
        _require(len(report["workers"]) == 2 and report["physical_hosts_checked"] is True
                 and report["contract"]["devices"] == ["mps", "mps"]
                 and report["validation_before"] == ref["validation_before"], "Unexpected two-Mac report")
        export = report["adapter_export"]
        loss, params = report["validation_loss"], report["workers"][0]["adapter_sha256"]
    _number(loss, "validation loss")
    _number(ref["validation_before"], "initial loss")
    _require(report["optimizer_steps"] == 32 and report["valid_tokens"] == 2978
             and loss < ref["validation_before"] and abs(loss - ref["validation_loss"]) <= TOLERANCE,
             "Unexpected endpoint or training quality")
    for field in ("sha256", "config_sha256"):
        _hash(export[field], field)
    _hash(params, "adapter parameters")
    return dict(seed=seed, phase=phase, adapter_sha256=params, sha256=export["sha256"],
                config_sha256=export["config_sha256"], reported_loss=loss, validation_tokens=375)


def _row(target, loss):
    _number(loss, "reloaded loss")
    gap = abs(target["reported_loss"] - loss)
    _require(gap <= TOLERANCE, "Reloaded validation exceeds tolerance")
    return dict(target, validation_loss=loss, gap=gap)


def _receipt(device, deliveries):
    return dict(kind=KIND, device=device, versions=VERSIONS.copy(), count=len(deliveries),
                frozen_sha256=_RECIPE["frozen_sha256"], tolerance=TOLERANCE,
                max_gap=max(row["gap"] for row in deliveries), deliveries=deliveries)


def verify(data, trials):
    """Recompute a receipt from trial['seed'] and trial['jobs'][phase]['report']."""
    try:
        _require(isinstance(trials, list) and sorted(t["seed"] for t in trials) == list(SEEDS)
                 and data["device"] in ("cpu", "mps") and isinstance(data["deliveries"], list),
                 "Expected three dev53 seeds and one local device")
        pending = {}
        for trial in trials:
            _integer(trial["seed"], "trial seed")
            for phase in PHASES:
                pending[trial["seed"], phase] = _target(trial, phase)
        rows = []
        for item in data["deliveries"]:
            key = (item["seed"], item["phase"])
            _require(key in pending, "Unexpected or duplicate delivery")
            rows.append(_row(pending.pop(key), item["validation_loss"]))
        _require(not pending and _json(data) == _json(_receipt(data["device"], rows)),
                 "Incomplete or inconsistent reload receipt")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError("Malformed training or reload receipt") from error
    return data


def _discover(series):
    from benchmarks.qwen_delivery import verify_export
    from forest_p._cli_training import report as check_cli

    trials, exports, settings = [], [], None
    for seed in SEEDS:
        trial = dict(seed=seed, jobs={})
        folder = series / str(seed) / "jobs"
        _require(not folder.parent.is_symlink() and not folder.is_symlink(), "Linked job directory")
        for phase in PHASES:
            job = folder / phase
            output, adapter = job / "report.json", job / "adapter"
            _require(not job.is_symlink() and output.is_file() and not output.is_symlink(), "Missing job report")
            report = _load(output)
            trial["jobs"][phase] = dict(report=report)
            target = _target(trial, phase)
            if phase == "shrink":
                check_cli(output, verify_export=adapter)
            else:
                verify_export(report, adapter)
            config = _load(adapter / CONFIG)
            config.pop("base_model_name_or_path", None)
            if settings is None:
                settings = config
            _require(config == settings and config["task_type"] == "CAUSAL_LM", "Different PEFT settings")
            exports.append((adapter, target))
        trials.append(trial)
    return trials, exports


def reload_all(series, model_dir, fixture, device):
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    _require({k: version(k) for k in VERSIONS} == VERSIONS, "Use the dev53 LoRA environment")
    trials, exports = _discover(series)
    import peft
    import torch
    import transformers
    from safetensors.torch import load
    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
    from forest_p.hf import causal_lm_loss

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    options = dict(local_files_only=True, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(model_dir, **options)
    settings = config.to_dict()
    settings.pop("_name_or_path", None)
    _require(_digest(settings) == _RECIPE["config_sha256"], "Different Qwen base configuration")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, **options)
    valid = encode(fixture / "validation.txt", tokenizer, _RECIPE["max_length"], config.vocab_size)
    _require(_tokens(valid) == _RECIPE["validation_sha256"], "Different validation data")
    base = load_qwen_base(model_dir, config)
    # Preserve the trainable/frozen partition used by parameter_digest. Only
    # inference runs here. Every load must replace all 96 adapter tensors.
    model = peft.PeftModel.from_pretrained(base, exports[0][0], is_trainable=True, local_files_only=True).eval()
    _require(parameter_digest(model, False) == _RECIPE["frozen_sha256"], "Different frozen parameters")
    model.to(device)
    params = {k.removesuffix(".default.weight") + ".weight": v
              for k, v in model.named_parameters() if v.requires_grad}
    _require(len(params) == 96 and sum(t.numel() for t in params.values()) == 540672, "Wrong Q/V tensors")
    rows = []
    with torch.no_grad():
        for adapter, target in exports:
            raw = (adapter / WEIGHTS).read_bytes()
            _require(sha256(raw).hexdigest() == target["sha256"]
                     and sha256((adapter / CONFIG).read_bytes()).hexdigest() == target["config_sha256"],
                     "Adapter changed during validation")
            state = load(raw)
            _require(state.keys() == params.keys() and all(
                t.shape == params[k].shape and t.dtype == params[k].dtype for k, t in state.items()),
                "Incomplete or mismatched adapter")
            if rows:
                peft.set_peft_model_state_dict(model, state.copy())
            _require(all(torch.equal(params[k].cpu(), t) for k, t in state.items())
                     and parameter_digest(model, True) == target["adapter_sha256"], "Wrong adapter loaded")
            total = count = 0
            for i in range(len(valid["input_ids"])):
                loss, n = causal_lm_loss(model, {k: t[i:i + 1].to(device) for k, t in valid.items()})
                total += loss.item()
                count += n.item()
            _require(count == target["validation_tokens"], "Validation count changed")
            rows.append(_row(target, total / count))
    _require(parameter_digest(model, False) == _RECIPE["frozen_sha256"], "Frozen parameters changed")
    return verify(_receipt(device, rows), trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("series", "model-dir", "fixture", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error("Use a new output path")
    data = reload_all(args.series, args.model_dir, args.fixture, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, data, overwrite=False, trailing_newline=True, indent=2)
    print(json.dumps({k: v for k, v in data.items() if k != "deliveries"}, allow_nan=False))


if __name__ == "__main__":
    main()
