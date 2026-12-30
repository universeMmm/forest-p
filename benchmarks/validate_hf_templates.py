"""Verify installed offline HF templates, full-batch agreement, restart and export."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_installation import check_installation
from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.qwen_link_state import _content
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_cli import _digest, _loads
from benchmarks.validate_qwen_recovery import snapshot


MODELS = ("bert", "gpt2", "qwen2", "qwen2-lora")
GAPS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")
TOLERANCE = 2.e-4
RESTART_TOLERANCE = 1.e-6
EXACT = ("scheduler", "nonpersistent", "config", "rng")
FLOATING = ("model", "optimizer", "loss", "export")


def _reload(folder, adapter):
    """Independently rebuild on CPU with the starter's original random base."""
    import runpy
    import torch
    from forest_p.validation import _state

    recipe = runpy.run_path(str(folder / "job.py"))
    models, scores = [], []
    for name in ("full", "resume"):
        torch.default_generator.manual_seed(recipe["SEED"])
        if adapter:
            from peft import PeftModel

            net = PeftModel.from_pretrained(recipe["base_model"](), folder / name, local_files_only=True)
        else:
            net = recipe["base_model"]()
            weights = torch.load(folder / name, weights_only=True, map_location="cpu")
            net.load_state_dict(weights, strict=True)
        with torch.no_grad():
            scores.append(recipe["validate"](net.eval()))
        models.append(net.state_dict())
    states = []
    for prefix in ("continuous", "split"):
        path, _ = snapshot(folder / prefix, 4)
        states.append(torch.load(path, map_location="cpu", weights_only=True))
    fingerprints, differences = {}, {}
    for key in EXACT + FLOATING:
        if key == "export":
            pair = models
        elif key == "loss":
            pair = [[r["loss"] for r in state["history"]] for state in states]
        else:
            pair = [state[key] for state in states]
        fingerprints[key] = [_digest(_content(torch, value)) for value in pair]
        # FP32 reduction order can vary even in repeated uninterrupted runs.
        # Compare the actual values while retaining both bitwise fingerprints.
        if key in EXACT:
            _require(fingerprints[key][0] == fingerprints[key][1], f"Different restored {key}")
        else:
            differences[key] = _state(torch, *pair, key, RESTART_TOLERANCE, 0.)
    for key in ("allocations", "valid_tokens"):
        _require([r[key] for r in states[0]["history"]] == [r[key] for r in states[1]["history"]],
                 "Training history differs")
    if adapter:
        _require(states[0]["base_fingerprint"] == states[1]["base_fingerprint"]
                 and states[0]["config"]["omit_frozen"], "Compact base mismatch")
    return dict(validation=scores, fingerprints=fingerprints, differences=differences, same_counts=True)


def _run(folder, model, device, installed):
    adapter = model == "qwen2-lora"
    seconds = {}
    folder.mkdir()

    def cli(label, *args):
        start = perf_counter()
        child = subprocess.run([sys.executable, "-IB", "-m", "forest_p", *args], cwd=folder,
                               env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"),
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=180)
        seconds[label] = perf_counter() - start
        if child.returncode:
            raise RuntimeError(f"{model} {label}: {child.stderr.decode(errors='replace')[-1200:]}")
        return _loads(child.stdout)

    cli("init", "init", "job.py", "--template", model)
    compact = ("--omit-frozen",) if adapter else ()
    export = "--export-adapter" if adapter else "--export-weights"
    common = ("job.py", "--require-check", "--checkpoint-dir")
    fresh = ("--device", device, *compact)
    full = cli("full", "train", *common, "continuous", *fresh, export, "full", "--output", "full.json")
    prefix = cli("prefix", "train", *common, "split", *fresh, "--steps", "2")
    preview = cli("preview", "plan", "job.py", "--resume", "--checkpoint-dir", "split", *compact)
    resume = cli("resume", "resume", *common, "split", *compact, export, "resume", "--output", "resume.json")
    for name in ("full", "resume"):
        summary = cli("report_" + name, "report", name + ".json", "--verify-export", name)
        _require(summary["export_verified"] is True, "Export did not match receipt")
    recipe = sha256((folder / "job.py").read_bytes()).hexdigest()
    stages = {}
    for name, row in (("full", full), ("prefix", prefix), ("resume", resume)):
        _require(row["recipe_sha256"] == recipe and row["trainer_version"] == installed
                 and row["workload"] == full["workload"] and row["quality_ok"] is True
                 and row.get("omit_frozen", False) is adapter, "Recipe, version or quality mismatch")
        stages[name] = dict(device=row["devices"], cursor=row["resumed_from_step"], check=row["check"],
                            tokens=row["valid_tokens"], validation=row["validation"],
                            source=row["selection"]["source"], export=row.get("export"))
    start = perf_counter()
    reload = _reload(folder, adapter)
    seconds["reload_and_compare"] = perf_counter() - start
    return dict(model=model, recipe_sha256=recipe, stages=stages, seconds=seconds, reload=reload,
                remaining=preview["preview"]["remaining_hint"])


def verify(data, wheel=None):
    _require(data["protocol"] == "hf-templates-v1" and data.get("passed") is True
             and data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}), "Incomplete receipt")
    _hash(data["wheel_sha256"], "wheel")
    if wheel is not None:
        _require(sha256(wheel.read_bytes()).hexdigest() == data["wheel_sha256"], "Different wheel")
    models = MODELS if data["lora"] else MODELS[:-1]
    device = data["device"]
    _require(type(data["lora"]) is bool and re.fullmatch(r"cpu|mps|cuda:(0|[1-9][0-9]*)", device)
             and [r["model"] for r in data["trials"]] == list(models), "Incomplete template set")
    dependencies = ["torch", "transformers", "forest-p"] + (["peft"] if data["lora"] else [])
    _require(all(isinstance(data["versions"][k], str) and data["versions"][k] for k in dependencies),
             "Missing dependency version")
    gaps, reloads, restarts, mismatches = [], [], [], {}
    for case in data["trials"]:
        _hash(case["recipe_sha256"], "recipe")
        source = (ROOT / "python/forest_p/_hf_starter.py").read_bytes()
        expected = source.replace(b'MODEL = "bert"', f'MODEL = "{case["model"]}"'.encode(), 1)
        _require(sha256(expected).hexdigest() == case["recipe_sha256"], "Different starter script")
        _require(case["remaining"] == dict(steps=2, distinct=2, counts=[1, 0, 1]), "Wrong suffix")
        _require(set(case["seconds"]) == {"init", "full", "prefix", "preview", "resume", "report_full",
                                           "report_resume", "reload_and_compare"}, "Missing command cost")
        for seconds in case["seconds"].values():
            _number(seconds, "time", positive=True)
        stages, reload = case["stages"], case["reload"]
        _require(set(stages) == {"full", "prefix", "resume"} and reload["same_counts"] is True
                 and set(reload["differences"]) == set(FLOATING), "Missing restart checks")
        for key in EXACT + FLOATING:
            left, right = reload["fingerprints"][key]
            _hash(left, key)
            _hash(right, key)
            if left != right:
                _require(key in FLOATING, f"Different {key}")
                mismatches.setdefault(case["model"], []).append(key)
            if key in FLOATING:
                gap = reload["differences"][key]
                _number(gap, key)
                _require(left != right or gap == 0, "Differences disagree with fingerprints")
                restarts.append(gap)
        for role in ("full", "prefix", "resume"):
            row = stages[role]
            check = row["check"]
            short = role == "prefix"
            targets = (5, 13) if case["model"] == "bert" else (16, 62)
            _require(row["device"] == [device] and check["quality_ok"] is True and
                     all(type(i) is int for i in (row["cursor"], row["tokens"], check["steps"], check["optimizer_steps"]))
                     and (check["steps"], check["optimizer_steps"]) == ((2, 1) if short else (4, 3))
                     and check["normalization"] == "tokens" and row["tokens"] == targets[0 if short else 1]
                     and row["cursor"] == (2 if role == "resume" else 0)
                     and row["source"] == ("checkpoint" if role == "resume" else "manual"), "Invalid run")
            _number(row["validation"], "validation", positive=True)
            for key in GAPS:
                _number(check[key], key)
                gaps.append(check[key])
            saved = row["export"]
            if short:
                _require(saved is None, "Unexpected prefix export")
            else:
                _hash(saved["sha256"], "export")
                _number(saved["bytes"], "export bytes", positive=True)
                if case["model"] == "qwen2-lora":
                    _hash(saved["config_sha256"], "adapter configuration")
                    _require(saved["format"] == "peft_qv" and saved["tensor_count"] == 4
                             and saved["parameter_count"] == 896, "Wrong adapter")
                else:
                    _require(saved["format"] == "state_dict" and saved["tensors"] > 0, "Wrong full model")
        for name, loss in zip(("full", "resume"), reload["validation"], strict=True):
            _number(loss, "CPU reload", positive=True)
            reloads.append(abs(loss-stages[name]["validation"]))
        restarts.extend([abs(stages["full"]["validation"] - stages["resume"]["validation"]),
                         abs(reload["validation"][0]-reload["validation"][1])])
    _require(max(restarts) <= RESTART_TOLERANCE, "Restart mismatch")
    _require(max(gaps + reloads) <= TOLERANCE, "Quality gate failed")
    return dict(device=device, models=list(models), max_reference_gap=max(gaps), max_reload_gap=max(reloads),
                max_restart_gap=max(restarts), different_fingerprints=mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    if args.check:
        result = verify(_load(args.check), args.wheel)
    else:
        if not args.wheel or args.output.exists():
            parser.error("Supply --wheel and a new --output")
        install = check_installation(args.wheel, skip_replay=True)
        versions = {"forest-p": install["version"], **install["optional_versions"]}
        data = dict(protocol="hf-templates-v1", device=args.device, lora=args.lora, versions=versions,
                    wheel_sha256=install["wheel"]["sha256"], trials=[])
        try:
            with TemporaryDirectory() as tmp:
                for model in (MODELS if args.lora else MODELS[:-1]):
                    data["trials"].append(_run(Path(tmp) / model, model, args.device, install["version"]))
                    print(model, "checked", file=sys.stderr, flush=True)
            data["passed"] = True
            data["sha256"] = _digest(data)
            result = verify(data, args.wheel)
        except Exception as exc:
            data.update(passed=False, error=type(exc).__name__)
            data.pop("sha256", None)
            raise
        finally:
            write_json_atomic(args.output, data, indent=2, overwrite=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
