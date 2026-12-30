"""Compare two unchanged standalone training recipes with an installed forest-p[hf].

Run --output on a Mac with MPS. Use --check for an offline standard-library replay.
"""
import argparse
import ast
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.compare_qwen_cluster import _hash, _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


PROTOCOL = "local-entry-v1"
RECIPES = ("forecast", "masked_gpt")
ARMS = ("direct", "legacy_resume", "local_resume", "cpu", "mps", "default", "probe")
FILES = [ROOT / "examples" / (key + ".py") for key in (*RECIPES, "local_entry")]
FILES.append(ROOT / "benchmarks" / "_local_entry_client.py")
ROSTER = ["mps", "cpu"]
DIFFS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")


def _blocks():
    for name in RECIPES:
        for i, seed in enumerate((45111, 45112)):
            yield name, seed, list(ARMS[::-1] if i else ARMS)


def _sources():
    scripts = {p.name: sha256(p.read_bytes()).hexdigest() for p in FILES}
    lines = {}
    for path, func in zip(FILES[-2:], ("run_part", "legacy_part")):
        src = path.read_text(encoding="utf-8")
        node, = (x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == func)
        body = src.splitlines()[node.lineno-1:node.end_lineno]
        lines[func] = sum(bool(s.strip()) and not s.lstrip().startswith("#") for s in body)
    return dict(sha256=scripts, adapter_lines=lines)


def _check_run(r, arm, name, seed, package):
    _require((r["recipe"], r["arm"], r["seed"], r["package"]) == (name, arm, seed, package)
             and r["installed"] is True, "Wrong run or package")
    for field in ("setup_seconds", "run_seconds", "reference_seconds", "wall_seconds"):
        _number(r[field], field, positive=True)
    _require(r["setup_seconds"] + r["run_seconds"] + r["reference_seconds"] <= r["wall_seconds"],
             "Inconsistent process timing")
    check = r["check"]
    tokens = name == "masked_gpt"
    _require(check["quality_ok"] is True and check["steps"] == check["optimizer_steps"] == 4
             and check["normalization"] == ("tokens" if tokens else "samples")
             and check["max_scheduler_difference"] is None, "Incorrect training result")
    for key in DIFFS:
        _number(check[key], key)
        _require(check[key] <= 1.e-5, "Reference discrepancy")
    _require(r["valid_tokens"] == ([32, 31, 30, 29] if tokens else [None] * 4), "Incorrect token counts")
    _require(len(r["losses"]) == 4, "Missing losses")
    for loss in [r["validation"], *r["losses"]]:
        _number(loss, "loss")
    for field in ("model_sha256", "optimizer_sha256"):
        _hash(r[field], field)
    device = r["devices"]
    _require(device in (["cpu"], ["mps"]), "Invalid device")
    if arm != "probe":
        want = "mps" if arm in ("mps", "default") else "cpu"
        _require(device == [want], "Mismatched device")
    resume = arm.endswith("_resume")
    stages = r["stages"]
    _require(len(stages) == (2 if resume else 0 if arm == "direct" else 1), "Incorrect stage count")
    for i, part in enumerate(stages):
        source = "checkpoint" if i else {"default": "budget", "probe": "measured"}.get(arm, "manual")
        ranks = [ROSTER.index(device[0])]
        probing = arm == "probe"
        _require(all(type(part[k]) is int for k in ("updates", "steps", "probes", "cursor"))
                 and all(type(rank) is int for rank in part["ranks"] + (part["preview_ranks"] or []))
                 and part["preview"] == ("pending" if probing else source)
                 and part["preview_ranks"] == (None if probing else ranks)
                 and part["ranks"] == ranks and part["roster"] == ROSTER
                 and part["device"] == device[0] and part["mode"] == "inline"
                 and part["source"] == source and part["probes"] == (2 if probing else 0),
                 "Incorrect device decision or preview")
        n = 2 if resume and not i else 4
        _require(part["steps"] == n and part["cursor"] == i * 2 and part["updates"] == n - i * 2
                 and part["history"] == r["losses"][:n], "Incomplete or inconsistent continuation")
        _number(part["calibration_seconds"], "calibration")
    _require(sum(p["calibration_seconds"] for p in stages) <= r["run_seconds"], "Invalid calibration time")


def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["sources"] == _sources(), "Different scripts or protocol")
    for key in ("trainer_version", "torch", "transformers"):
        _require(isinstance(data[key], str) and data[key].strip(), "Missing package version")
    _require(len(data["cases"]) == len(list(_blocks())), "Incomplete experiment")
    gaps = {x: [] for x in ("local_vs_legacy", "default_vs_best", "probe_vs_best")}
    deviations = {k: [] for k in DIFFS}
    for case, (name, seed, order) in zip(data["cases"], _blocks()):
        runs = case["runs"]
        _require(case["recipe"] == name and case["seed"] == seed and case["order"] == order
                 and set(runs) == set(order), "Wrong case or arms")
        for arm in order:
            r = runs[arm]
            _check_run(r, arm, name, seed, data["trainer_version"])
            if r["devices"] == ["cpu"]:
                for key in ("model_sha256", "optimizer_sha256", "losses", "validation", "check"):
                    _require(r[key] == runs["direct"][key], "CPU result differs from uninterrupted training")
            for key in DIFFS:
                deviations[key].append(r["check"][key])
        values = [r["validation"] for r in runs.values()]
        _require(max(values) - min(values) <= 1.e-5, "Validation mismatch")
        walls = {k: r["wall_seconds"] for k, r in runs.items()}
        best = min(walls["cpu"], walls["mps"])
        gaps["local_vs_legacy"].append(100 * (walls["local_resume"] / walls["legacy_resume"] - 1))
        for arm in ("default", "probe"):
            gaps[arm + "_vs_best"].append(100 * (walls[arm] / best - 1))
    return dict(maximum_differences={k: max(v) for k, v in deviations.items()},
                wall_gap_percent={k: dict(median=median(v), worst=max(v)) for k, v in gaps.items()})


def check(data):
    computed = _summary(data)
    _require(data["passed"] is True and data["summary"] == computed, "Summary does not match measurements")
    return data


def measure():
    data = dict(protocol=PROTOCOL, sources=_sources(), trainer_version=version("forest-p"),
                torch=version("torch"), transformers=version("transformers"), cases=[])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX"):
        env.pop(key, None)
    with TemporaryDirectory(prefix="forest-client-") as tmp:
        client = Path(tmp).resolve()
        _require(not client.is_relative_to(ROOT), "Run with a temporary directory outside this project")
        for script in FILES:
            shutil.copyfile(script, client / script.name)
        for name, seed, order in _blocks():
            runs = {}
            for arm in order:
                command = [sys.executable, "-s", "-B", FILES[-1].name, name, str(seed), arm]
                start = perf_counter()
                raw = subprocess.check_output([*command, repr(start)], cwd=client, env=env, timeout=180)
                end = perf_counter()
                r = json.loads(raw)
                r["wall_seconds"] = end - start
                _check_run(r, arm, name, seed, data["trainer_version"])
                runs[arm] = r
                print(name, seed, arm, r["devices"][0], round(end - start, 4), file=sys.stderr, flush=True)
            data["cases"].append(dict(recipe=name, seed=seed, order=order, runs=runs))
        for script in FILES:
            _require(script.read_bytes() == (client / script.name).read_bytes(), "Changed client script")
    data.update(passed=True, summary=_summary(data))
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--output", type=Path)
    option.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        result = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = measure()
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
