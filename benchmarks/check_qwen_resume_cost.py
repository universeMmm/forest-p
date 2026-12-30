"""Recompute the two six-seed Qwen checkpoint comparisons without torch or weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.run_qwen_resume_cost import AFTER, BEFORE, ROLES, verify_trial
from benchmarks.summarize_qwen_trials import _load

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(__file__).with_name("qwen-resume-cost-m5.json")
SOURCES = {"recipe_sha256": ROOT / "examples/qwen_job.py", "runner_sha256": ROOT / "benchmarks/run_qwen_resume_cost.py"}
ARMS = ("before", "after")


def _receipt(run):
    for k in ("run_seconds", "command_seconds", "validation_loss"):
        _number(run[k], k, positive=True)
    _require(run["run_seconds"] < run["command_seconds"], "Missing outer command overhead")
    for k in ("steps", "optimizer_steps", "valid_tokens", "checkpoint_bytes", "digest_count"):
        _integer(run[k], k)
    _integer(run["resumed_from_step"], "resume cursor", 0)
    for t in run["digest_seconds"]:
        _number(t, "digest seconds", positive=True)
    for k in ("initial_adapter_sha256", "checkpoint_sha256"):
        _hash(run[k], k)
    check = run["check"]
    for k in ("adapter_sha256", "frozen_sha256", "workload_revision"):
        _hash(check[k], k)
    base = run["frozen_base"]
    _hash(base["fingerprint"], "fingerprint")
    _require(base["omitted_bytes"] == 1976131072 and base["raw_state_bytes"] == 2162816
             and 0 < run["checkpoint_bytes"] < 8 * 1024 * 1024, "Unrecognized compact checkpoint")
    _require(check["adapter_parameters"] == 540672 and check["rank"] == 8 and check["alpha"] == 16
             and check["validation_tokens"] == 14 and run["cpu_threads"] == 4
             and run["device"] == "mps", "Unexpected Qwen recipe")
    _require(check["adapter_sha256"] != run["initial_adapter_sha256"], "No adapter update")
    for i, row in enumerate(run["history"]):
        _number(row["loss"], "step loss", positive=True)
        _require(row["allocations"] == [2] and row["valid_tokens"] == (16, 17, 14, 16)[i],
                 "Unexpected step allocation or token count")


def _paired(trials, seconds):
    pairs = [[seconds(t["runs"][k]) for k in ARMS] for t in trials]
    savings = [100 * (1 - b / a) for a, b in pairs]
    return dict(before_seconds=median(a for a, _ in pairs), after_seconds=median(b for _, b in pairs),
                median_saved_seconds=median(a - b for a, b in pairs), faster=sum(x > 0 for x in savings),
                median_saved_percent=median(savings), worst_saved_percent=min(savings))


def summarize(study):
    """Summarize a fresh local run without asserting the published cache conditions."""
    trials = study["trials"]
    _require(study["kind"] == "qwen-resume-cost-v1" and trials, "Missing trials")
    first = trials[0]["seed"]
    _integer(first, "first seed", 0)
    for i, trial in enumerate(trials):
        expected = list(ROLES) if i % 2 == 0 else ["prefix", "after", "before", "reference"]
        _require(trial["order"] == expected and trial["seed"] == first + i
                 and set(trial["runs"]) == set(ROLES), "Invalid order, seed or arms")
        verify_trial(trial)
        for run in trial["runs"].values():
            for field in ("run_seconds", "command_seconds"):
                _number(run[field], field, positive=True)
            _require(run["device"] == study["device"] and run["run_seconds"] < run["command_seconds"],
                     "Wrong device or missing outer command overhead")
    return dict(trials=len(trials), command=_paired(trials, lambda r: r["command_seconds"]),
                training_job=_paired(trials, lambda r: r["run_seconds"]),
                digest=_paired(trials, lambda r: sum(r["digest_seconds"])),
                outside_job=_paired(trials, lambda r: r["command_seconds"] - r["run_seconds"]))


def replay(data, *, check_sources=False):
    _require(data["kind"] == "qwen-resume-comparison-v1", "Wrong study")
    result, seen, revisions = {}, set(), set()
    scenario = None
    for name, first in (("initial", 95101), ("matched", 95201)):
        group = data[name]
        cache, study = group["environments"], group["study"]
        _require(study["kind"] == "qwen-resume-cost-v1" and study["device"] == "mps", "Wrong experiment")
        for arm, version in zip(ARMS, (BEFORE, AFTER)):
            env = cache[arm]
            _require(env["version"] == version and env["dependency_count"] == 28, "Wrong installation")
            _hash(env["packages_sha256"], "dependency list")
            _hash(env["bytecode_paths_sha256"], "bytecode paths")
            _integer(env["bytecode_count"], "bytecode count", 0)
            _require(env["packages_sha256"] == data["initial"]["environments"]["before"]["packages_sha256"],
                     "Different dependencies")
        if name == "matched":
            _require(cache["before"]["bytecode_paths_sha256"] == cache["after"]["bytecode_paths_sha256"]
                     and cache["before"]["bytecode_count"] == cache["after"]["bytecode_count"] > 0,
                     "Unmatched bytecode cache")
        else:
            _require(cache["before"]["bytecode_count"] > 0 == cache["after"]["bytecode_count"],
                     "Expected the original asymmetric cache")
        for k, path in SOURCES.items():
            _hash(study[k], k)
            _require(study[k] == data["initial"]["study"][k], "Source changed between groups")
            if check_sources:
                _require(sha256(path.read_bytes()).hexdigest() == study[k], "Study source has changed")
        trials = study["trials"]
        _require(len(trials) == 6, "Expected six paired trials")
        _require(trials[0]["seed"] == first, "Wrong seed range")
        result[name] = summarize(study)
        for trial in trials:
            for run in trial["runs"].values():
                _receipt(run)
                _require(run["versions"] == dict(torch="2.15.0", python="3.13.14", transformers="4.57.6",
                                                 peft="0.18.1", safetensors="0.8.0"), "Unexpected runtime")
                env = (run["versions"], run["frozen_base"], run["check"]["frozen_sha256"])
                if scenario is None:
                    scenario = env
                _require(scenario == env, "Model or library versions changed")
            ref = trial["runs"]["reference"]
            _require(ref["check"]["adapter_sha256"] != trial["runs"]["prefix"]["check"]["adapter_sha256"],
                     "No update after resume")
            seen.add(ref["initial_adapter_sha256"])
            revisions.add(ref["check"]["workload_revision"])
    _require(len(seen) == len(revisions) == 12, "Repeated workload or initial adapter")
    return dict(training_runs=48, exact_resume_matches=24, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, default=DEFAULT, nargs="?")
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--study", type=Path, help="Summarize a fresh run_qwen_resume_cost.py summary.json")
    args = parser.parse_args()
    if args.study and (args.check_sources or args.report != DEFAULT):
        parser.error("Use --study on its own for a new run")
    output = summarize(_load(args.study)) if args.study else replay(_load(args.report), check_sources=args.check_sources)
    print(json.dumps(output, indent=2, allow_nan=False))

