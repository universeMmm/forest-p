"""Measure optimizer and operator combinations on identical variable-length TinyDecoder updates."""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._matched_routes import capture_metadata
from benchmarks.compare_online import source_snapshot
from benchmarks.compare_orchestration import MAX_VALIDATION_LOSS_DIFFERENCE
from benchmarks.report import effect, write_json_atomic
from benchmarks.train import CORPUS_SHA, checked_data


LAYOUTS = ("legacy", "standalone", "chain", "combined")
OPTIMIZERS = ("single", "foreach", "fused")
INPUT_FIELDS = ("seed", "initial_weights_sha256", "actual_batches_sha256", "final_sampler_sha256",
                "model_source_sha256", "corpus_sha256", "steps", "tail_steps", "batch", "sequence_length",
                "parameter_count", "precision", "optimizer", "lr", "compiled", "external_sync_steps",
                "full_tokens", "tail_tokens", "variable_batches", "variable_validation_tokens", "validation_path")


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    write_json_atomic(path, record, separators=(",", ":"))


def modes(args):
    if args.stage == "layouts":
        return {name: ("dynamic", "current", name, args.optimizer) for name in LAYOUTS}
    if args.stage == "optimizers":
        return {f"{arm}_{opt}": (arm, "current", "legacy", opt)
                for arm in ("native", "dynamic") for opt in OPTIMIZERS}
    return {"previous": ("dynamic", "previous", "legacy", "single"),
            "native_tuned": ("native", "current", "legacy", args.native_optimizer),
            "previous_tuned": ("dynamic", "previous", "legacy", args.optimizer),
            "new_ffn": ("dynamic", "current", "legacy", args.optimizer),
            "online": ("dynamic", "current", "auto", "forest-p"),
            "fixed": ("static", "current", "auto", "forest-p")}


def orders(labels, count):
    n = len(labels)
    offsets = [0] + [(i + 1) // 2 if i % 2 else n - i // 2 for i in range(1, n)]
    return [[labels[(i + seed) % n] for i in offsets] for seed in range(count)]


def validate(r, arm, seed, steps, tail, layout, optimizer, package, model_sha):
    if not (r["seed"] == seed and r["arm"] == arm and r["metadata"]["chip"] == "Apple M5"
            and r["package_source_sha256"] == package and r["model_source_sha256"] == model_sha
            and r["norm_layout"] == layout and r["steps"] == steps and r["tail_steps"] == tail
            and r["precision"] == "torch.float32" and not r["compiled"]
            and r["external_sync_steps"] == [0, 1, steps - tail, steps] and r["validation_path"] == "native"
            and r["optimizer_hooks"] == dict(static_dispatch=arm != "dynamic", pre=arm == "dynamic", post=arm == "dynamic")
            and r["forest_p_enabled"] == (arm != "native")
            and (r["fused"], r["foreach"]) == (optimizer == "fused", optimizer == "foreach")
            and r["actual_batches_sha256"] == r["variable_batches"]["batches_sha256"]
            and r["corpus_sha256"] == CORPUS_SHA and math.isclose(r["full_tokens_s"], r["full_tokens"] / r["training_s"])
            and all(math.isfinite(r[k]) for k in ("validation_loss", "variable_validation_loss", "train_loss"))):
        raise ValueError(f"Invalid {arm} result at seed {seed}")


def run(args, cfg, label, spec, seed, steps, tail):
    arm, build, layout, opt = spec
    path = args.pythonpath if build == "current" else args.previous_pythonpath
    folder = args.output / label
    folder.mkdir(exist_ok=True)
    file = folder / f"{seed}-{arm}.json"
    resolved_layout = args.chosen_layout if layout == "auto" else layout
    resolved_opt = args.optimizer if opt == "forest-p" else ("single" if opt == "workload" else opt)
    if file.exists():
        result = read(file)
    else:
        # The worker publishes one complete run. A stopped worker cannot leave a
        # partial result that will be mistaken for a finished arm on restart.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            command = [sys.executable, str(Path(__file__).with_name("compare_orchestration.py")),
                       "--device", "mps", "--variable-length", "--native-validation", "--verify-hooks",
                       "--data", str(args.data.resolve()), "--output", tmp, "--arm", arm, "--seed", str(seed),
                       "--steps", str(steps), "--tail-steps", str(tail), "--norm-layout", layout, "--adamw", opt]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(path.resolve()), str(Path(__file__).resolve().parents[1]))))
            subprocess.run(command, check=True, env=env)
            result = read(Path(tmp) / file.name)
            if Path(result["metadata"]["forest_p_module"]).resolve() != (path / "forest_p/__init__.py").resolve():
                raise ValueError("Worker loaded a different forest-p package")
            result["metadata"] = capture_metadata(result["metadata"])
    validate(result, arm, seed, steps, tail, resolved_layout, resolved_opt,
             cfg["sources"][build], cfg["harness"]["tiny_decoder.py"])
    if not file.exists():
        write(file, result)
    return result


def contrast(rows, a, b):
    full = effect([r[b]["full_tokens_s"] / r[a]["full_tokens_s"] for r in rows])
    gaps = {key: max(abs(r[b][key] - r[a][key]) for r in rows)
            for key in ("validation_loss", "variable_validation_loss")}
    return dict(full=full, max_abs_difference=gaps, quality_passed=max(gaps.values()) <= MAX_VALIDATION_LOSS_DIFFERENCE)


def summarize(rows, labels):
    for row in rows:
        reference = row[labels[0]]
        for r in row.values():
            if any(r[k] != reference[k] for k in INPUT_FIELDS) or r["metadata"] != reference["metadata"]:
                raise ValueError(f"Unmatched inputs or runtime at seed {reference['seed']}")
    metrics = {}
    for label in labels:
        workloads = [w for row in rows for w in row[label]["policy"]["workloads"]]
        metrics[label] = dict(tokens_s=statistics.median(row[label]["full_tokens_s"] for row in rows),
                              seconds=statistics.median(row[label]["training_s"] for row in rows),
                              loss=statistics.median(row[label]["variable_validation_loss"] for row in rows),
                              probes=sum(w["challenger_steps"] for w in workloads),
                              measured=sum(w["measured_steps"] for w in workloads),
                              switches=sum(d["selected"] != d["previous"] for w in workloads for d in w["decisions"]))
    comparisons = {f"{b}_over_{a}": contrast(rows, a, b) for a, b in itertools.combinations(labels, 2)}
    return dict(metrics=metrics, contrasts=comparisons, valid_tokens=sum(r[labels[0]]["full_tokens"] for r in rows),
                quality_passed=all(v["quality_passed"] for v in comparisons.values()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("optimizers", "layouts", "training"), required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--pythonpath", type=Path, default=Path(__file__).resolve().parents[1] / "python")
    cli.add_argument("--previous-pythonpath", type=Path)
    cli.add_argument("--optimizer", choices=OPTIMIZERS, default="fused")
    cli.add_argument("--native-optimizer", choices=OPTIMIZERS, default="fused")
    cli.add_argument("--chosen-layout", choices=LAYOUTS)
    args = cli.parse_args()
    if args.stage == "training" and not (args.previous_pythonpath and args.chosen_layout):
        cli.error("training requires the previous package and the expected default layout")
    checked_data(args.data.read_bytes())
    specs = modes(args)
    labels = list(specs)
    seeds = {"optimizers": range(801, 807), "layouts": range(821, 829), "training": range(101, 113)}[args.stage]
    schedule = orders(labels, len(seeds))
    packages = {"current": source_snapshot(args.pythonpath)}
    if args.stage == "training":
        packages["previous"] = source_snapshot(args.previous_pythonpath)
    dependencies = ("compare_combinations.py", "compare_orchestration.py", "compare_online.py", "report.py",
                    "tiny_decoder.py", "train.py", "devices.py", "_matched_routes.py", "_variable_corpus.py",
                    "_variable_validation.py")
    harness = {k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in dependencies}
    config = dict(stage=args.stage, seeds=list(seeds), orders=schedule, chosen=args.chosen_layout,
                  arms={k: list(v) for k, v in specs.items()}, sources=packages, harness=harness)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "config.json"
    if manifest.exists() and read(manifest) != config:
        cli.error("Treatment, source or schedule differs from the existing results")
    if not manifest.exists():
        write(manifest, config)
    for label in labels:
        run(args, config, label, specs[label], seeds.start - 1, 16, 8)
    rows = []
    for seed, order in zip(seeds, schedule):
        row = {}
        for label in order:
            print(seed, label, flush=True)
            row[label] = run(args, config, label, specs[label], seed, 384, 64)
        rows.append(row)
    summary = summarize(rows, labels)
    if args.stage == "layouts":
        eligible = [l for l in LAYOUTS[1:] if summary["contrasts"][f"{l}_over_legacy"]["quality_passed"]
                    and summary["contrasts"][f"{l}_over_legacy"]["full"]["ci95_percent"][0] > 0]
        selected = max(eligible, key=lambda l: summary["contrasts"][f"{l}_over_legacy"]["full"]["percent"], default="legacy")
        if "standalone" in eligible and contrast(rows, "standalone", selected)["full"]["percent"] < 0.5:
            selected = "standalone"
        summary["selected"] = selected
    if args.stage == "training":
        summary["contrasts"]["online_over_fixed"] = contrast(rows, "fixed", "online")
    write(args.output / "summary.json", summary)
    print(json.dumps(summary))
    if not summary["quality_passed"]:
        raise SystemExit("Validation quality gate exceeded")


if __name__ == "__main__":
    main()
