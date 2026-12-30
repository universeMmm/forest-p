"""Run local Qwen trials serially, keeping the planned order and partial results.

Use --prepare-only for fixture generation without loading PyTorch. For physical
trials start qwen_cluster.py on the two machines instead. Paths in the generated
manifest are relative to its directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.train import checked_data
from benchmarks.report import write_json_atomic


def prepare(corpus, folder):
    words = checked_data(corpus.read_bytes()).split()
    rows = {}
    for key, count, start in (("train", 64, 0), ("validation", 8, len(words) * 9 // 10)):
        offset, docs = start, []
        for i in range(count):
            length = (22, 29, 37, 44)[i % 4]
            doc = words[offset:offset + length]
            if len(doc) != length:
                raise ValueError("Insufficient words for the requested split")
            docs.append(" ".join(doc))
            offset += length
        if key == "train" and offset > len(words) * 9 // 10:
            raise ValueError("Overlapping train and validation ranges")
        rows[key] = docs
    if len(set(rows["train"] + rows["validation"])) != 72:
        raise ValueError("Duplicate document")
    folder.mkdir(parents=True, exist_ok=False)
    for name, docs in rows.items():
        (folder / (name + ".txt")).write_bytes(("\n".join(docs) + "\n").encode("utf-8"))
    return {key: hashlib.sha256((folder / (key + ".txt")).read_bytes()).hexdigest() for key in rows}


def plan(seeds):
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds):
        raise ValueError("Use distinct unsigned 64-bit seeds")
    labels = ["single_a", "single_b", "pair"]
    return [dict(seed=s, order=labels[::-1] if i % 2 else labels.copy(),
                 **{name: f"{s}-{name}.json" for name in labels}) for i, s in enumerate(seeds)]


def run(args):
    folder = args.output
    trials = plan(args.seeds)
    digests = prepare(args.corpus, folder)
    if args.prepare_only:
        return
    (folder / "manifest.json").write_text(json.dumps({"trials": trials}, indent=2) + "\n", encoding="utf-8")
    settings = dict(fixture_sha256=digests, accelerator=args.accelerator, cpu_threads=args.cpu_threads,
                    max_length=64, batch_size=2, microbatch_size=1, epochs=args.epochs, lr=1.e-4)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    commands = {"single_a": ["single", "--devices", args.accelerator], "single_b": ["single", "--devices", "cpu"],
                "pair": ["local-pair", "--devices", args.accelerator, "cpu"]}
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS=str(args.cpu_threads))
    failed = False
    for trial in trials:
        for name in trial["order"]:
            target = folder / trial[name]
            cmd = [sys.executable, "-B", str(Path(__file__).with_name("qwen_cluster.py")),
                   "--mode", *commands[name], "--model-dir", str(args.model_dir),
                   "--train", str(folder / "train.txt"), "--validation", str(folder / "validation.txt"),
                   "--max-length", "64", "--cpu-threads", str(args.cpu_threads), "--seed", str(trial["seed"]),
                   "--epochs", str(args.epochs), "--batch-size", "2", "--microbatch-size", "1", "--lr", "0.0001",
                   "--output", str(target)]
            with target.with_suffix(".log").open("xb") as log:
                status = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if status != 0 or not target.is_file():
                failed = True
                trial.setdefault("errors", []).append(f"{name} failed (exit {status}, report={target.is_file()})")
                write_json_atomic(folder / "manifest.json", {"trials": trials}, indent=2, trailing_newline=True)
            print(trial["seed"], name, status, flush=True)
    if failed:
        raise SystemExit("One or more launches failed. Inspect the per-run logs before summarizing.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(52001, 52007)))
    args = p.parse_args()
    if not args.prepare_only and (not args.model_dir or not args.model_dir.is_dir()):
        p.error("Provide a local --model-dir")
    if min(args.epochs, args.cpu_threads) < 1:
        p.error("Use positive epochs and thread count")
    run(args)


if __name__ == "__main__":
    main()
