"""Exercise local Qwen LoRA recovery after a spawned helper exits.

A checkpoint-enabled reference and two different restarts use the same
recipe. The interrupted helper exits just after a durable commit. This test
uses a new directory and never modifies a user's existing checkpoints.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_cluster import _digest, _verify_end
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_trials import prepare


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(reports, split, *, tolerance=2.e-4):
    """Compare committed history, actual post-resume shards and end states."""
    ref = reports["reference"]
    steps = ref["contract"]["steps"]
    _require(0 < split < steps and 0 <= tolerance < math.inf, "Invalid recovery boundaries")
    summary = {}
    for name, cursor, shrunk in (("reference", 0, False), ("same", split, False),
                                  ("shrink", split, True), ("repeat", steps, True)):
        report = reports[name]
        contract, history, workers = report["contract"], report["history"], report["workers"]
        expected = dict(ref["contract"])
        if shrunk:
            expected.update(mode="single", devices=expected["devices"][:1])
        _require(contract == expected and ref["contract"]["mode"] == "local-pair", "Training recipe changed")
        for i, worker in enumerate(workers):
            for key in ("torch", "device", "cpu_threads", "microbatch_size", "host_sha256"):
                _require(worker[key] == ref["workers"][i][key], f"Worker {key} changed")
            _require(worker["trajectory_sha256"] == _digest(history), "History digest mismatch")
        _verify_end(contract, workers, history, cursor=cursor)
        state = report["recovery"]
        _require(state["resumed_from_step"] == cursor and state["executed_steps"] == steps - cursor
                 and state["omit_frozen"] is True and state["checkpoint_bytes"] > 0, "Wrong checkpoint boundary")
        _require(report["optimizer_steps"] == steps and report["valid_tokens"] == ref["valid_tokens"]
                 == sum(h["valid_tokens"] for h in history)
                 and report["validation_tokens"] == ref["validation_tokens"], "Bad optimizer or token cursor")
        _require(all(len(h["allocations"]) == (1 if shrunk and i >= split else 2)
                     for i, h in enumerate(history)), "Incorrect partition widths")
        retired = sum(r["allocations"][1] for r in ref["history"][:split])
        _require(state["retired_samples_by_rank"] == ([retired] if shrunk else []), "Wrong retired work")
        _require(history[:split] == ref["history"][:split], "The committed prefix changed")
        _require(all(a["valid_tokens"] == b["valid_tokens"] for a, b in zip(history, ref["history"])),
                 "Token ordering changed")
        target = reports["shrink"] if name == "repeat" else ref
        gap = max(abs(h["loss"] - t["loss"]) for h, t in zip(history, target["history"]))
        validation_gap = abs(report["validation_loss"] - target["validation_loss"])
        _require(math.isfinite(report["validation_loss"]) and report["validation_loss"] >= 0
                 and gap <= tolerance and validation_gap <= tolerance, "Recovery exceeded loss tolerance")
        exact = workers[0]["adapter_sha256"] == target["workers"][0]["adapter_sha256"]
        if name != "shrink":
            _require(exact and history == target["history"] and validation_gap == 0,
                     "Non-identical replay under the same topology")
        if name == "repeat":
            _require(state["checkpoint_sha256"] == target["recovery"]["checkpoint_sha256"],
                     "Re-running a completed target created a new checkpoint")
        summary[name] = dict(cursor=cursor, new_steps=steps - cursor, valid_tokens=report["valid_tokens"],
                             adapter_matches_reference=workers[0]["adapter_sha256"] == ref["workers"][0]["adapter_sha256"],
                             compared_with="shrink" if name == "repeat" else "reference",
                             max_step_loss_gap=gap, validation_gap=validation_gap, validation_loss=report["validation_loss"],
                             checkpoint_bytes=state["checkpoint_bytes"], retired_samples_by_rank=state["retired_samples_by_rank"])
    return summary


def snapshot(directory, step):
    matches = list(directory.glob(f"forest-p-v1-*/{step:020d}-*.pt"))
    _require(len(matches) == 1, f"Expected one checkpoint at {step}")
    path, = matches
    digest = sha256(path.read_bytes()).hexdigest()
    _require(digest == path.stem.split("-")[-1], "Corrupt checkpoint")
    return path, digest


def check_training_state(root, steps):
    import torch

    def identical(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
        return a == b

    def load(phase):
        path, digest = snapshot(root / phase, steps)
        data = torch.load(path, weights_only=True, map_location="cpu")
        _require(data["cursor"] == steps and data["config"]["omit_frozen"], "Wrong snapshot")
        frozen = {p[0] for p in data["schema"]["params"] if not p[3]}
        _require(frozen and frozen.isdisjoint(data["model"]), "Frozen tensors present in snapshot")
        _require(data["optimizer"]["state"], "Missing AdamW state")
        return data, digest

    a, _ = load("reference")
    b, _ = load("same")
    for key in ("model", "nonpersistent", "optimizer", "scheduler", "rng"):
        _require(identical(a[key], b[key]), f"Same-topology {key} mismatch")
    _require(a["base_fingerprint"] == b["base_fingerprint"], "Different base model")
    c, _ = load("shrink")
    _require(c["base_fingerprint"] == a["base_fingerprint"], "Shrunk run changed base model")
    return dict(same_topology_exact=["model", "nonpersistent", "optimizer", "scheduler", "rng"],
                frozen_parameters_omitted=True)


def reload_export(args, report):
    """Reload an independent base with PEFT, then replay held-out logits."""
    import peft
    import torch
    import transformers
    from examples.finetune_qwen import encode, load_qwen_base, parameter_digest
    from forest_p.hf import causal_lm_loss

    options = dict(local_files_only=True, trust_remote_code=False)
    base = load_qwen_base(args.model_dir, transformers.AutoConfig.from_pretrained(args.model_dir, **options))
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, **options)
    valid = encode(args.output / "data" / "validation.txt", tokenizer, 64, base.config.vocab_size)
    model = peft.PeftModel.from_pretrained(base, args.output / "adapter", is_trainable=True,
                                          local_files_only=True).to(args.device).eval()
    _require(parameter_digest(model, True) == report["workers"][0]["adapter_sha256"]
             and parameter_digest(model, False) == report["contract"]["frozen_sha256"], "PEFT reload mismatch")
    total = count = 0
    with torch.no_grad():
        for i in range(len(valid["input_ids"])):
            batch = {k: v[i:i + 1].to(args.device) for k, v in valid.items()}
            loss, n = causal_lm_loss(model, batch)
            total += loss.item()
            count += n.item()
    _require(count == report["validation_tokens"] and total / count == report["validation_loss"],
             "Exported PEFT validation changed")
    return dict(same_adapter=True, same_frozen_base=True, validation_loss=total / count, validation_tokens=count)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    data = root / "data"
    digests = prepare(args.corpus, data)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS=str(args.cpu_threads))
    common = [sys.executable, "-B", str(Path(__file__).with_name("qwen_cluster.py")), "--model-dir", str(args.model_dir),
              "--train", str(data / "train.txt"), "--validation", str(data / "validation.txt"),
              "--steps", str(args.steps), "--checkpoint-interval", str(args.split), "--max-length", "64",
              "--seed", str(args.seed), "--cpu-threads", str(args.cpu_threads), "--timeout", str(args.timeout)]
    reports, launches = {}, {}

    def launch(name, directory, *flags, pair=True, failure=False):
        mode = ["local-pair", "--devices", args.device, "cpu"] if pair else ["single", "--devices", args.device]
        target = root / (name + ".json")
        cmd = [*common, "--mode", *mode, "--output", str(target), "--checkpoint-dir", str(root / directory), *flags]
        start = time.perf_counter()
        log_path = root / (name + ".log")
        with log_path.open("xb") as log:
            status = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        launches[name] = dict(exit_code=status, wall_s=time.perf_counter() - start)
        print(name, launches[name], flush=True)
        _require((status != 0) == failure and target.exists() != failure, f"Unexpected result for {name}. Inspect {log_path}")
        if not failure:
            reports[name] = json.loads(target.read_bytes())
            path, digest = snapshot(root / directory, args.steps)
            state = reports[name]["recovery"]
            _require(state["checkpoint_sha256"] == digest and state["checkpoint_bytes"] == path.stat().st_size,
                     "Report and checkpoint disagree")

    launch("reference", "reference")
    launch("fault", "fault", "--interrupt-after", str(args.split), failure=True)
    _require((root / "fault/helper-interrupted").read_text(encoding="ascii") == str(args.split),
             "Helper did not exit at requested commit")
    committed, digest = snapshot(root / "fault", args.split)
    _require(len(list(committed.parent.glob("*.pt"))) == 1, "Unexpected extra commit")
    for key in ("same", "shrink"):
        dest = root / key / committed.parent.name
        dest.mkdir(parents=True)
        shutil.copyfile(committed, dest / committed.name)
        _require(snapshot(root / key, args.split)[1] == digest, "Checkpoint copy differs")
    launch("strict", "shrink", "--resume", pair=False, failure=True)
    _require("Checkpoint topology" in (root / "strict.log").read_text(encoding="utf-8", errors="replace"),
             "Strict resume failed for a different reason")
    launch("same", "same", "--resume")
    launch("shrink", "shrink", "--resume", "--allow-shrink", "--save-adapter", str(root / "adapter"), pair=False)
    launch("repeat", "shrink", "--resume", pair=False)
    summary = verify(reports, args.split)
    import torch
    torch.set_num_threads(args.cpu_threads)
    saved = reports["shrink"]["adapter_export"]
    for name, key in (("adapter_model.safetensors", "sha256"), ("adapter_config.json", "config_sha256")):
        _require(sha256((root / "adapter" / name).read_bytes()).hexdigest() == saved[key], "Export digest mismatch")
    result = dict(seed=args.seed, steps=args.steps, interrupted_at=args.split, devices=[args.device, "cpu"],
                  split_checkpoint_sha256=digest, fixture_sha256=digests, summary=summary, launches=launches,
                  tolerance=.0002, state=check_training_state(root, args.steps), adapter_export=saved,
                  reloaded=reload_export(args, reports["shrink"]),
                  scope="One host, local FileStore. Launch times include child startup and exit. "
                        "The fault and strict launches must fail. The repeat launch performs no training.")
    write_json_atomic(root / "summary.json", result, overwrite=False, indent=2, trailing_newline=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--split", type=int, default=16)
    p.add_argument("--seed", type=int, default=52021)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--device", choices=("mps", "cpu", "cuda:0"), default="mps")
    args = p.parse_args()
    if (not args.model_dir.is_dir() or not 0 < args.split < args.steps or not 0 <= args.seed < 2**64
            or min(args.cpu_threads, args.timeout) < 1):
        p.error("Use a local model, positive limits, a valid seed and a split strictly inside the training budget")
    run(args)


if __name__ == "__main__":
    main()
