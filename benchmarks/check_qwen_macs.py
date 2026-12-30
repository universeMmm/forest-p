"""Replay the two-Mac dev50 study with the original acceptance gate, offline.

The publisher can supply --collect RUN --output FILE for a new six-seed run
with the same base, fixture and versions. Validate the original host mapping
before replacing it with stable public identifiers. No SSH or PyTorch needed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_phases import phase_seconds
from benchmarks.run_qwen_trials import plan
from benchmarks.summarize_qwen_trials import LABELS, _load, summarize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(__file__).with_name("qwen-macs-dev50.json")
WORKERS = ("benchmarks/__init__.py", "benchmarks/_payload_meter.py", "benchmarks/qwen_cluster.py",
           "benchmarks/qwen_phases.py", "benchmarks/qwen_weights.py", "examples/finetune_qwen.py")
CONTROLLER = ("benchmarks/run_mac_forecast.py", "benchmarks/run_qwen_macs.py")
VERSIONS = {"forest-p": "0.5.0.dev50", "torch": "2.15.0", "transformers": "4.57.6",
            "peft": "0.18.1", "safetensors": "0.8.0"}
FIXTURE = {"fixture/train.txt": "6aa9a81822693d6c3864c220fcd2150159b6c8be66d40b274394fbbf29fedb8f",
           "fixture/validation.txt": "105362dd8e7b5b1dfaa05a211207bf1ee7750f2d59ec9d6bc37305497e9e7470"}
MODEL = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
HOSTS = [_digest("mac-a"), _digest("mac-b")]
FRAMES = ("gradient_upload_bytes", "weights_download_bytes", "gradient_store_seconds", "weight_store_seconds")


def _plan(first):
    _integer(first, "seed", 0)
    return dict(trials=plan(list(range(first, first + 6))))


def _sources(names):
    return {key: sha256((ROOT / key).read_bytes()).hexdigest() for key in names}


def collect(folder):
    manifest = _load(folder / "manifest.json")
    first = manifest["trials"][0]["seed"]
    _require(manifest == _plan(first), "Unexpected trial plan")
    original = summarize(folder / "manifest.json")
    _require(original["eligible"] and original == _load(folder / "summary.json"), "Invalid original summary")
    aliases = {w["host_sha256"]: HOSTS[i] for i, w in enumerate(original["scenario"]["workers"])}
    _require(len(aliases) == 2, "Expected distinct host identities")

    def read(seed, label):
        stem = f"{seed}-{label}"
        report = _load(folder / (stem + ".json"))
        for worker in report.get("workers", []):
            worker["host_sha256"] = aliases[worker["host_sha256"]]
        return dict(command=_load(folder / (stem + "-command.json")), report=report)

    trials = [dict(seed=row["seed"], order=row["order"], runs={k: read(row["seed"], k) for k in LABELS})
              for row in manifest["trials"]]
    return dict(kind="qwen-macs-dev50", inputs=_load(folder / "inputs.json"),
                controller=_sources(CONTROLLER), preflight=read(first, "preflight"), trials=trials)


def _command(run, seed, label):
    cmd, report = run["command"], run["report"]
    seconds = cmd["seconds"]
    _number(seconds, "command seconds", positive=True)
    _number(report["wall_seconds"], "wall seconds", positive=True)
    _require(cmd["seed"] == seed and cmd["label"] == label and seconds >= report["wall_seconds"],
             "Command does not match worker or time scope")
    _require(report.get("ssh_tunnel", False) is (label in ("pair", "preflight")), "Wrong tunnel mode")
    return seconds


def _frames(report, label):
    for i, worker in enumerate(report["workers"]):
        if i == 0:
            _require(all(worker[k] is None for k in FRAMES), "Unexpected root measurements")
            continue
        _require(label == "pair" and i == 1, "Unexpected peer")
        # This recipe sends dense FP32 adapter values plus a small frame per step.
        raw = report["optimizer_steps"] * report["contract"]["trainable_parameters"] * 4
        for k in FRAMES[:2]:
            _integer(worker[k], k)
            _require(raw < worker[k] < raw * 1.01, "Unexpected frame volume")
        for k in FRAMES[2:]:
            _number(worker[k], k, positive=True)
        _require(sum(worker[k] for k in FRAMES[2:]) <= report["wall_seconds"], "Impossible Store timing")


def _check_inputs(data, check_sources):
    inputs = data["inputs"]
    files = inputs["files"]
    _require(data["kind"] == "qwen-macs-dev50" and inputs["versions"] == VERSIONS, "Wrong environment")
    _require(files.keys() == set(WORKERS) | FIXTURE.keys() and data["controller"].keys() == set(CONTROLLER)
             and all(files[k] == v for k, v in FIXTURE.items()), "Unexpected inputs")
    for path, value in [*files.items(), *data["controller"].items()]:
        _hash(value, path)
    if check_sources:
        _require(files == {**_sources(WORKERS), **FIXTURE} and data["controller"] == _sources(CONTROLLER),
                 "Source files differ from this study")
    pre = data["preflight"]["report"]
    payload = ["qwen-safetensors-v1", [["model.safetensors", 988097824, MODEL]]]
    digest = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    _require(pre["kind"] == "qwen-preflight-v1" and pre["passed"] is True and pre["physical_hosts_checked"] is True
             and pre["transport"] == "TCPStore" and pre["checkpoint"]["enabled"] is False
             and pre["weights"] == dict(sha256=digest, bytes=988097824, files=1, tensors=290), "Invalid preflight")
    return pre


def _command_comparison(trials, times):
    """Use the same winning baseline in all phases so the differences add up."""
    def parts(run):
        r = run["report"]
        wall, train = r["wall_seconds"], r["training_seconds"]
        validation = r["validation_before_seconds"] + r["validation_seconds"]
        return dict(outside_wall=run["command"]["seconds"] - wall, training=train, validation=validation,
                    other_wall=wall - train - validation)

    deltas, gaps, seconds, winners = [], [], [], []
    phases = {label: [] for label in LABELS[:2]}
    for row, t in zip(trials, times, strict=True):
        for label in phases:
            phases[label].append(phase_seconds(row["runs"][label]["report"], t[label]))
        best = min(LABELS[:2], key=t.get)
        winners.append(best)
        seconds.append(t["pair"] - t[best])
        gaps.append(100 * (t["pair"] / t[best] - 1))
        pair, single = (parts(row["runs"][k]) for k in ("pair", best))
        deltas.append({k: pair[k] - single[k] for k in pair})
    return dict(command_median_gap_percent=median(gaps), command_worst_gap_percent=max(gaps),
                command_median_gap_seconds=median(seconds), command_mean_gap_seconds=mean(seconds),
                command_fastest_singles=winners,
                single_phase_medians={label: {k: median(p[k] for p in runs) for k in runs[0]}
                                      for label, runs in phases.items()},
                command_mean_phase_gaps={k: mean(d[k] for d in deltas) for k in deltas[0]},
                command_medians={k: median(t[k] for t in times) for k in LABELS})


def verify(data, *, check_sources=False):
    pre = _check_inputs(data, check_sources)
    trials = data["trials"]
    plan = _plan(pre["contract"]["seed"])
    _require(len(trials) == 6, "Expected six trials")
    _command(data["preflight"], plan["trials"][0]["seed"], "preflight")
    times, peers = [], []
    with TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps(plan))
        for trial, row in zip(trials, plan["trials"], strict=True):
            _require(row["seed"] == trial["seed"] and row["order"] == trial["order"]
                     and set(trial["runs"]) == set(LABELS), "Changed trial plan")
            durations = {}
            for label in LABELS:
                run = trial["runs"][label]
                report = run["report"]
                durations[label] = _command(run, row["seed"], label)
                _frames(report, label)
                (root / row[label]).write_text(json.dumps(report, allow_nan=False))
            times.append(durations)
            peers.append(trial["runs"]["pair"]["report"]["workers"][1])
        result = summarize(manifest)
    _require(result["eligible"], f"Invalid trials: {[r['errors'] for r in result['trials'] if r['errors']]}")
    scenario = result["scenario"]
    settings = scenario["contract"]
    _require(all(settings[k] == v for k, v in dict(steps=32, batch_size=2, lr=1e-4, max_length=64,
             trainable_parameters=540672, peft=VERSIONS["peft"],
             transformers=VERSIONS["transformers"]).items()) and scenario["valid_tokens"] == 2978
             and scenario["validation_tokens"] == 375, "Unexpected workload")
    common = {k: v for k, v in settings.items() if k not in ("trainable_parameters", "frozen_sha256")}
    _require(dict(common, devices=["mps", "mps"], mode="physical", seed=trials[0]["seed"]) == pre["contract"],
             "Preflight contract mismatch")
    for worker, host in zip(scenario["workers"], HOSTS, strict=True):
        _require(worker["host_sha256"] == host and worker["device"] == "mps"
                 and worker["microbatch_size"] == 1 and worker["cpu_threads"] == 4
                 and worker["torch"] == VERSIONS["torch"], "Unexpected worker settings")
    out = {key: result[key] for key in ("trial_count", "valid_count", "eligible", "passed", "max_abs_difference",
                                       "median_gap_percent", "worst_gap_percent", "median_gap_interval",
                                       "threshold_percent")}
    out.update(_command_comparison(trials, times))
    out["peer_medians"] = {k: median(p[k] for p in peers) for k in FRAMES}
    for field in ("wall_seconds", "training_seconds"):
        out[field] = {k: median(t["runs"][k]["report"][field] for t in trials) for k in LABELS}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path, default=DEFAULT)
    p.add_argument("--check-sources", action="store_true")
    args = p.parse_args()
    if bool(args.collect) != bool(args.output):
        p.error("Pass --collect and --output together")
    data = collect(args.collect) if args.collect else _load(args.report)
    summary = verify(data, check_sources=args.check_sources or bool(args.collect))
    if args.collect:
        data["summary"] = summary
        with args.output.open("x") as file:
            json.dump(data, file, allow_nan=False, separators=(",", ":"))
            file.write("\n")
    else:
        _require(summary == data["summary"], "Stored summary differs from replay")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
