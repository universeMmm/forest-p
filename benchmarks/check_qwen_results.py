"""Recompute the bundled local Qwen comparisons without PyTorch or weights.

Only report consistency is checked offline. Testing checkpoint tensor equality
and actual PEFT reload requires running validate_qwen_recovery.py.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _finite, _unique
from benchmarks.run_qwen_trials import plan
from benchmarks.summarize_qwen_trials import LABELS, TOLERANCE, summarize
from benchmarks.validate_qwen_recovery import verify


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(study):
    counts = {}
    for name in ("trials", "cross_check"):
        group = study[name]
        # Generate paths locally. Do not interpret arbitrary filenames in an archive.
        entries = plan(group["seeds"])
        _check(all(isinstance(seed, int) for seed in group["seeds"]), "Invalid seeds")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(dict(trials=entries)), encoding="utf-8")
            _check(len(entries) == len(group["runs"]), "Missing runs")
            for entry, runs in zip(entries, group["runs"]):
                for label in LABELS:
                    (folder / entry[label]).write_text(json.dumps(runs[label], allow_nan=False), encoding="utf-8")
            result = summarize(manifest)
        _check(result == group["summary"], f"Incorrect {name} summary")
        _check(not result["eligible"] and result["scenario"]["mode"] == "local-pair"
               and result["valid_count"] == len(entries), "Incorrect local trial evidence")
        counts[name] = result["valid_count"]
    runs = study["recovery"]["runs"]
    evidence = study["recovery"]["evidence"]
    _check(evidence["tolerance"] == TOLERANCE, "Wrong recovery tolerance")
    recomputed = verify(runs, evidence["interrupted_at"], tolerance=TOLERANCE)
    _check(recomputed == evidence["summary"], "Incorrect recovery summary")
    for name in ("reference", "same", "shrink", "repeat", "strict", "fault"):
        _check((evidence["launches"][name]["exit_code"] != 0) == (name in ("strict", "fault")),
               "Unexpected process outcome")
    cross = study["cross_check"]["runs"][0]["pair"]
    _check(all(cross[k] == runs["reference"][k] for k in ("contract", "history", "validation_loss", "valid_tokens"))
           and cross["workers"][0]["adapter_sha256"] == runs["reference"]["workers"][0]["adapter_sha256"],
           "Checkpointing changed the reference result")
    _check(evidence["adapter_export"] == runs["shrink"]["adapter_export"]
           and evidence["reloaded"]["validation_loss"] == runs["shrink"]["validation_loss"]
           and evidence["reloaded"]["validation_tokens"] == runs["shrink"]["validation_tokens"],
           "PEFT reload record differs from the recovered run")
    return dict(**counts, recovery_paths=len(recomputed), physical_hosts_tested=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=Path(__file__).with_name("qwen-m5.json"))
    args = parser.parse_args()
    print(json.dumps(replay(json.loads(args.report.read_bytes(), object_pairs_hook=_unique,
                                      parse_constant=_finite, parse_float=_finite))))
