"""Reload each Qwen LoRA adapter from a checked two-seed experiments receipt."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples import qwen_job
from forest_p._cli_experiments import summarize
from forest_p._cli_training import _unique


def verify(receipt, directory, device="cpu"):
    data = json.loads(Path(receipt).read_bytes(), object_pairs_hook=_unique)
    directory = Path(directory)
    summary = summarize(data, verify_export=directory)
    if (data["recipe_sha256"] != sha256(Path(qwen_job.__file__).read_bytes()).hexdigest()
            or data["export_kind"] != "adapter"):
        raise ValueError("Expected an experiments receipt from the matching qwen_job.py and two PEFT adapters")
    job = qwen_job.make_job()
    tasks = {t["task"]: t["attempts"][0]["result"]["metrics"]["check"] for t in data["report"]["tasks"]}
    rows = []
    for name, row in zip(("a", "b"), summary["tasks"], strict=True):
        check = tasks[name]
        seed = row["seed"]
        if (not row["export_verified"] or check["rank"] != qwen_job.RANK or check["alpha"] != qwen_job.ALPHA
                or check["workload_revision"] != qwen_job.workload_revision(replace(job, seed=seed))
                or row["optimizer_steps"] != summary["steps"]):
            raise ValueError("Seed, configuration or data revision differs")
        current = qwen_job.reload_validation(directory / f"seed-{seed}.adapter", device)
        gap = abs(current["validation"] - row["validation"])
        if (not math.isfinite(gap) or gap > 2.e-4
                or current["workload_revision"] != qwen_job.workload_revision(job)
                or current["adapter_parameters"] != row["export"]["parameter_count"]
                or any(current[k] != check[k] for k in ("frozen_sha256", "adapter_sha256",
                                                        "adapter_parameters", "validation_tokens"))):
            raise ValueError("Reloaded adapter, base, token count or score differs from training")
        rows.append(dict(seed=seed, adapter_sha256=current["adapter_sha256"],
                         frozen_sha256=current["frozen_sha256"], validation=current["validation"],
                         validation_difference=gap, validation_tokens=current["validation_tokens"],
                         adapter_parameters=current["adapter_parameters"]))
    if rows[0]["frozen_sha256"] != rows[1]["frozen_sha256"]:
        raise ValueError("Different base models within a pair")
    return dict(passed=True, device=device, receipt_sha256=data["sha256"], tasks=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    print(json.dumps(verify(args.receipt, args.directory, args.device), allow_nan=False))
