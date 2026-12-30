"""Offline quality and wall-time comparison of three qwen_cluster.py reports.

  python benchmarks/compare_qwen_cluster.py --single-a A.json --single-b B.json --pair AB.json

Supply singles in pair rank order. Each must use its corresponding host,
device, PyTorch build, microbatch size and CPU thread count. No training runs.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re

if __package__:
    from .qwen_cluster import _digest, _verify_end
else:
    from qwen_cluster import _digest, _verify_end


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, field, minimum=1):
    _require(type(value) is int and value >= minimum, f"Invalid {field}")


def _number(value, field, *, positive=False):
    _require(type(value) in (int, float) and math.isfinite(value)
             and (value > 0 if positive else value >= 0), f"Invalid {field}")


def _hash(value, field):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"Invalid {field}")


def _validate(report, *, pair):
    _require("recovery" not in report and "adapter_export" not in report,
             "Recovery and export launches are excluded from the speed comparison")
    contract = report["contract"]
    count = 2 if pair else 1
    mode = contract["mode"]
    _require(mode in (("local-pair", "physical") if pair else ("single",)), "Unexpected mode")
    physical = mode == "physical"
    _require(report["physical_hosts_checked"] is physical
             and report["transport"] == ("TCPStore" if physical else "FileStore"), "Invalid host evidence")
    devices = contract["devices"]
    _require(isinstance(devices, list) and len(devices) == count
             and all(re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", d) for d in devices), "Invalid devices")
    for field in ("config_sha256", "train_sha256", "validation_sha256", "frozen_sha256", "initial_adapter_sha256"):
        _hash(contract[field], field)
    for field in ("steps", "batch_size", "max_length", "trainable_parameters", "lora_rank", "alpha"):
        _integer(contract[field], field)
    _integer(contract["seed"], "seed", 0)
    _number(contract["lr"], "lr", positive=True)
    _require(contract["seed"] < 2**64 and contract["batch_size"] >= count and contract["max_length"] >= 2,
             "Invalid training limits")
    _require(contract["model"] == "qwen2" and contract["targets"] == ["q_proj", "v_proj"]
             and contract["lora_rank"] == 8 and contract["alpha"] == 16 and contract["dtype"] == "float32",
             "Unexpected Qwen LoRA settings")
    for field in ("transformers", "peft"):
        _require(isinstance(contract[field], str) and contract[field].strip(), f"Missing {field} version")
    for field in ("time_scope", "byte_scope"):
        _require(isinstance(report[field], str) and report[field].strip(), f"Missing {field}")
    for field in ("training_seconds", "wall_seconds", "validation_before_seconds", "validation_seconds"):
        _number(report[field], field, positive=True)
    _require(report["wall_seconds"] >= report["training_seconds"] + report["validation_before_seconds"]
             + report["validation_seconds"], "Inconsistent wall time")
    for field in ("validation_before", "validation_loss"):
        _number(report[field], field)
    for field in ("optimizer_steps", "valid_tokens", "validation_tokens"):
        _integer(report[field], field)
    history, workers = report["history"], report["workers"]
    steps, batch = contract["steps"], contract["batch_size"]
    _require(isinstance(history, list) and len(history) == steps == report["optimizer_steps"],
             "Incomplete optimizer steps")
    for row in history:
        _number(row["loss"], "step loss")
        _integer(row["valid_tokens"], "step valid_tokens")
        _require(batch <= row["valid_tokens"] <= batch * (contract["max_length"] - 1), "Invalid step token count")
        _require(isinstance(row["allocations"], list) and len(row["allocations"]) == count, "Invalid allocations")
        for allocation in row["allocations"]:
            _integer(allocation, "allocation")
    _require(sum(r["valid_tokens"] for r in history) == report["valid_tokens"], "Wrong total valid_tokens")
    _require(isinstance(workers, list) and len(workers) == count, "Missing worker receipts")
    trajectory = _digest(history)
    for rank, worker in enumerate(workers):
        _require(type(worker.get("resumed_from_step", 0)) is int and worker.get("resumed_from_step", 0) == 0,
                 "A speed comparison must run from the original weights")
        for field in ("rank", "node_rank"):
            _integer(worker[field], field, 0)
            _require(worker[field] == rank, f"Wrong {field}")
        _require(worker["device"] == devices[rank], "Unexpected worker device")
        _require(isinstance(worker["torch"], str) and worker["torch"].strip(), "Missing torch version")
        for field in ("cpu_threads", "microbatch_size"):
            _integer(worker[field], field)
        _number(worker["trainer_init_seconds"], "trainer_init_seconds")
        for field in ("gradient_upload_bytes", "weights_download_bytes"):
            if worker[field] is not None:  # The meter cannot see all transports.
                _integer(worker[field], field, 0)
        for field in ("host_sha256", "adapter_sha256"):
            _hash(worker[field], field)
        _require(worker["trajectory_sha256"] == trajectory, "Worker trajectory digest disagrees with history")
        for field in ("starts", "samples"):
            _require(isinstance(worker[field], list) and len(worker[field]) == steps, "Incomplete shard receipts")
            for value in worker[field]:
                _integer(value, field, 0 if field == "starts" else 1)
    _require(len({w["host_sha256"] for w in workers}) == (2 if physical else 1), "Wrong host count")
    _verify_end(contract, workers, history)
    return {k: v for k, v in contract.items() if k not in ("mode", "devices")}


def compare(single_a, single_b, pair, tolerance=2.e-4):
    """Require all three runs to agree within one absolute loss tolerance."""
    _number(tolerance, "tolerance")
    reports = dict(single_a=single_a, single_b=single_b, pair=pair)
    for label, report in reports.items():
        try:
            contract = _validate(report, pair=label == "pair")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} report is invalid ({exc})") from exc
        if label == "single_a":
            reference = contract
        elif reference != contract:
            different = sorted(k for k in reference.keys() | contract.keys() if
                               k not in reference or k not in contract or reference[k] != contract[k])
            raise ValueError(f"{label} training contract mismatch in {different}")
        for field in ("time_scope", "byte_scope", "validation_tokens", "valid_tokens"):
            _require(report[field] == single_a[field], f"{label} {field} mismatch")
    for rank, single in enumerate((single_a, single_b)):
        for field in ("host_sha256", "device", "torch", "microbatch_size", "cpu_threads"):
            _require(single["workers"][0][field] == pair["workers"][rank][field],
                     f"Single baseline for rank {rank} has a different {field}")

    def spread(values):
        return max(values) - min(values)

    gaps = {key: spread([r[key] for r in reports.values()]) for key in ("validation_before", "validation_loss")}
    gaps["trajectory"] = 0.
    for step, rows in enumerate(zip(*(r["history"] for r in reports.values()), strict=True), 1):
        _require(len({r["valid_tokens"] for r in rows}) == 1, f"Step {step} valid_tokens mismatch")
        gap = spread([row["loss"] for row in rows])
        _require(gap <= tolerance, f"Step {step} loss difference {gap} exceeds tolerance {tolerance}")
        gaps["trajectory"] = max(gaps["trajectory"], gap)
    for field, gap in gaps.items():
        _require(gap <= tolerance, f"{field} difference {gap} exceeds tolerance {tolerance}")

    best = min(("single_a", "single_b"), key=lambda label: reports[label]["wall_seconds"])
    baseline = reports[best]["wall_seconds"]
    delta = pair["wall_seconds"] - baseline
    percent = 100 * (delta / baseline)
    _require(math.isfinite(percent), "Unrepresentable relative wall time")
    metrics = ("wall_seconds", "training_seconds", "validation_before", "validation_loss")
    runs = {label: dict(devices=r["contract"]["devices"], **{k: r[k] for k in metrics})
            for label, r in reports.items()}
    return dict(mode=pair["contract"]["mode"], physical_hosts_checked=pair["physical_hosts_checked"],
                contract=reference, valid_tokens=pair["valid_tokens"], validation_tokens=pair["validation_tokens"],
                tolerance=tolerance, max_abs_difference=gaps, runs=runs, fastest_single=best,
                pair_minus_fastest_single_seconds=delta, pair_minus_fastest_single_percent=percent,
                comparison="Rank 0 wall time. Positive means the pair took longer. One observation per run.",
                time_scope=pair["time_scope"])


def _unique(items):
    mapping = dict(items)
    _require(len(mapping) == len(items), "Duplicate JSON key")
    return mapping


def _finite(text):
    value = float(text)
    _require(math.isfinite(value), "Non-finite JSON number")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--single-a", type=Path, required=True)
    parser.add_argument("--single-b", type=Path, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=2.e-4, help="Maximum absolute loss difference")
    parser.add_argument("--output", type=Path, help="Optional fresh JSON file")
    args = parser.parse_args(argv)
    try:
        paths = (args.single_a, args.single_b, args.pair)
        _require(not any(a.samefile(b) for a, b in combinations(paths, 2)), "Supply three distinct reports")
        reports = [json.loads(p.read_bytes(), object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
                   for p in paths]
        result = compare(*reports, tolerance=args.tolerance)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as dest:
                dest.write(output + "\n")
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
