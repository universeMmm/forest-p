"""Offline quality gate for two single-device Qwen launches of the same seed."""

from benchmarks.audit_qwen_jobs import _launch_window, _quality, _record_failures
from benchmarks.compare_qwen_cluster import _validate


def _single(label, row, errors):
    if not isinstance(row, dict):
        errors.append(f"{label} expected a launch record")
        return None
    report = row.get("report")
    contract = report.get("contract") if isinstance(report, dict) else None
    contract = contract if isinstance(contract, dict) else {}
    role = "cpu" if contract.get("devices") == ["cpu"] else "accelerator"
    # Launch clocks and report basenames are local to each trial directory.
    _launch_window(label, row, contract.get("seed"), role, errors, set())
    if not isinstance(report, dict):
        return None
    _record_failures(report, label, errors)
    try:
        # Checks single-rank receipts, updated adapter, unchanged frozen base,
        # step allocations, trajectory hash and the internal wall clock.
        settings = _validate(report, pair=False)
        worker = report["workers"][0]
        if worker["trainer_init_seconds"] + report["training_seconds"] > report["wall_seconds"]:
            errors.append(f"{label} trainer initialization and training exceed wall time")
        return settings
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        errors.append(f"{label} invalid Qwen report ({exc})")
        return None


def compare_runs(reference, current):
    """Compare two launch rows, each with its embedded qwen_cluster report.

    Both runs must be eligible and comparable before reporting absolute loss
    differences. The device and final adapter digest may vary across runs.
    """
    errors = []
    result = dict(quality_ok=False, errors=errors, max_abs_difference=None, validation_loss_difference=None)
    left = _single("Reference", reference, errors)
    right = _single("Current", current, errors)
    if errors:
        return result

    if left != right:
        fields = sorted(str(k) for k in left.keys() | right.keys()
                        if k not in left or k not in right or left[k] != right[k])
        errors.append(f"Training contract mismatch in {fields}")
    a, b = reference["report"], current["report"]
    for field in ("time_scope", "byte_scope", "valid_tokens", "validation_tokens"):
        if a[field] != b[field]:
            errors.append(f"{field} mismatch")
    for field in ("host_sha256", "torch", "cpu_threads", "microbatch_size"):
        if a["workers"][0][field] != b["workers"][0][field]:
            errors.append(f"Worker {field} mismatch")
    if errors:
        return result
    for step, (one, two) in enumerate(zip(a["history"], b["history"], strict=True), 1):
        if one["valid_tokens"] != two["valid_tokens"]:
            errors.append(f"Step {step} valid_tokens mismatch")
            return result

    _quality(left["seed"], {"reference": a}, result, repeat=b)
    result.update(quality_ok=not errors, max_abs_difference=float(result["max_abs_difference"]),
                  validation_loss_difference=float(abs(a["validation_loss"] - b["validation_loss"])))
    return result
