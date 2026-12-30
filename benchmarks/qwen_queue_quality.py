"""Offline quality checks for every execution of a two-Mac Qwen seed."""

from benchmarks.check_qwen_macs import _frames
from benchmarks.compare_qwen_cluster import _integer, _require, _validate
from benchmarks.summarize_qwen_trials import LABELS, TOLERANCE


# Published Qwen2.5-0.5B / Tiny Shakespeare inputs in qwen-macs-dev50.json.
# The adapter initialization depends on the seed. Everything below is fixed.
_RECIPE = dict(
    config_sha256="6026a03cb42253ddc61c2deb10c96cbe6e4f945e3ace473ae5aa7bbb1f298e2e",
    train_sha256="b9f827dcebac48103fbaed99af0773e408155769dfb12be1e6dffd6bad5eb5e3",
    validation_sha256="3c56b3856e3d809d74bb03d2be08e1ae9fe19fae7f1b28a68f4ae76de54a5657",
    frozen_sha256="0be773f4aa0cf165f804851f41c0444a1f7bdbe849c6cff75121c54e85c2db2d",
    steps=32, max_length=64, batch_size=2, lr=1.e-4, trainable_parameters=540672,
    peft="0.18.1", transformers="4.57.6",
)
_TOKENS = [77, 113, 65, 106, 61, 110, 66, 112, 73, 111, 66, 113, 74, 116, 82, 110,
           71, 110, 66, 116, 69, 106, 63, 116, 70, 113, 87, 126, 75, 117, 92, 126]


def validate_run(report, label, seed):
    """Validate a fresh receipt in isolation and return its device-independent contract."""
    _require(label in LABELS, "Unknown Qwen placement")
    _integer(seed, "seed", 0)
    pair = label == "pair"
    try:
        contract = _validate(report, pair=pair)
        _require(contract["seed"] == seed, "Wrong seed")
        for k, expected in _RECIPE.items():
            _require(contract[k] == expected, f"Unexpected {k}")
        _require(report["contract"]["mode"] == ("physical" if pair else "single")
                 and report.get("ssh_tunnel", False) is pair, "Wrong mode or SSH tunnel")
        _require(report["valid_tokens"] == 2978 and report["validation_tokens"] == 375
                 and [row["valid_tokens"] for row in report["history"]] == _TOKENS, "Wrong token counts")
        _require(report["validation_loss"] < report["validation_before"], "Validation loss did not fall")
        for worker in report["workers"]:
            _require(worker["device"] == "mps" and worker["torch"] == "2.15.0"
                     and worker["microbatch_size"] == 1 and worker["cpu_threads"] == 4
                     and worker["resumed_from_step"] == 0, "Unexpected worker settings")
        _frames(report, label)
        return contract
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {label} receipt ({exc})") from exc


def compare_seed(runs):
    """Compare both singles, the joint control and all other runs of the seed."""
    reports, hosts = [], {}
    try:
        for label, report in runs:
            if not reports:
                seed = report["contract"]["seed"]
            contract = validate_run(report, label, seed)
            if not reports:
                reference = contract
            _require(contract == reference, "Seed or training contract changed")
            for k in ("time_scope", "byte_scope"):
                if reports:
                    _require(report[k] == reports[0][k], f"Inconsistent {k}")
            identity = tuple(w["host_sha256"] for w in report["workers"])
            _require(identity == hosts.setdefault(label, identity), f"Changed {label} host")
            reports.append(report)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed Qwen run list") from exc
    _require(hosts.keys() == set(LABELS), "Missing single or pair control")
    _require(hosts["pair"] == hosts["single_a"] + hosts["single_b"], "Wrong host for single baseline")

    # Compare extrema over every repeat. Checking each against the controls
    # alone could miss two repeats on opposite sides of the tolerance.
    def spread(values):
        return max(values) - min(values)

    gaps = {k: spread([r[k] for r in reports]) for k in ("validation_before", "validation_loss")}
    gaps["trajectory"] = max(spread([row["loss"] for row in step])
                             for step in zip(*(r["history"] for r in reports), strict=True))
    for k, gap in gaps.items():
        _require(gap <= TOLERANCE, f"{k} spread {gap} exceeds {TOLERANCE}")
    return gaps
