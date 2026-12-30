"""Audit paired Qwen wall times offline using the original reports.

  python benchmarks/summarize_qwen_trials.py --manifest trials.json --output summary.json

Each entry in the JSON "trials" array declares a seed, an "order" permutation
of single_a, single_b and pair, and a relative report path for each of those
three labels. Reverse the order on alternate trials. Singles match pair ranks
0 and 1. Missing and failed trials remain in the output and block acceptance.
"""

import argparse
import json
from math import comb, isclose
from pathlib import Path
from statistics import median
import sys

if __package__:
    from .compare_qwen_cluster import _finite, _unique, compare
    from .qwen_cluster import _digest
    from .report import write_json_atomic
else:
    from compare_qwen_cluster import _finite, _unique, compare
    from qwen_cluster import _digest
    from report import write_json_atomic


LABELS = ("single_a", "single_b", "pair")
TOLERANCE = 2.e-4
MAX_GAP_PERCENT = -10.
MIN_TRIALS = 6


def _load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def _median_interval(gaps):
    """Narrowest central sign-test interval covering the median at least 95%."""
    values = sorted(gaps)
    n = len(values)
    # A bound at order statistic k (one-based) misses a continuous median
    # with probability sum(C(n, i), i < k) / 2**n in each tail.
    tail = 0
    interval = None
    for i in range(n // 2):
        tail += comb(n, i)
        if 40 * tail > 2**n:
            break
        interval = dict(lower_percent=values[i], upper_percent=values[-1 - i],
                        minimum_coverage=1 - 2 * tail / 2**n)
    return interval


def _scenario(result, pair):
    # The seed determines the initial adapter. compare() checks both within a trial.
    return dict(contract={k: v for k, v in result["contract"].items() if k not in ("seed", "initial_adapter_sha256")},
                mode=result["mode"], time_scope=result["time_scope"], byte_scope=pair["byte_scope"],
                valid_tokens=result["valid_tokens"], validation_tokens=result["validation_tokens"],
                step_tokens_sha256=_digest([r["valid_tokens"] for r in pair["history"]]),
                workers=[{k: w[k] for k in ("device", "host_sha256", "torch", "microbatch_size", "cpu_threads")}
                         for w in pair["workers"]])


def _reports(folder, row, seen_files):
    reports = {}
    for label, name in row["files"].items():
        try:
            if not isinstance(name, str) or not name.strip() or Path(name).is_absolute():
                raise ValueError("Expected a relative report path")
            path = folder / name
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen_files:
                raise ValueError(f"Report already used by {seen_files[identity]}")
            seen_files[identity] = f"trial {row['trial']} {label}"
            reports[label] = _load(path)
        except (OSError, ValueError, OverflowError) as exc:
            row["errors"].append(f"{label} report failed ({exc})")
    return reports


def summarize(manifest):
    manifest = Path(manifest)
    data = _load(manifest)
    if not isinstance(data, dict) or not isinstance(data.get("trials"), list) or not data["trials"]:
        raise ValueError("Expected a nonempty trials array")
    trials, seen_seeds, seen_files = [], set(), {}
    first_order = scenario = None
    for i, entry in enumerate(data["trials"]):
        row = dict(trial=i + 1, errors=[])
        trials.append(row)
        errors = row["errors"]
        if not isinstance(entry, dict):
            errors.append("Expected a trial object")
            continue
        seed, order = entry.get("seed"), entry.get("order")
        row.update(seed=seed, order=order, files={label: entry.get(label) for label in LABELS})
        if entry.get("error") or entry.get("errors"):
            errors.append(f"Declared failure ({entry.get('error') or entry['errors']})")
        if type(seed) is not int or not 0 <= seed < 2**64:
            errors.append("Invalid seed")
        elif seed in seen_seeds:
            errors.append("Duplicate seed")
        else:
            seen_seeds.add(seed)
        if not isinstance(order, list) or len(order) != 3 or not all(label in order for label in LABELS):
            errors.append("Invalid order")
        else:
            forward = order[::-1] if i % 2 else order
            if first_order is None:
                first_order = forward
            elif forward != first_order:
                errors.append("Declared order must reverse on alternate trials")

        reports = _reports(manifest.parent, row, seen_files)
        if len(reports) != len(LABELS):
            continue
        try:
            # Collect all three loss discrepancies even on a quality failure.
            # Apply the fixed acceptance tolerance below before including any timing.
            result = compare(**reports, tolerance=sys.float_info.max)
        except (ValueError, OverflowError) as exc:
            errors.append(str(exc))
            continue
        row.update(mode=result["mode"], runs=result["runs"], fastest_single=result["fastest_single"],
                   gap_seconds=result["pair_minus_fastest_single_seconds"],
                   gap_percent=result["pair_minus_fastest_single_percent"],
                   max_abs_difference=result["max_abs_difference"])
        if seed != result["contract"]["seed"]:
            errors.append("Manifest seed differs from reports")
        for key, gap in row["max_abs_difference"].items():
            if gap > TOLERANCE:
                errors.append(f"{key} difference {gap} exceeds tolerance {TOLERANCE}")
        settings = _scenario(result, reports["pair"])
        if scenario is None and not errors:
            scenario = settings
        if scenario is not None:
            for key, value in settings.items():
                if value != scenario[key]:
                    errors.append(f"Scenario mismatch in {key}")

    valid = [row for row in trials if not row["errors"]]
    gaps = [row["gap_percent"] for row in valid]
    middle = median(gaps) if gaps else None
    reasons = []
    if len(valid) != len(trials):
        reasons.append("One or more declared trials failed")
    if len(valid) < MIN_TRIALS:
        reasons.append("At least six complete alternating trials are required")
    if scenario is None or scenario["mode"] != "physical":
        reasons.append("Physical two-host evidence is required")
    measured = [r["max_abs_difference"] for r in trials if "max_abs_difference" in r]
    return dict(trial_count=len(trials), valid_count=len(valid), failure_count=len(trials) - len(valid),
                scenario=scenario, trials=trials, tolerance=TOLERANCE,
                max_abs_difference={k: max(d[k] for d in measured) for k in measured[0]} if measured else None,
                median_gap_percent=middle, worst_gap_percent=max(gaps, default=None),
                median_gap_interval=_median_interval(gaps), threshold_percent=MAX_GAP_PERCENT,
                eligible=not reasons, ineligible_reasons=reasons,
                passed=not reasons and (middle <= MAX_GAP_PERCENT or
                                        isclose(middle, MAX_GAP_PERCENT, abs_tol=1.e-12, rel_tol=0)),
                comparison="Rank 0 wall time. Gap is (pair - fastest single) / fastest single per seed. "
                           "Negative means faster. Passing requires at least 10% median time saved.",
                scope="Timing statistics use only error-free trials matching the first valid scenario. "
                      "Loss maxima include all measurable trials. Order is declared in the manifest. "
                      "Physical checks rely on distinct OS hostnames. Results apply to this workload only.",
                uncertainty="Exact two-sided sign interval for the median paired gap, assuming independent trials "
                            "with a common median. Null below six valid trials. The gate uses the observed median.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional fresh JSON file")
    args = parser.parse_args(argv)
    try:
        result = summarize(args.manifest)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(args.output, result, overwrite=False, trailing_newline=True, indent=2)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
