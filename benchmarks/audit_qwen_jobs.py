"""Check one ten-launch run_qwen_jobs case offline before using its timings."""

from itertools import product
import re
import sys

from benchmarks.compare_qwen_cluster import compare
from benchmarks.run_qwen_jobs import PLACEMENTS
from benchmarks.summarize_qwen_trials import TOLERANCE, _scenario


def _time(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def _record_failures(item, label, errors):
    for field in ("error", "errors"):
        if item.get(field):
            errors.append(f"{label} reported failure ({item[field]})")


def _launch_window(label, run, seed, device, errors, files, wall=sys.float_info.max):
    if type(run.get("seed")) is not int or run["seed"] != seed:
        errors.append(f"{label} seed mismatch")
    if run.get("device") != device:
        errors.append(f"{label} device mismatch")
    if type(run.get("status")) is not int or run["status"] != 0:
        errors.append(f"{label} failed with status {run.get('status')}")
    _record_failures(run, label, errors)
    if "file" in run:
        path = run["file"]
        if not isinstance(path, str) or not path.strip() or path in files:
            errors.append(f"{label} invalid or reused report file")
        else:
            files.add(path)
    report = run.get("report")
    if not isinstance(report, dict):
        errors.append(f"{label} missing Qwen report")
    start, end = run.get("start_s"), run.get("end_s")
    if not (_time(start) and _time(end) and start < end and _time(wall) and end <= wall):
        errors.append(f"{label} invalid start_s or end_s outside strategy wall")
        return None
    if isinstance(report, dict):
        seconds = report.get("wall_seconds")
        if not _time(seconds) or not 0 < seconds <= end - start + 1.e-9:
            errors.append(f"{label} report wall_seconds outside process window")
    return start, end


def _placement(name, entry, seeds, reports, result, files):
    errors = result["errors"]
    if not isinstance(entry, dict):
        errors.append(f"{name} missing strategy")
        return
    _record_failures(entry, name, errors)
    wall, runs = entry.get("wall_s"), entry.get("runs")
    if _time(wall) and wall > 0:
        result["wall_s"][name] = wall
    else:
        errors.append(f"{name} invalid wall_s")
    if not isinstance(runs, list) or len(runs) != 2:
        errors.append(f"{name} expected two runs in seed order")
        return

    windows = []
    for i, run in enumerate(runs):
        label = f"{name} job {i}"
        if not isinstance(run, dict):
            errors.append(f"{label} missing run")
            continue
        window = _launch_window(label, run, seeds[i], PLACEMENTS[name][i], errors, files, wall)
        if window is not None:
            windows.append(window)
        if isinstance(run.get("report"), dict):
            reports[i][name] = run["report"]

    if len(windows) == 2:
        (a, b), (c, d) = windows
        overlap = max(0., min(b, d) - max(a, c))
        result["overlap_s"][name] = overlap
        if name in ("split", "reverse"):
            if not overlap:
                errors.append(f"{name} concurrent processes did not overlap")
        elif b > c:
            errors.append(f"{name} serial launches overlap or are out of seed order")


def _quality(seed, reports, result, *, repeat=None):
    """Compare all runs pairwise, or compare a fresh repeat to each existing run."""
    rows = list(reports.values())
    if repeat is not None:
        rows.append(repeat)

    def gap(values):
        if repeat is not None:
            return max(abs(value - values[-1]) for value in values[:-1])
        return max(values) - min(values)

    gaps = {field: gap([row[field] for row in rows]) for field in ("validation_before", "validation_loss")}
    steps = [gap([step["loss"] for step in group]) for group in zip(*(r["history"] for r in rows), strict=True)]
    gaps["trajectory"] = max(steps)
    worst_step = steps.index(gaps["trajectory"]) + 1
    if repeat is None:
        result["differences"].append(dict(seed=seed, strategies=list(reports), worst_step=worst_step, **gaps))
    result["max_abs_difference"] = max(result["max_abs_difference"] or 0., *gaps.values())
    for field, difference in gaps.items():
        if difference > TOLERANCE:
            where = f"trajectory step {worst_step}" if field == "trajectory" else field
            result["errors"].append(f"Seed {seed} {where} difference {difference} exceeds {TOLERANCE}")


def check_repeat(case, index, run):
    """Verify a new launch against all five reports for one previously audited seed."""
    errors = []
    result = dict(quality_ok=False, errors=errors, max_abs_difference=None)
    if type(index) is not int or index not in (0, 1):
        errors.append("Expected seed index 0 or 1")
        return result
    if not isinstance(run, dict) or run.get("device") not in ("accelerator", "cpu", "joint"):
        errors.append("Expected repeat on accelerator, cpu or joint")
        return result
    try:
        seed, device = case["seeds"][index], run["device"]
        _launch_window("Repeat", run, seed, device, errors, set())
        report = run.get("report")
        if not isinstance(report, dict):
            return result
        refs = {name: case["strategies"][name]["runs"][index]["report"] for name in PLACEMENTS}
        # Substitute the repeat in the corresponding serial measurement.
        # compare verifies each rank's host, build, device and data contract.
        trio = dict(refs)
        trio[device] = report
        comparison = compare(trio["accelerator"], trio["cpu"], trio["joint"], tolerance=sys.float_info.max)
        if (comparison["contract"]["seed"] != seed or comparison["mode"] != "local-pair"
                or report["contract"] != refs[device]["contract"]):
            errors.append("Repeat training contract mismatch")
            return result
        _quality(seed, refs, result, repeat=report)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        errors.append(f"Invalid repeat evidence ({exc})")
    result["quality_ok"] = not errors
    return result


def _seed(i, seed, reports, accelerator, result):
    errors = result["errors"]
    if "joint" not in reports:
        return
    pair = reports["joint"]
    verified = {}
    # Each serial or concurrent single must match the corresponding local
    # worker. All successful comparisons share the same reference pair.
    singles = [[name for name in reports if PLACEMENTS[name][i] == device] for device in ("accelerator", "cpu")]
    for a, b in product(*singles):
        try:
            # Keep out-of-tolerance measurements for diagnosis. _quality applies
            # the fixed tolerance to the full range, including both repeats.
            comparison = compare(reports[a], reports[b], pair, tolerance=sys.float_info.max)
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            errors.append(f"Seed {seed} {a}/{b}/joint ({exc})")
            continue
        if not verified:
            if comparison["contract"]["seed"] != seed:
                errors.append(f"Seed {seed} differs from Qwen reports")
            if comparison["mode"] != "local-pair" or pair["contract"]["devices"] != [accelerator, "cpu"]:
                errors.append(f"Seed {seed} expected local-pair on {accelerator} and cpu")
            if len({worker["torch"] for worker in pair["workers"]}) != 1:
                errors.append(f"Seed {seed} inconsistent local torch versions")
            settings = _scenario(comparison, pair)
            if result["scenario"] is None:
                result["scenario"] = settings
            else:
                for field, value in settings.items():
                    if result["scenario"][field] != value:
                        errors.append(f"Seed {seed} scenario mismatch in {field}")
        verified.update({a: reports[a], b: reports[b], "joint": pair})
    if verified:
        _quality(seed, verified, result)
    if len(verified) != len(PLACEMENTS):
        errors.append(f"Seed {seed} incomplete comparisons")


def audit(case, accelerator):
    """Return timings and errors. Only valid cases can supply scheduling evidence.

    Wall and overlap times use the parent process clock. Overlap measures the
    launched processes, including setup and exit. It cannot establish overlap
    of device kernels. Differences cover all mutually comparable reports.
    """
    errors = []
    result = dict(valid=False, errors=errors, fastest=None, wall_s={}, overlap_s={}, scenario=None,
                  differences=[], max_abs_difference=None, tolerance=TOLERANCE)
    if not isinstance(case, dict):
        errors.append("Expected a case object")
        return result
    _record_failures(case, "Case", errors)
    if not isinstance(accelerator, str) or not re.fullmatch(r"mps|cuda:(?:0|[1-9][0-9]*)", accelerator):
        errors.append("Expected mps or cuda:N accelerator")
    order, strategies, seeds = case.get("order"), case.get("strategies"), case.get("seeds")
    if not isinstance(order, list) or len(order) != len(PLACEMENTS) or not all(k in order for k in PLACEMENTS):
        errors.append("Expected a permutation of all five strategies in order")
    if not isinstance(strategies, dict) or strategies.keys() != PLACEMENTS.keys():
        errors.append("Expected all five strategies exactly once")
    if (not isinstance(seeds, list) or len(seeds) != 2
            or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds) or seeds[0] == seeds[1]):
        errors.append("Expected two distinct unsigned 64-bit seeds")
        return result
    if not isinstance(strategies, dict):
        return result
    reports = [{}, {}]
    files = set()
    for name in PLACEMENTS:
        _placement(name, strategies.get(name), seeds, reports, result, files)
    for i, seed in enumerate(seeds):
        _seed(i, seed, reports[i], accelerator, result)
    if not errors:
        result.update(valid=True, fastest=min(PLACEMENTS, key=result["wall_s"].__getitem__))
    return result
