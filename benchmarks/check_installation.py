"""Check this interpreter's forest-p installation and replay bundled evidence offline.

Run from the extracted source bundle with the wheel already installed. No
training, network access, device probing or optional imports are needed.
"""

import argparse
from contextlib import contextmanager
from importlib import import_module, metadata, util
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_wheel import ENTRY_POINTS, PREPARE_MODULE, ROOT, _release, check_wheel
from benchmarks.summarize_qwen_trials import _load


REPORTS = {
    "qwen-m5.json": "check_qwen_results",
    "history-m5.json": "check_qwen_history",
    "profiles-m5.json": "check_profile_reuse",
    "cpu-load-m5.json": "check_cpu_load",
    "cpu-switch-m5.json": "check_cpu_switch",
    "calibration-agreement-m5.json": "check_calibration_agreement",
    "load-agreement-m5.json": "check_load_agreement",
    "probe-budget-m5.json": "check_probe_budget",
    "probe-history-m5.json": "check_probe_history",
    "step-cycle-m5.json": "check_step_cycle",
    "probe-boundary-m5.json": "check_probe_boundary",
    "launch-cost-m5.json": "check_launch_cost",
    "probe-windows-m5.json": "check_probe_windows",
    "probe-payback-m5.json": "check_probe_payback",
    "history-shift-m5.json": "check_history_shift",
    "expected-steps-m5.json": "check_expected_steps",
    "training-shift-m5.json": "check_training_shift",
    "preview-m5.json": "check_preview",
    "repeat-training-m5.json": "check_repeat_training",
    "robust-probe-m5.json": "check_robust_probe",
    "direct-reuse-m5.json": "check_direct_reuse",
    "direct-short-m5.json": "check_direct_short",
    "prior-reuse-m5.json": "check_prior_reuse",
    "explained-selection-m5.json": "check_explained_selection",
    "qwen-load-m5.json": "check_qwen_load",
    "qwen-profiles-m5.json": "check_qwen_profiles",
    "qwen-queue-m5.json": "check_qwen_queue",
    "qwen-boundaries-m5.json": "check_qwen_boundaries",
    "qwen-fallbacks-m5.json": "check_qwen_fallbacks",
    "qwen-series-m5.json": "check_qwen_series",
    "qwen-series-pilot-m5.json": "check_qwen_series",
    "qwen-scheduling-m5.json": "check_qwen_scheduling",
    "qwen-scheduling-limit-m5.json": "check_qwen_scheduling",
    "qwen-scheduling-matched-m5.json": "check_qwen_scheduling",
    "cpu-recheck-m5.json": "probe_cpu_recheck",
    "qwen-recency-m5.json": "check_qwen_recency",
    "qwen-payback-m5.json": "check_qwen_payback",
    "qwen-reuse-m5.json": "check_qwen_reuse",
    "confirmation-m5.json": "check_confirmation",
    "confirmation-recovery-m5.json": "check_confirmation_recovery",
}


def _installed(source):
    try:
        dist = metadata.distribution("forest-p")
    except metadata.PackageNotFoundError as exc:
        raise ValueError(f"forest-p is not installed for {sys.executable}. Install the matching wheel.") from exc
    name = dist.metadata.get("Name", "")
    if not dist.version or name.lower().replace("_", "-") != "forest-p":
        raise ValueError("Invalid forest-p installation metadata")
    spec = util.find_spec("forest_p")
    if spec is None or not spec.origin:
        raise ValueError("Python cannot resolve the installed forest_p package. Reinstall the wheel.")
    origin = Path(spec.origin).resolve()
    expected = Path(dist.locate_file("forest_p/__init__.py")).resolve()
    if origin.parent == source.resolve() or origin != expected or not spec.submodule_search_locations:
        raise ValueError(f"Source checkout or another package shadows the installed wheel at {expected}. "
                         f"Python resolves {origin}. Check PYTHONPATH and editable installations.")
    loaded = sys.modules.get("forest_p")
    if loaded is not None and Path(loaded.__file__).resolve() != expected:
        raise ValueError(f"Loaded forest_p at {loaded.__file__} differs from the installed wheel at {expected}")
    base = _release()
    if dist.version.partition("+")[0] != base:
        raise ValueError(f"Installed forest-p {dist.version} differs from source {base}. Install a matching wheel.")
    return dist, origin, base


def _same_files(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} mismatch. Missing {sorted(expected - actual)}. "
                         f"Unexpected {sorted(actual - expected)}. Reinstall the matching wheel.")


def _modules(source, installed, dist):
    expected = {p.relative_to(source).as_posix(): p for p in source.rglob("*.py")}
    if "__init__.py" not in expected:
        raise ValueError(f"Missing forest-p sources in {source}")
    if "__main__.py" not in expected:
        raise ValueError("Missing forest-p CLI source")
    found = {p.relative_to(installed).as_posix() for p in installed.rglob("*.py")}
    _same_files(found, set(expected), "Installed Python module set")
    declared = {p.as_posix().removeprefix("forest_p/") for p in dist.files or ()
                if p.as_posix().startswith("forest_p/") and p.suffix == ".py"}
    _same_files(declared, set(expected), "Installed distribution file list")
    for name, path in expected.items():
        if (installed / name).read_bytes() != path.read_bytes():
            raise ValueError(f"Stale installed module forest_p/{name} at version {dist.version}. "
                             "Reinstall the matching wheel even if the version is unchanged.")
    launcher = PREPARE_MODULE + ".py"
    script = source.parent / launcher
    if not script.is_file() or "prepare_imports.py" not in expected:
        raise ValueError("Missing preparation launcher or script source")
    if launcher not in {p.as_posix() for p in dist.files or ()}:
        raise ValueError("Installed distribution file list lacks the preparation launcher")
    spec = util.find_spec(PREPARE_MODULE)
    path = installed.parent / launcher
    if (not path.is_file() or spec is None or not spec.origin or spec.submodule_search_locations is not None
            or Path(spec.origin).resolve() != path.resolve() or path.resolve() == script.resolve()):
        raise ValueError("Preparation launcher is missing or shadowed. Check PYTHONPATH and reinstall the wheel.")
    if path.read_bytes() != script.read_bytes():
        raise ValueError("Stale installed preparation launcher")
    if sorted((e.group, e.name, e.value) for e in dist.entry_points) != sorted(ENTRY_POINTS):
        raise ValueError("Unexpected installed entry points")
    return len(expected) + 1


def _wheel(path, source, installed, version):
    info = check_wheel(path, source=source)
    if info["version"] != version:
        raise ValueError(f"Wheel version {info['version']} differs from installed version {version}")
    # pip creates bytecode caches during installation. Everything else under
    # forest_p, including extensions and CUDA build metadata, is wheel payload.
    payload = {"forest_p/" + p.relative_to(installed).as_posix(): p for p in installed.rglob("*")
               if p.is_file() and not (p.suffix == ".pyc" and p.parent.name == "__pycache__")}
    with ZipFile(path) as archive:
        names = {n for n in archive.namelist() if n.startswith("forest_p/") and not n.endswith("/")}
        _same_files(set(payload), names, "Installed wheel payload")
        for name, file in payload.items():
            if not name.endswith(".py") and file.read_bytes() != archive.read(name):
                raise ValueError(f"Installed payload differs from wheel for {name}")
    return info


def _optional():
    versions = {}
    for name in ("torch", "numpy", "transformers", "peft", "safetensors", "psutil"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    version = versions["psutil"]
    status = "missing"
    if version:
        match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*(?:\.post\d+)?(?:\+[\w.]+)?", version)
        status = "unverified_version"
        if match:
            status = "installed" if tuple(map(int, match.groups())) >= (5, 9) else "too_old"
    return versions, dict(requirement="psutil>=5.9", dependency=status, runtime_support="not_tested")


@contextmanager
def _offline_package(origin):
    # Importing forest_p normally performs startup detection and may load
    # PyTorch. Give offline policy imports the verified path without executing
    # __init__.py. Never replace an already imported package in a caller.
    if "forest_p" in sys.modules:
        yield
        return
    before = set(sys.modules)
    spec = util.spec_from_file_location("forest_p", origin)
    sys.modules["forest_p"] = util.module_from_spec(spec)
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            if name == "forest_p" or name.startswith(("forest_p.", "benchmarks.")):
                del sys.modules[name]


def _samples(check, result):
    if check == "check_explained_selection":
        groups = result.get("comparisons", [])
        if (result.get("complete") is not True or result.get("protocol") != "explained-selection-v1"
                or result.get("training_runs") != 22 or result.get("comparison_groups") != 4
                or result.get("previews") != 0 or len(groups) != 4
                or any(c.get("steps") != 256 or set(c.get("matched", ())) != {"fresh", "profiles"} for c in groups)
                or result.get("errors", {}).get("scored_runs") != 6 + result.get("reused", -10)):
            raise ValueError("Incomplete explained selection study")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_prior_reuse":
        if (result.get("complete") is not True or result.get("trainer_version") != "0.5.0.dev32"
                or result.get("training_runs") != 4 or result.get("reused") != 2
                or result.get("comparison_groups") != 2 or len(result.get("comparisons", ())) != 2):
            raise ValueError("Incomplete earlier version reuse comparison")
        return dict(samples=result["training_runs"], unit="training runs")
    if check in ("check_direct_reuse", "check_direct_short"):
        short = check == "check_direct_short"
        rows = result.get("comparisons", [])
        if (result.get("complete") is not True or result.get("training_runs") != 12
                or result.get("comparison_groups") != 2 or result.get("previews") != 2
                or result.get("protocol") != ("direct-short-v1" if short else "direct-reuse-v1")
                or len(rows) != 2 or any(c.get("steps") != (128 if short else 512) for c in rows)
                or set(result.get("accounting", {}).get("total_s", ())) !=
                {"pinned", "paired", "zero", "fresh", "profiles"}):
            raise ValueError("Incomplete direct reuse comparison")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_robust_probe":
        groups = result.get("workloads", {})
        if (result.get("complete") is not True or result.get("training_runs") != 24
                or result.get("comparison_groups") != 4 or set(groups) != {"tiny", "wide"}
                or any(len(item.get("comparisons", ())) != 2 or
                       set(item.get("accounting", {}).get("against_zero", ())) != {"optimistic", "robust"}
                       for item in groups.values())):
            raise ValueError("Incomplete robust probe comparison")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_repeat_training":
        accounting = result.get("accounting", {})
        if (result.get("complete") is not True or result.get("training_runs") != 20
                or result.get("comparison_groups") != 4 or len(result.get("comparisons", ())) != 4
                or set(accounting.get("total_seconds", ())) != {"single", "joint", "zero", "eligible", "optimistic"}
                or set(accounting.get("against_zero", ())) != {"eligible", "optimistic"}
                or any(len(item.get("trajectory", ())) != 4 for item in accounting["against_zero"].values())):
            raise ValueError("Incomplete repeated training")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_preview":
        if (result.get("complete") is not True or result.get("training_runs") != 16
                or result.get("previews") != 16 or result.get("comparison_groups") != 2
                or result.get("matched_launches") != 12 or len(result.get("comparisons", ())) != 2
                or set(result.get("gap_percent", ())) != {"zero", "cold", "two", "two_median", "two_eligible"}):
            raise ValueError("Incomplete device previews")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_training_shift":
        if (result.get("complete") is not True or result.get("training_runs") != 16
                or result.get("competition_runs") != 8 or result.get("all_targets_reached") is not True
                or set(result.get("groups", ())) != {"control", "shift"} or len(result.get("pairs", ())) != 8
                or any(set(result.get(metric, ())) != {"single", "joint", "zero", "cold"}
                       for metric in ("end_to_end", "time_to_target"))):
            raise ValueError("Incomplete training shift comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_expected_steps":
        methods = {"single", "joint", "zero", "cold", "forecast"}
        if (result.get("complete") is not True or result.get("training_runs") != 23
                or result.get("prior_runs") != 3 or result.get("held_out_runs") != 20
                or result.get("all_targets_reached") is not True
                or [c["group"] for c in result.get("cases", ())] != ["short", "short", "long", "long"]
                or any(set(result.get(metric, {}).get("methods", ())) != methods
                       for metric in ("end_to_end", "time_to_target"))):
            raise ValueError("Incomplete expected-step or quality comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_history_shift":
        if (result.get("complete") is not True or result.get("training_runs") != 57
                or result.get("calibration_runs") != 3 or result.get("target_runs") != 54
                or result.get("competition_runs") != 18 or len(result.get("admission", ())) != 6
                or any(set(result.get(metric, {}).get("phases", ())) != {"before", "competition", "after"}
                       for metric in ("end_to_end", "time_to_target"))):
            raise ValueError("Incomplete history, load or time-to-target comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_probe_payback":
        required = {"cold", "one", "two", "one_median", "two_median", "zero", "cache",
                    "joint", "cpu", "single", "torch"}
        if (result.get("complete") is not True or result.get("training_runs") != 50
                or result.get("calibration_runs") != 6 or result.get("all_targets_reached") is not True
                or len(result.get("fixed", ())) != 2 or len(result.get("targets", ())) != 2
                or required != set(result.get("fixed_summary", {}))
                or required != set(result.get("target_summary", {}))):
            raise ValueError("Incomplete fixed-length or validation-target comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_probe_windows":
        required = {"baseline", "primary", "extended", "window", "zero", "joint", "static"}
        if (result.get("complete") is not True or result.get("training_runs") != 46
                or len(result.get("short", ())) != 2 or len(result.get("long", ())) != 2
                or not required.issubset(result.get("short_summary", {}))
                or not (required | {"cache_baseline", "cache_primary", "cache_window"}).issubset(
                    result.get("long_summary", {}))):
            raise ValueError("Missing window timings or matched cache comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_launch_cost":
        if (result.get("complete") is not True or result.get("training_runs") != 28
                or len(result.get("short", ())) != 2 or len(result.get("long", ())) != 2
                or len(result.get("step_diagnostics", ())) != 4
                or set(result.get("preparation", {})) != {"legacy", "light", "console"}):
            raise ValueError("Missing preparation, launch phases or long training comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_probe_boundary":
        if (result.get("complete") is not True or result.get("training_runs") != 28
                or set(result.get("command_costs", {})) != {"module", "script"}):
            raise ValueError("Missing startup or forecast comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_step_cycle":
        if result.get("complete") is not True or result.get("training_runs") != 18:
            raise ValueError("Missing variable-length calibrations or comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_probe_history":
        if result.get("complete") is not True or result.get("training_runs") != 30:
            raise ValueError("Missing calibration or held-out history comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_probe_budget":
        if result.get("complete") is not True or result.get("training_runs") != 16:
            raise ValueError("Missing fixed or budgeted comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_load_agreement":
        count = result.get("calibration_attempts")
        if (result.get("complete") is not True or type(count) is not int or not 2 <= count <= 4
                or result.get("training_runs") != count + 8):
            raise ValueError("Missing guarded calibrations or held-out comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_calibration_agreement":
        if result.get("complete") is not True or result.get("training_runs") != 22:
            raise ValueError("Missing the primary or earlier-cache comparisons")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "check_cpu_switch":
        if result.get("complete") is not True:
            raise ValueError("Incomplete CPU switch study")
        return dict(samples=result["training_runs"], unit="training runs")
    if check == "probe_cpu_recheck":
        return dict(samples=result["all"]["trials"], unit="three consecutive CPU load observations")
    if check == "check_qwen_results":
        return dict(samples=result["trials"] + result["cross_check"], unit="paired trials",
                    recovery_paths=result["recovery_paths"])
    if check == "check_qwen_history":
        return dict(samples=len(result["holdouts"]), unit="held-out pairs")
    if check in ("check_qwen_load", "check_qwen_profiles", "check_qwen_queue",
                 "check_qwen_boundaries", "check_qwen_fallbacks", "check_qwen_series", "check_qwen_scheduling",
                 "check_qwen_recency", "check_qwen_payback", "check_qwen_reuse", "check_confirmation",
                 "check_confirmation_recovery"):
        return dict(samples=result["training_runs"], unit="training runs")
    return dict(samples=sum(len(case["runs"]) for case in result["cases"]), unit="training runs")


def _reports(origin):
    reports = {}
    with _offline_package(origin):
        for filename, check in REPORTS.items():
            try:
                data = _load(ROOT / "benchmarks" / filename)
                result = import_module("benchmarks." + check).replay(data)
                reports[filename] = dict(passed=True, **_samples(check, result))
            except (OSError, ImportError, KeyError, IndexError, AttributeError, TypeError,
                    ValueError, ArithmeticError) as exc:
                raise ValueError(f"Failed offline replay of {filename} ({exc})") from exc
    return reports


def check_installation(wheel=None, *, skip_replay=False):
    """Compare installed files to this source tree and optionally to a release wheel."""
    source = ROOT / "python" / "forest_p"
    dist, origin, base = _installed(source)
    modules = _modules(source, origin.parent, dist)
    archive = _wheel(wheel, source, origin.parent, dist.version) if wheel is not None else None
    versions, cpu_load = _optional()
    reports = None if skip_replay else _reports(origin)
    return dict(passed=True, python=sys.executable, version=dist.version, source_version=base,
                import_path=str(origin), modules=modules, wheel=archive, optional_versions=versions,
                cpu_load=cpu_load, replay="skipped" if skip_replay else "archived results only", reports=reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Compare installed files and native extensions to this wheel.")
    parser.add_argument("--skip-replay", action="store_true", help="Check installation files only.")
    args = parser.parse_args(argv)
    try:
        result = check_installation(args.wheel, skip_replay=args.skip_replay)
    except (BadZipFile, ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
