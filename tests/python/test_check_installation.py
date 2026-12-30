"""Offline installation checks using temporary package files and synthetic metadata."""

from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata, util
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import check_installation as check


class InstallationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "python" / "forest_p"
        self.site = self.root / "site"
        self.installed = self.site / "forest_p"
        for path in (self.source, self.installed):
            path.mkdir(parents=True)
            (path / "__init__.py").write_text("raise AssertionError('do not initialize forest_p')\n")
            (path / "__main__.py").write_bytes(b"raise AssertionError('do not load CLI')\n")
            (path / "training.py").write_bytes(b"raise AssertionError('do not load training')\n")
            (path / "prepare_imports.py").write_bytes(b"def main(): pass\n")
            (path.parent / "forest_p_prepare.py").write_bytes(b"raise AssertionError('do not load launcher')\n")
        self.origin = self.installed / "__init__.py"
        self.version = check._release()
        self.info = self.site / "forest_p.dist-info"
        self.info.mkdir()
        self.set_version(self.version)
        (self.info / "RECORD").write_text("forest_p/__init__.py,,\nforest_p/__main__.py,,\nforest_p/training.py,,\n"
                                          "forest_p/prepare_imports.py,,\nforest_p_prepare.py,,\n")
        self.cli = "forest-p = forest_p.__main__:main\n"
        self.prepare = "forest-p-prepare-imports = forest_p_prepare:main\n"
        (self.info / "entry_points.txt").write_text("[console_scripts]\n" + self.prepare + self.cli)
        self.start(patch.object(check, "ROOT", self.root))
        self.dist = self.start(patch.object(metadata, "distribution",
                                            return_value=metadata.PathDistribution(self.info)))
        self.versions = self.start(patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError))
        self.spec = self.start(patch.object(util, "find_spec", return_value=util.spec_from_file_location(
            "forest_p", self.origin)))
        self.launcher = self.site / "forest_p_prepare.py"
        self.launcher_spec = util.spec_from_file_location("forest_p_prepare", self.launcher)
        self.spec.side_effect = lambda name: self.launcher_spec if name == "forest_p_prepare" else self.spec.return_value
        self.start(patch.dict(sys.modules))
        sys.modules.pop("forest_p", None)

    def start(self, patcher):
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def set_version(self, version):
        (self.info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: forest-p\nVersion: {version}\n")

    def test_skip_replay_and_report_optional_versions_without_imports(self):
        with patch.object(check, "_reports", side_effect=AssertionError), redirect_stdout(StringIO()) as out:
            check.main(["--skip-replay"])
        result = json.loads(out.getvalue())
        self.assertEqual(result["version"], self.version)
        self.assertEqual(result["modules"], 5)
        self.assertEqual(result["import_path"], str(self.origin.resolve()))
        self.assertIsNone(result["reports"])
        self.assertIsNone(result["optional_versions"]["numpy"])
        self.assertEqual(result["cpu_load"]["dependency"], "missing")
        for version, status in (("5.8.1", "too_old"), ("5.9.0", "installed"), ("7.1.0", "installed"),
                                ("5.9.0rc1", "unverified_version")):
            self.versions.side_effect = lambda key: version if key == "psutil" else "none"
            result = check.check_installation(skip_replay=True)
            self.assertEqual(result["optional_versions"]["psutil"], version)
            self.assertEqual(result["cpu_load"]["dependency"], status)
            self.assertEqual(result["cpu_load"]["runtime_support"], "not_tested")

    def test_missing_distribution_and_unresolvable_package_exit_nonzero(self):
        self.dist.side_effect = metadata.PackageNotFoundError("forest-p")
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as exc:
            check.main(["--skip-replay"])
        self.assertNotEqual(exc.exception.code, 0)
        self.assertIn("not installed", errors.getvalue())
        self.dist.side_effect = None
        self.spec.return_value = None
        with self.assertRaisesRegex(ValueError, "resolve"):
            check.check_installation(skip_replay=True)

    def test_checkout_shadowing_fails_even_when_files_match(self):
        sys.modules["forest_p"] = SimpleNamespace(__file__=str(self.source / "__init__.py"))
        with self.assertRaisesRegex(ValueError, "Loaded forest_p"):
            check.check_installation(skip_replay=True)
        del sys.modules["forest_p"]
        self.spec.return_value = util.spec_from_file_location("forest_p", self.source / "__init__.py")
        with self.assertRaisesRegex(ValueError, "shadows"):
            check.check_installation(skip_replay=True)

    def test_version_stale_bytes_extra_and_missing_files(self):
        self.set_version("0.0.0")
        with self.assertRaisesRegex(ValueError, "differs from source"):
            check.check_installation(skip_replay=True)
        self.set_version(self.version)
        extra = self.installed / "retired.py"
        extra.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Unexpected .*retired.py"):
            check.check_installation(skip_replay=True)
        extra.unlink()
        module = self.installed / "training.py"
        module.write_bytes(b"old\n")
        with self.assertRaisesRegex(ValueError, "Stale .*training.py"):
            check.check_installation(skip_replay=True)
        module.unlink()
        with self.assertRaisesRegex(ValueError, "Missing .*training.py"):
            check.check_installation(skip_replay=True)

    def test_distribution_must_own_the_imported_module_set(self):
        (self.info / "RECORD").write_text("forest_p/training.py,,\n")
        with self.assertRaisesRegex(ValueError, "file list"):
            check.check_installation(skip_replay=True)

    def test_launcher_must_be_installed_owned_and_unshadowed(self):
        shadow = util.spec_from_file_location("forest_p_prepare", self.root / "python" / "forest_p_prepare.py")
        for spec in (None, shadow):
            with patch.object(self, "launcher_spec", spec), self.assertRaisesRegex(ValueError, "shadowed"):
                check.check_installation(skip_replay=True)
        record = self.info / "RECORD"
        files = record.read_text()
        record.write_text(files.replace("forest_p_prepare.py,,\n", ""))
        with self.assertRaisesRegex(ValueError, "file list"):
            check.check_installation(skip_replay=True)
        record.write_text(files)
        self.launcher.write_bytes(b"wrong launcher")
        with self.assertRaisesRegex(ValueError, "Stale installed preparation launcher"):
            check.check_installation(skip_replay=True)

    def test_missing_or_changed_console_command_fails(self):
        both = "[console_scripts]\n" + self.cli + self.prepare
        for value in ("", both.replace(self.cli, ""), both.replace(self.prepare, ""),
                      both.replace("forest_p_prepare", "forest_p.prepare_imports"),
                      both.replace("forest_p.__main__", "forest_p.training"),
                      both.replace("console_scripts", "gui_scripts"), both + self.cli,
                      both + "other = pkg:main\n"):
            (self.info / "entry_points.txt").write_text(value)
            with self.subTest(metadata=value), self.assertRaisesRegex(ValueError, "entry points"):
                check.check_installation(skip_replay=True)

    def test_cli_source_is_required_even_when_both_copies_lack_it(self):
        (self.source / "__main__.py").unlink()
        (self.installed / "__main__.py").unlink()
        with self.assertRaisesRegex(ValueError, "CLI source"):
            check.check_installation(skip_replay=True)

    def test_wheel_version_and_native_payload(self):
        version = self.version + "+rice"
        self.set_version(version)
        native = self.installed / "_exponent_rice.so"
        native.write_bytes(b"fixture")
        cache = self.installed / "__pycache__"
        cache.mkdir()
        (cache / "__init__.cpython-312.pyc").write_bytes(b"ignored")
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            for file in [*self.source.glob("*.py"), native]:
                archive.writestr("forest_p/" + file.name, file.read_bytes())
        with patch.object(check, "check_wheel", return_value=dict(version=version)) as verify:
            self.assertTrue(check.check_installation(stream, skip_replay=True)["passed"])
            verify.assert_called_once_with(stream, source=self.source)
            native.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs from wheel"):
                check.check_installation(stream, skip_replay=True)
            native.unlink()
            with self.assertRaisesRegex(ValueError, "payload mismatch"):
                check.check_installation(stream, skip_replay=True)
            verify.return_value = dict(version=self.version)
            with self.assertRaisesRegex(ValueError, "Wheel version"):
                check.check_installation(stream, skip_replay=True)

    def test_every_expected_report_and_named_failure(self):
        values = dict(trials=6, cross_check=1, recovery_paths=4, holdouts=[{}, {}],
                      cases=[dict(runs={"a": {}, "b": {}})], training_runs=23, complete=True, all=dict(trials=72))
        def fake(name):
            if name.endswith("check_explained_selection"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=22, previews=0, reused=4,
                    protocol="explained-selection-v1", comparison_groups=4, errors=dict(scored_runs=10),
                    comparisons=[dict(steps=256, matched={"fresh": {}, "profiles": {}})] * 4))
            if name.endswith("check_prior_reuse"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=4, trainer_version="0.5.0.dev32",
                    comparison_groups=2, comparisons=[{}, {}], reused=2))
            if name.endswith(("check_direct_short", "check_direct_reuse")):
                short = name.endswith("check_direct_short")
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=12, previews=2,
                    protocol="direct-short-v1" if short else "direct-reuse-v1", comparison_groups=2,
                    comparisons=[dict(steps=128 if short else 512)] * 2,
                    accounting=dict(total_s=dict.fromkeys(("pinned", "paired", "zero", "fresh", "profiles")))))
            if name.endswith("check_robust_probe"):
                item = dict(comparisons=[{}, {}], accounting=dict(against_zero=dict(optimistic={}, robust={})))
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=24, comparison_groups=4,
                    workloads=dict(tiny=item, wide=item)))
            if name.endswith("check_repeat_training"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=20, comparison_groups=4,
                    comparisons=[{}] * 4, accounting=dict(
                        total_seconds=dict.fromkeys(("single", "joint", "zero", "eligible", "optimistic")),
                        against_zero=dict.fromkeys(("eligible", "optimistic"), dict(trajectory=[{}] * 4)))))
            if name.endswith("check_preview"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=16, previews=16,
                    matched_launches=12, comparison_groups=2, comparisons=[{}, {}],
                    gap_percent=dict.fromkeys(("zero", "cold", "two", "two_median", "two_eligible"))))
            if name.endswith("check_training_shift"):
                arms = dict.fromkeys(("single", "joint", "zero", "cold"))
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=16, competition_runs=8,
                    all_targets_reached=True, pairs=[{}] * 8, groups=dict(control={}, shift={}),
                    end_to_end=arms, time_to_target=arms))
            if name.endswith("check_expected_steps"):
                methods = dict(methods=dict.fromkeys(("single", "joint", "zero", "cold", "forecast")))
                return SimpleNamespace(replay=lambda data: dict(values, prior_runs=3, held_out_runs=20,
                    all_targets_reached=True, cases=[{"group": g} for g in ("short", "short", "long", "long")],
                    end_to_end=methods, time_to_target=methods))
            if name.endswith("check_history_shift"):
                phases = dict(phases=dict.fromkeys(("before", "competition", "after")))
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=57, calibration_runs=3,
                    target_runs=54, competition_runs=18, admission=[{}] * 6, end_to_end=phases, time_to_target=phases))
            if name.endswith("check_probe_payback"):
                arms = dict.fromkeys(("cold", "one", "two", "one_median", "two_median", "zero", "cache",
                                      "joint", "cpu", "single", "torch"))
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=50, calibration_runs=6,
                    fixed=[{}, {}], targets=[{}, {}], all_targets_reached=True, fixed_summary=arms, target_summary=arms))
            if name.endswith("check_probe_windows"):
                short = dict.fromkeys(("baseline", "primary", "extended", "window", "zero", "joint", "static"))
                long = dict(short, cache_baseline={}, cache_primary={}, cache_window={})
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=46, short=[{}, {}],
                                                               long=[{}, {}], short_summary=short, long_summary=long))
            if name.endswith("check_launch_cost"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=28, short=[{}, {}],
                                                               long=[{}, {}], step_diagnostics=[{}] * 4,
                                                               preparation=dict(legacy={}, light={}, console={})))
            if name.endswith("check_probe_boundary"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=28,
                                                               command_costs=dict(module={}, script={})))
            if name.endswith("check_step_cycle"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=18))
            if name.endswith("check_probe_history"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=30))
            if name.endswith("check_probe_budget"):
                return SimpleNamespace(replay=lambda data: dict(values, training_runs=16))
            if name.endswith("check_load_agreement"):
                return SimpleNamespace(replay=lambda data: dict(values, calibration_attempts=3, training_runs=11))
            return SimpleNamespace(replay=lambda data: dict(values, training_runs=22)
                                   if name.endswith("check_calibration_agreement") else values)

        with patch.object(check, "import_module", side_effect=fake), patch.object(check, "_load") as load:
            result = check.check_installation()
            self.assertEqual(load.call_count, len(check.REPORTS))
            self.assertEqual(set(result["reports"]), set(check.REPORTS))
            self.assertTrue(all(r["passed"] and r["samples"] for r in result["reports"].values()))
            self.assertEqual(result["reports"]["qwen-load-m5.json"]["samples"], 23)
            self.assertEqual(result["reports"]["cpu-switch-m5.json"]["samples"], 23)
            self.assertEqual(result["reports"]["load-agreement-m5.json"]["samples"], 11)
            self.assertEqual(result["reports"]["probe-budget-m5.json"]["samples"], 16)
            self.assertEqual(result["reports"]["probe-history-m5.json"]["samples"], 30)
            self.assertEqual(result["reports"]["step-cycle-m5.json"]["samples"], 18)
            self.assertEqual(result["reports"]["probe-boundary-m5.json"]["samples"], 28)
            self.assertEqual(result["reports"]["launch-cost-m5.json"]["samples"], 28)
            self.assertEqual(result["reports"]["probe-windows-m5.json"]["samples"], 46)
            self.assertEqual(result["reports"]["probe-payback-m5.json"]["samples"], 50)
            self.assertEqual(result["reports"]["history-shift-m5.json"]["samples"], 57)
            self.assertEqual(result["reports"]["expected-steps-m5.json"]["samples"], 23)
            self.assertEqual(result["reports"]["training-shift-m5.json"]["samples"], 16)
            self.assertEqual(result["reports"]["preview-m5.json"]["samples"], 16)
            self.assertEqual(result["reports"]["repeat-training-m5.json"]["samples"], 20)
            self.assertEqual(result["reports"]["robust-probe-m5.json"]["samples"], 24)
            self.assertEqual(result["reports"]["prior-reuse-m5.json"]["samples"], 4)
            self.assertEqual(result["reports"]["explained-selection-m5.json"]["samples"], 22)
            with self.assertRaisesRegex(ValueError, "Incomplete explained selection"):
                check._samples("check_explained_selection", dict(values, training_runs=22))
            with self.assertRaisesRegex(ValueError, "Incomplete earlier version"):
                check._samples("check_prior_reuse", dict(values, training_runs=4, comparison_groups=2))
            for suffix in ("short", "reuse"):
                self.assertEqual(result["reports"][f"direct-{suffix}-m5.json"]["samples"], 12)
                with self.assertRaisesRegex(ValueError, "Incomplete direct reuse"):
                    check._samples("check_direct_" + suffix, dict(values, training_runs=12, comparison_groups=2))
            with self.assertRaisesRegex(ValueError, "Incomplete robust probe"):
                check._samples("check_robust_probe", dict(values, training_runs=24, comparison_groups=4))
            with self.assertRaisesRegex(ValueError, "Incomplete repeated training"):
                check._samples("check_repeat_training", dict(values, training_runs=20))
            with self.assertRaisesRegex(ValueError, "Incomplete device previews"):
                check._samples("check_preview", dict(values, training_runs=16, previews=16))
            with self.assertRaisesRegex(ValueError, "Incomplete training shift"):
                check._samples("check_training_shift", dict(values, training_runs=16, competition_runs=8))
            with self.assertRaisesRegex(ValueError, "Incomplete expected-step"):
                check._samples("check_expected_steps", dict(values, prior_runs=3, held_out_runs=20))
            with self.assertRaisesRegex(ValueError, "Incomplete history"):
                check._samples("check_history_shift", dict(values, training_runs=57, target_runs=54))
            with self.assertRaises(ValueError):
                check._samples("check_probe_payback", dict(values, training_runs=50, targets=[{}, {}]))
            with self.assertRaises(ValueError):
                check._samples("check_probe_windows", dict(values, training_runs=46, short=[{}, {}], long=[{}, {}]))
            with self.assertRaises(ValueError):
                check._samples("check_launch_cost", dict(values, training_runs=28, short=[{}, {}], long=[{}, {}]))
            with self.assertRaises(ValueError):
                check._samples("check_launch_cost", dict(values, training_runs=28, short=[{}, {}], long=[{}],
                                                        preparation=dict(legacy={}, light={}, console={})))
            with self.assertRaises(ValueError):
                check._samples("check_probe_boundary", dict(values, training_runs=20))
            with self.assertRaises(ValueError):
                check._samples("check_probe_boundary", dict(values, training_runs=28))
            with self.assertRaises(ValueError):
                check._samples("check_probe_boundary", dict(values, training_runs=28, complete=False))
            with self.assertRaises(ValueError):
                check._samples("check_step_cycle", dict(values, training_runs=17))
            with self.assertRaises(ValueError):
                check._samples("check_step_cycle", dict(values, training_runs=18, complete=False))
            with self.assertRaises(ValueError):
                check._samples("check_probe_history", dict(values, training_runs=15))
            with self.assertRaisesRegex(ValueError, "budgeted comparisons"):
                check._samples("check_probe_budget", dict(values, training_runs=15))
            with self.assertRaises(ValueError):
                check._samples("check_load_agreement", dict(values, calibration_attempts=4, training_runs=10))
            with self.assertRaisesRegex(ValueError, "Incomplete CPU switch study"):
                check._samples("check_cpu_switch", dict(values, complete=False))
            with self.assertRaisesRegex(ValueError, "earlier-cache"):
                check._samples("check_calibration_agreement", dict(values, training_runs=12))
            load.side_effect = ValueError("duplicate JSON key")
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as exc:
                check.main([])
            self.assertNotEqual(exc.exception.code, 0)
            self.assertIn("qwen-m5.json", errors.getvalue())


class OfflineReplayTests(unittest.TestCase):
    def test_real_archives_with_no_package_initialization_training_or_optional_imports(self):
        class NoOptionalImports:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in ("torch", "numpy", "transformers", "safetensors", "peft", "psutil"):
                    raise AssertionError(f"Unexpected optional dependency import {fullname}")

        origin = check.ROOT / "python" / "forest_p" / "__init__.py"
        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoOptionalImports(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError), \
                patch("urllib.request.urlopen", side_effect=AssertionError):
            # Replay modules cache RunEstimate and the planner by identity.
            # Simulate a fresh CLI without retaining classes from prior tests.
            for key in list(sys.modules):
                if key in ("forest_p", "benchmarks") or key.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[key]
            result = check._reports(origin)
            self.assertNotIn("forest_p", sys.modules)
        self.assertEqual(set(result), set(check.REPORTS))
        self.assertGreater(result["qwen-m5.json"]["samples"], 0)
        self.assertGreater(result["history-m5.json"]["samples"], 0)
        self.assertEqual(result["profiles-m5.json"]["samples"], 20)
        self.assertEqual(result["cpu-load-m5.json"]["samples"], 17)
        self.assertEqual(result["cpu-switch-m5.json"]["samples"], 14)
        self.assertEqual(result["calibration-agreement-m5.json"]["samples"], 22)
        self.assertEqual(result["load-agreement-m5.json"]["samples"], 12)
        self.assertEqual(result["probe-budget-m5.json"]["samples"], 16)
        self.assertEqual(result["probe-history-m5.json"]["samples"], 30)
        self.assertEqual(result["step-cycle-m5.json"]["samples"], 18)
        self.assertEqual(result["probe-boundary-m5.json"]["samples"], 28)
        self.assertEqual(result["launch-cost-m5.json"]["samples"], 28)
        self.assertEqual(result["probe-windows-m5.json"]["samples"], 46)
        self.assertEqual(result["probe-payback-m5.json"]["samples"], 50)
        self.assertEqual(result["history-shift-m5.json"]["samples"], 57)
        self.assertEqual(result["expected-steps-m5.json"]["samples"], 23)
        self.assertEqual(result["training-shift-m5.json"]["samples"], 16)
        self.assertEqual(result["preview-m5.json"]["samples"], 16)
        self.assertEqual(result["repeat-training-m5.json"]["samples"], 20)
        self.assertEqual(result["robust-probe-m5.json"]["samples"], 24)
        self.assertEqual(result["prior-reuse-m5.json"]["samples"], 4)
        self.assertEqual(result["explained-selection-m5.json"]["samples"], 22)
        self.assertEqual(result["direct-reuse-m5.json"]["samples"], 12)
        self.assertEqual(result["direct-short-m5.json"]["samples"], 12)
        self.assertGreaterEqual(result["qwen-load-m5.json"]["samples"], 23)
        self.assertEqual(result["qwen-profiles-m5.json"]["samples"], 42)
        self.assertEqual(result["qwen-queue-m5.json"]["samples"], 26)
        self.assertEqual(result["qwen-boundaries-m5.json"]["samples"], 40)
        self.assertEqual(result["qwen-fallbacks-m5.json"]["samples"], 32)
        self.assertEqual(result["qwen-series-m5.json"]["samples"], 32)
        self.assertEqual(result["qwen-series-pilot-m5.json"]["samples"], 32)
        self.assertEqual(result["qwen-scheduling-m5.json"]["samples"], 43)
        self.assertEqual(result["qwen-scheduling-limit-m5.json"]["samples"], 14)
        self.assertEqual(result["qwen-scheduling-matched-m5.json"]["samples"], 27)
        self.assertEqual(result["cpu-recheck-m5.json"]["samples"], 72)
        self.assertEqual(result["qwen-recency-m5.json"]["samples"], 34)
        self.assertEqual(result["qwen-payback-m5.json"]["samples"], 45)
        self.assertEqual(result["qwen-reuse-m5.json"]["samples"], 77)
        self.assertEqual(result["confirmation-m5.json"]["samples"], 104)
        self.assertEqual(result["confirmation-recovery-m5.json"]["samples"], 20)
