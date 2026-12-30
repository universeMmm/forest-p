"""Single-host verification using synthetic child output and checkpoint files."""
from contextlib import redirect_stderr, redirect_stdout
import errno
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_platform as platform


class ValidatePlatformTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(passed=True, version="0.5.0.dev7+private", modules=91,
                         python="/private/venv", import_path="/private/forest_p/__init__.py",
                         optional_versions=dict(torch="2.9.0+private", transformers="4.57.6"),
                         wheel=dict(sha256="f" * 64, wheel="private.whl", extensions=[]))
        install = patch.object(platform, "check_installation", return_value=self.info)
        runner = patch.object(platform.subprocess, "run", side_effect=self.launch)
        self.install, self.runner = install.start(), runner.start()
        self.addCleanup(install.stop)
        self.addCleanup(runner.stop)
        self.modify = lambda row, cmd: None
        self.folder = None

    def launch(self, cmd, **options):
        device = cmd[cmd.index("--device") + 1]
        if cmd[3] == platform._CUDA_PREFLIGHT:
            row = dict(device=device, torch_cuda_version="12.8", available=True, device_count=2,
                       compute_capability=[8, 9], extension_loaded=False, device_supported=False)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(row).encode(), b"private")
        steps = int(cmd[cmd.index("--steps") + 1])
        if "--model" in cmd:
            model = cmd[cmd.index("--model") + 1]
            row = dict(model=model, device="mps:0" if device == "mps" else device, local_weights=False,
                       optimizer_steps=2, valid_targets=10 if model == "bert" else 38,
                       trainable_parameters=1200, validation_loss=.3)
        else:
            cursor = None
            if "--checkpoint-dir" in cmd:
                self.folder = Path(cmd[cmd.index("--checkpoint-dir") + 1])
                output = self.folder / ("forest-p-v1-" + "e" * 64)
                output.mkdir(exist_ok=True)
                cursor = 2 if "--resume" in cmd else 0
                for step in ([4, 5] if cursor else [2]):
                    blob = str(step).encode()
                    (output / f"{step:020d}-{step:020d}-{sha256(blob).hexdigest()}.pt").write_bytes(blob)
            row = dict(devices=[device], steps=steps, resumed_from_step=cursor,
                       selection=None, loss=2. if steps == 2 else 1., validation=3. if steps == 2 else 1.5)
        row["log"] = "private"
        self.modify(row, cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(row).encode(), b"private")

    def cli(self, *args):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            status = platform.main(list(args))
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn("private", out.getvalue())
        return status, json.loads(out.getvalue())

    def test_example_commands_use_one_explicit_device_and_offline_settings(self):
        with patch.dict(os.environ, PYTHONPATH="private", PYTORCH_ENABLE_MPS_FALLBACK="1"):
            status, report = self.cli("--device", "cuda:1", "--wheel", "private.whl", "--timeout", "42")
        self.assertEqual(status, 0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["device"], "cuda:1")
        self.assertEqual(report["verified_checkpoint_steps"], [2, 4, 5])
        self.assertEqual(report["runs"]["resume"]["resumed_from_step"], 2)
        self.assertEqual(report["max_abs_difference"], dict(loss=0, validation=0))
        self.assertEqual(report["hf"], dict(status="skipped", reason="not_requested"))
        self.assertEqual(report["installation"]["wheel_sha256"], "f" * 64)
        self.assertEqual(report["installation"]["forest_p"], "0.5.0.dev7")
        self.install.assert_called_once_with(Path("private.whl"), skip_replay=True)
        self.assertFalse(report["cuda"]["extension_required"])
        self.assertFalse(report["cuda"]["extension_loaded"])
        self.assertEqual(report["cuda"]["compute_capability"], [8, 9])
        self.assertEqual(self.runner.call_count, 5)
        commands = []
        for index, call in enumerate(self.runner.call_args_list):
            command, = call.args
            if index:
                commands.append(command[7:])
            else:
                self.assertEqual(command[7:], ["--device", "cuda:1"])
            code = platform._RUN_VERIFIED if index else platform._CUDA_PREFLIGHT
            self.assertEqual(command[:5], [sys.executable, "-B", "-c", code, self.info["import_path"]])
            self.assertEqual(json.loads(command[5]), {"forest-p": "0.5.0.dev7+private", "torch": "2.9.0+private"})
            self.assertEqual(Path(command[6]).name, "train_transformer.py")
            self.assertEqual(call.kwargs["timeout"], 42.)
            self.assertEqual(call.kwargs["stderr"], subprocess.DEVNULL)
            env = call.kwargs["env"]
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
            self.assertEqual(env["PYTORCH_ENABLE_MPS_FALLBACK"], "0")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"], "1")
        self.assertEqual(commands, [["--device", "cpu", "--steps", "5"],
                                    ["--device", "cuda:1", "--steps", "5"],
                                    ["--device", "cuda:1", "--steps", "2", "--checkpoint-dir", str(self.folder)],
                                    ["--device", "cuda:1", "--steps", "5", "--checkpoint-dir", str(self.folder), "--resume"]])
        self.assertFalse(self.folder.exists())

    def test_custom_scratch_path_is_private_and_only_owned_subfolder_is_cleaned(self):
        with TemporaryDirectory() as parent:
            work = Path(parent) / "private 本机"
            status, report = self.cli("--device", "cpu", "--work-dir", str(work))
            self.assertEqual((status, report["error"]), (1, "invalid_work_dir"))
            self.runner.assert_not_called()
            work.mkdir()
            (work / "keep").touch()
            status, report = self.cli("--device", "cpu", "--work-dir", str(work))
            self.assertEqual(status, 0)
            self.assertEqual(self.folder.parent.resolve(), work.resolve())
            self.assertEqual(list(work.iterdir()), [work / "keep"])

    def test_checkpoint_preflight_uses_real_publication_depth_in_training_folder(self):
        with patch.object(os, "link", wraps=os.link) as link:
            def observe(row, cmd):
                if self.folder is None:
                    self.assertEqual(link.call_count, 2)
                    self.assertFalse(link.call_args.args[1].parent.exists())
            self.modify = observe
            status, report = self.cli("--device", "cpu")
        self.assertEqual((status, report["checkpoint_preflight"]), (0, "passed"))
        first, conflict = link.call_args_list
        source, target = first.args
        self.assertNotEqual(source, conflict.args[0])
        self.assertEqual(conflict.args[1], target)
        self.assertEqual(source.parent, target.parent)
        self.assertEqual(target.parent.parent, self.folder)
        self.assertRegex(target.parent.name, r"^forest-p-v1-[0-9a-f]{64}$")
        self.assertRegex(target.name, r"^[0-9]{20}-[0-9]{20}-[0-9a-f]{64}\.pt$")
        self.assertFalse(self.folder.exists())

    def test_checkpoint_errors_stop_before_training_without_exposing_paths(self):
        windows_long = OSError("private")
        windows_long.winerror = 206
        cases = [
            (platform, "TemporaryDirectory", PermissionError("private"), "checkpoint_write_failed"),
            (os, "link", PermissionError("private"), "checkpoint_hardlink_failed"),
            (os, "link", OSError(errno.ENAMETOOLONG, "private"), "checkpoint_path_too_long"),
            (os, "link", windows_long, "checkpoint_path_too_long"),
            (Path, "read_bytes", OSError("private"), "checkpoint_read_failed"),
            (Path, "unlink", PermissionError("private"), "checkpoint_cleanup_failed"),
        ]
        if os.name == "posix":
            cases.append((os, "fsync", [None, OSError("private")], "checkpoint_sync_failed"))
        with TemporaryDirectory() as work:
            keep = Path(work) / "keep"
            keep.touch()
            for module, name, failure, expected in cases:
                with self.subTest(error=expected), patch.object(module, name, side_effect=failure):
                    status, report = self.cli("--device", "cpu", "--work-dir", work, "--hf")
                    self.assertEqual((status, report["stage"], report["error"]),
                                     (1, "checkpoint_preflight", expected))
                    self.assertEqual(list(Path(work).iterdir()), [keep])
                    self.runner.assert_not_called()

    def test_checkpoint_preflight_rejects_silent_link_conflict(self):
        link = os.link
        def silently_skip(source, target):
            if not target.exists():
                link(source, target)
        with patch.object(os, "link", side_effect=silently_skip):
            status, report = self.cli("--device", "cpu")
        self.assertEqual((status, report["error"]), (1, "checkpoint_conflict_check_failed"))
        self.runner.assert_not_called()

    def test_cuda_rejection_precedes_checkpoint_preflight(self):
        self.runner.side_effect = [subprocess.CompletedProcess([], 0, json.dumps(dict(
            device="cuda:0", torch_cuda_version=None, available=False)).encode())]
        with patch.object(platform, "_checkpoint_preflight") as preflight:
            status, report = self.cli("--device", "cuda:0")
        self.assertEqual((status, report["stage"], report["error"]), (1, "cuda_preflight", "torch_no_cuda"))
        preflight.assert_not_called()
        self.runner.assert_called_once()

    def test_cpu_reference_and_target_are_distinct_processes(self):
        report = platform.validate("cpu")
        self.assertTrue(report["passed"])
        self.assertNotIn("cuda", report)
        self.assertEqual(self.runner.call_count, 4)
        self.assertEqual(report["runs"]["target"], report["runs"]["cpu_reference"])

    def test_invalid_arguments_never_launch_or_echo_input(self):
        for device in ("auto", "cuda", "cuda:-1", "cuda:00", "cuda:128", "cuda:１", "cpu:0", "mps:1", "private"):
            with self.subTest(device=device):
                status, result = self.cli("--device", device)
                self.assertNotEqual(status, 0)
                self.assertEqual(result["error"], "invalid_device")
        for args in ([], ["--device", "cpu", "--hf", "private"], ["--device", "cpu", "--timeout", "nan"],
                     ["--device", "cpu", "--timeout", "0"], ["--device", "cpu", "--timeout", "inf"]):
            with self.subTest(args=args):
                status, result = self.cli(*args)
                self.assertNotEqual(status, 0)
                self.assertEqual(result["stage"], "arguments")
        self.install.assert_not_called()
        self.runner.assert_not_called()

    def test_bad_install_or_missing_torch_is_fatal_before_launch(self):
        self.info["optional_versions"]["torch"] = None
        self.assertEqual(platform.validate("cpu")["error"], "torch_not_installed")
        self.install.side_effect = ValueError("private source tree shadows installed wheel")
        status, report = self.cli("--device", "cpu")
        self.assertNotEqual(status, 0)
        self.assertEqual(report["stage"], "installation")
        self.runner.assert_not_called()

    def test_wrong_device_and_cursor_fail_even_when_losses_agree(self):
        for stage, change in (("target", dict(devices=["cpu"])), ("target", dict(selection="auto")),
                              ("target", dict(devices=["mps", "cpu"])), ("target", dict(steps=5.0)),
                              ("target", dict(resumed_from_step=0)), ("checkpoint", dict(resumed_from_step=False)),
                              ("checkpoint", dict(steps=True)), ("resume", dict(resumed_from_step=0)),
                              ("resume", dict(resumed_from_step=2.0)), ("resume", dict(steps=3)),
                              ("resume", dict(loss=True)), ("resume", dict(validation=-1))):
            def modify(row, cmd):
                index = "resume" if "--resume" in cmd else "checkpoint" if "--checkpoint-dir" in cmd else "target"
                if row["devices"] == ["mps"] and index == stage:
                    row.update(change)
            self.modify = modify
            with self.subTest(stage=stage, change=change):
                result = platform.validate("mps")
                self.assertFalse(result["passed"])
                self.assertEqual(result["stage"], stage)

    def test_child_installation_mismatch_and_no_training_progress_are_fatal(self):
        self.modify = lambda row, cmd: row.update(validation=1.)
        self.assertEqual(platform.validate("cpu")["error"], "validation_did_not_improve")
        self.runner.side_effect = [subprocess.CompletedProcess([], 86, b"", b"private")]
        status, result = self.cli("--device", "cpu")
        self.assertEqual((status, result["error"]), (1, "child_installation_mismatch"))

    def test_unrelated_checkpoint_directory_fails_after_restart(self):
        def move(row, cmd):
            if "--resume" in cmd:
                path = next(self.folder.rglob(f"{5:020d}-*.pt"))
                other = self.folder / ("forest-p-v1-" + "f" * 64)
                other.mkdir()
                path.rename(other / path.name)
        self.modify = move
        self.assertEqual(platform.validate("cpu")["error"], "checkpoint_directory_changed")

    def test_small_individual_errors_cannot_hide_a_large_pairwise_gap(self):
        for key in ("loss", "validation"):
            def modify(row, cmd):
                if row["devices"] == ["mps"]:
                    row[key] += .00015 if "--resume" in cmd else -.00015
            self.modify = modify
            result = platform.validate("mps")
            self.assertFalse(result["passed"])
            self.assertEqual(result["error"], "loss_tolerance_exceeded")
            self.assertAlmostEqual(result["max_abs_difference"][key], .0003)
        self.modify = lambda row, cmd: row.update(loss=1.0001) if "--resume" in cmd else None
        self.assertTrue(platform.validate("mps")["passed"])

    def test_invalid_json_and_nonfinite_data_are_not_partially_parsed(self):
        for raw in (b"{", b'{"steps": 5, "steps": 5}', b'{"other": NaN}', b'{"loss": 1e999}',
                    b'{"x": Infinity}', b"{}{}", b"[]", b"private\n{}", b"\xff"):
            self.runner.side_effect = [subprocess.CompletedProcess([], 0, raw)]
            with self.subTest(raw=raw):
                status, result = self.cli("--device", "cpu")
                self.assertEqual(status, 1)
                self.assertEqual(result["stage"], "cpu_reference")
                self.assertEqual(result["error"], "invalid_example_json")

    def test_corruption_at_previous_commit_fails_after_restart(self):
        def corrupt(row, cmd):
            if "--resume" in cmd:
                next(self.folder.rglob(f"{2:020d}-*.pt")).write_bytes(b"bad")
        self.modify = corrupt
        result = platform.validate("cpu")
        self.assertFalse(result["passed"])
        self.assertEqual(result["stage"], "resume")
        self.assertEqual(result["error"], "invalid_checkpoint")
        self.assertFalse(self.folder.exists())

    def test_process_timeout_error_and_interruption_preserve_stage_and_cleanup(self):
        for failure, expected in ((subprocess.TimeoutExpired("private", 1), "timeout"),
                                  (KeyboardInterrupt(), "interrupted"), (OSError("private"), "stage_failed")):
            def interrupt(row, cmd):
                if "--resume" in cmd:
                    raise failure
            self.modify = interrupt
            with self.subTest(failure=failure):
                status, result = self.cli("--device", "cpu")
                self.assertEqual(status, 1)
                self.assertEqual(result["stage"], "resume")
                self.assertEqual(result["error"], expected)
                self.assertIn("checkpoint", result["runs"])
                self.assertFalse(self.folder.exists())
        self.runner.side_effect = [subprocess.CompletedProcess([], 42, b"private")]
        status, result = self.cli("--device", "mps")
        self.assertEqual(status, 1)
        self.assertEqual(result["error"], "example_failed")

    def test_optional_hf_model_and_explicit_dependency_skip(self):
        status, report = self.cli("--device", "mps", "--hf")
        self.assertEqual(status, 0)
        self.assertEqual(report["hf"], dict(status="passed", model="bert", device="mps:0",
                                             steps=2, valid_targets=10, validation_loss=.3))
        self.assertEqual(Path(self.runner.call_args.args[0][6]).name, "train_hf.py")
        self.assertEqual(platform.validate("cpu", hf="qwen2")["hf"]["valid_targets"], 38)
        self.info["optional_versions"]["transformers"] = None
        result = platform.validate("cpu", hf="bert")
        self.assertTrue(result["passed"])
        self.assertEqual(result["hf"]["status"], "skipped")
        self.assertEqual(result["hf"]["reason"], "transformers_not_installed")
        self.assertEqual(self.runner.call_count, 14)

    def test_hf_execution_failure_is_not_a_skip(self):
        for updates in (dict(valid_targets=10), dict(local_weights=0), dict(optimizer_steps=2.0),
                        dict(validation_loss=False), dict(trainable_parameters=0), dict(device="cpu")):
            self.modify = lambda row, cmd: row.update(updates) if "--model" in cmd else None
            with self.subTest(updates=updates):
                result = platform.validate("cuda:0", hf="gpt2")
                self.assertFalse(result["passed"])
                self.assertEqual(result["stage"], "hf")
                self.assertEqual(result["hf"]["status"], "failed")

    def test_failed_receipt_written_once_and_existing_file_is_preserved(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "private.json"
            self.runner.side_effect = subprocess.TimeoutExpired("private", 3)
            status, report = self.cli("--device", "cpu", "--output", str(destination))
            self.assertEqual(status, 1)
            self.assertEqual(json.loads(destination.read_bytes()), report)
            status, second = self.cli("--device", "cpu", "--output", str(destination))
            self.assertEqual(status, 1)
            self.assertEqual(second["stage"], "output")
            self.assertEqual(json.loads(destination.read_bytes()), report)
            self.assertEqual(self.runner.call_count, 1)

    def test_path_and_publication_failures_are_anonymous_and_preserve_failed_stage(self):
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "private.json")
            with patch.object(Path, "exists", side_effect=OSError(path)):
                status, result = self.cli("--device", "cpu", "--output", path)
            self.assertEqual((status, result["stage"]), (1, "output"))
            self.runner.assert_not_called()
            with patch.object(platform, "write_json_atomic", side_effect=OSError(path)):
                status, result = self.cli("--device", "cpu", "--output", path)
                self.assertEqual((status, result["error"]), (1, "publication_failed"))
                self.runner.side_effect = subprocess.TimeoutExpired("private", 3)
                status, result = self.cli("--device", "cpu", "--output", path)
                self.assertEqual((status, result["stage"], result["error"]), (1, "cpu_reference", "timeout"))
                self.assertTrue(result["publication_failed"])
