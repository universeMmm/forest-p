"""Exercise installed-command timing and offline checks without launching PyTorch."""

from copy import deepcopy
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_cli as cli


def seal(row):
    row.pop("sha256", None)
    row["sha256"] = cli._digest(row)
    return row


def fixture(hf=True):
    version = "0.5.0.dev49"

    def quality(steps=4, tokens=False):
        return dict(quality_ok=True, steps=steps, optimizer_steps=steps, normalization="tokens" if tokens else "samples",
                    max_loss_difference=1.e-6, max_state_difference=0., max_optimizer_difference=0.,
                    validation_difference=0., max_scheduler_difference=None)

    def add(label, result):
        calls[label] = dict(wall_s=1., result=result)

    calls = {}
    sources = cli._sources(hf)
    add("version", "forest-p " + version)
    verification = dict(steps=4, resumed_from_step=2, validation=1., continuous_vs_cpu=quality(),
                        resumed_vs_cpu=quality(), resumed_vs_continuous=quality())
    add("doctor", dict(train=True, device="cpu", passed=True, stage="complete", trainer_version=version,
                       checks=dict(training=verification)))
    add("init", dict(created="starter.py", next_command="plan"))
    for name, digest in sources.items():
        for command in (("train",) if name == "starter" else ("plan", "train", "resume")):
            resume = command == "resume"
            steps = 4 if name == "starter" or resume else 2
            row = dict(command=command, steps=steps, trainer_version=version, workload="1"*64,
                       recipe_sha256=digest, seed=cli.SEEDS[name], has_check=True)
            decision = dict(roster=[dict(rank=0, device="cpu")], selected_ranks=[0],
                            source="checkpoint" if resume else "manual",
                            reason="resume_topology" if resume else "explicit_group")
            if command == "plan":
                row.update(preview=decision)
            else:
                tokens = name == "masked_gpt"
                metrics = dict(resumed_from_step=2 if resume else 0, optimizer_steps=steps, quality_ok=True,
                               valid_tokens=({2: 63, 4: 122}[steps] if tokens else None), validation=.8,
                               elapsed_seconds=.5)
                row.update(metrics, protocol="forest-p-local-v1", selection=decision, check_seconds=.1,
                           devices=["cpu"], check=quality(steps, tokens))
                seal(row)
                if resume:
                    add(name + "_report", dict(metrics, trainer_version=version, command=command, steps=steps,
                                               device="cpu", source="checkpoint", reason="resume_topology"))
            add(name + "_" + command, row)
    data = dict(protocol=cli.PROTOCOL, trainer_version=version, device="cpu", hf=hf, sources=sources,
                calls=calls, passed=True)
    data["summary"] = cli._summary(data)
    return seal(data)


class InstalledCliTests(unittest.TestCase):
    def test_commit_counts_in_current_reports_and_historical_absence(self):
        data = fixture(False)
        calls = data["calls"]
        cli.check(data)
        for name in ("forecast_resume", "forecast_report"):
            calls[name]["result"]["checkpoint_summary"] = dict(interval=1, commits=2, skipped={})
        seal(calls["forecast_resume"]["result"])
        cli.check(seal(data))
        for name in ("forecast_resume", "forecast_report"):
            calls[name]["result"]["checkpoint_summary"]["commits"] = 3
        seal(calls["forecast_resume"]["result"])
        with self.assertRaisesRegex(ValueError, "commit count"):
            cli.check(seal(data))

    def test_offline_checks_without_torch_or_console(self):
        for hf, expected in ((False, 8), (True, 12)):
            record = fixture(hf)
            self.assertEqual(cli.check(cli._loads(json.dumps(record))), record)
            summary = record["summary"]
            self.assertEqual(summary["commands"], expected)
            self.assertEqual(summary["total_wall_s"], expected)
            self.assertEqual(summary["first_training_s"], 2)
            self.assertEqual(summary["starter_s"], 2)
            self.assertEqual(summary["recipes_s"]["forecast"], 4)

    def test_mutations_rejected_even_when_resealed(self):
        original = fixture()
        for label, edits in [
            ("doctor", dict(passed=False)),
            ("forecast_plan", dict(steps=3)),
            ("forecast_train", dict(seed=12)),
            ("forecast_resume", dict(resumed_from_step=0)),
            ("forecast_report", dict(validation=.81)),
            ("masked_gpt_resume", dict(valid_tokens=121)),
            ("starter_train", dict(devices=["mps"])),
            ("starter_train", dict(trainer_version="source")),
        ]:
            with self.subTest(command=label, edits=edits):
                trial = deepcopy(original)
                row = trial["calls"][label]["result"]
                row.update(edits)
                if "sha256" in row:
                    seal(row)
                with self.assertRaises(ValueError):
                    cli.check(seal(trial))
        trial = deepcopy(original)
        trial["calls"]["doctor"]["result"]["checks"]["training"]["resumed_vs_cpu"]["max_optimizer_difference"] = .1
        with self.assertRaises(ValueError):
            cli.check(seal(trial))
        trial = deepcopy(original)
        trial["calls"]["forecast_train"]["wall_s"] = .01
        with self.assertRaises(ValueError):
            cli.check(seal(trial))

    def test_invalid_device_rejected_before_commands(self):
        for device in ("auto", "cuda", "cuda:128", "cuda:00", "cpu:0"):
            with self.assertRaises(ValueError):
                list(cli._schedule(device, False))

    def test_measure_invokes_installed_binary_in_separate_directory(self):
        data = fixture()
        sequence = iter(cli._schedule("cpu", True))
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / ("forest-p.exe" if cli.os.name == "nt" else "forest-p")
            binary.touch()

            def launch(args, *, cwd, env, **kwargs):
                label, expected = next(sequence)
                self.assertEqual(args, [str(binary), *expected])
                self.assertNotIn("PYTHONPATH", env)
                self.assertFalse(cwd.is_relative_to(cli.ROOT))
                self.assertTrue((cwd / "masked_gpt.py").is_file())
                result = data["calls"][label]["result"]
                text = result if label == "version" else json.dumps(result)
                if label == "init":
                    (cwd / "starter.py").write_bytes((cli.ROOT / "python/forest_p/_starter.py").read_bytes())
                if "--output" in args:
                    (cwd / args[-1]).write_text(text, encoding="utf-8")
                return CompletedProcess(args, 0, stdout=text.encode())

            with patch.object(cli.sysconfig, "get_path", return_value=tmp), \
                    patch.object(cli.metadata, "version", return_value=data["trainer_version"]), \
                    patch.object(cli.subprocess, "run", side_effect=launch), \
                    patch.object(cli, "perf_counter", side_effect=map(float, range(24))):
                self.assertEqual(cli.measure("cpu", True), data)
