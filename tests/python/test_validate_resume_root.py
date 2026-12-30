"""The installed recovery receipt must bind the masked step, replay and rejected launches."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import validate_resume_root as gate


class RecoveryReceiptTests(unittest.TestCase):
    def setUp(self):
        def result(cursor):
            recovery = dict(initial_ranks=2, executed_steps=5-cursor, batch_size=8, checkpoint_interval=2,
                            samples_by_rank=[32], retired_samples_by_rank=[8])
            return dict(source="manual", quality_ok=True, resumed_from_step=cursor, steps=5, optimizer_steps=4,
                        valid_tokens=26, validation=.98983556, recovery=recovery)

        row = dict(device="cpu", fault=dict(initial_ranks=2, committed_step=2, helper_interrupted=True, device="cpu"),
                   exit_codes=dict(wrong_host=1, supervised=1), unchanged=True, export_verified=True,
                   weights_sha256="f"*64, resume=result(2), repeat=result(5),
                   reference=dict(quality_ok=True, scheduler_epoch=4, parameter_gap=0., momentum_gap=0.,
                                  validation_gap=0., step_loss_gap=0.),
                   seconds=dict(fault=2., wrong_host=1., supervised=1., resume=1., repeat=.7, report=.3))
        self.data = dict(kind="resume-root-v1", package=gate.VERSION, passed=True, wheel_sha256="a"*64,
                         scripts=gate._sources(False), trials=[row], qwen=[])

    def verify(self, data):
        return gate.verify(dict(data, sha256=gate._digest(data)))

    def test_full_receipt_and_source_binding(self):
        summary = self.verify(self.data)
        self.assertEqual(summary["trials"][0]["repeat_seconds"], .7)
        with self.assertRaises(ValueError):
            gate.verify(dict(self.data, sha256="0"*64))
        with self.assertRaises(ValueError):
            self.verify(dict(self.data, scripts={}))
        with self.assertRaises(ValueError):
            self.verify(dict(self.data, trials=self.data["trials"]*2))

    def test_semantic_corruption_even_when_checksum_is_recomputed(self):
        for path, value in [("fault.committed_step", 3), ("fault.helper_interrupted", 1),
                            ("resume.recovery.retired_samples_by_rank", [9]), ("resume.resumed_from_step", 1),
                            ("resume.optimizer_steps", 5), ("resume.source", "checkpoint"),
                            ("repeat.recovery.executed_steps", 1), ("repeat.validation", 1.),
                            ("reference.momentum_gap", 1.), ("reference.scheduler_epoch", 5),
                            ("exit_codes.supervised", 0), ("seconds.resume", -1.), ("export_verified", False)]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                data = deepcopy(self.data)
                row = data["trials"][0]
                *keys, field = path.split(".")
                for key in keys:
                    row = row[key]
                row[field] = value
                self.verify(data)


class RecoveryInstallTests(unittest.TestCase):
    def test_installed_package_through_symlink_and_outside_environment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            real, alias = root / "venv", root / "alias"
            package = real / "lib/forest_p"
            package.mkdir(parents=True)
            module = package / "__init__.py"
            module.write_bytes(b"# installed")
            wheel = root / f"forest_p-{gate.VERSION}-py3-none-any.whl"
            with ZipFile(wheel, "w") as archive:
                archive.write(module, "forest_p/__init__.py")
            try:
                alias.symlink_to(real, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks unavailable")
            with patch.dict(sys.modules, {"forest_p": SimpleNamespace(__file__=str(module))}), \
                    patch.object(gate, "version", return_value=gate.VERSION):
                with patch.object(sys, "prefix", str(alias)):
                    self.assertEqual(gate._installed(wheel), gate.sha256(wheel.read_bytes()).hexdigest())
                with patch.object(sys, "prefix", str(root / "different")):
                    with self.assertRaisesRegex(ValueError, "Install"):
                        gate._installed(wheel)


class QwenRecoveryReceiptTests(unittest.TestCase):
    def test_all_three_historical_comparisons_are_required(self):
        from benchmarks import resume_root_qwen as qwen

        rows = [dict(qwen._expected(t), elapsed_seconds=1.) for t in qwen._trials()]
        self.assertEqual(qwen.verify(rows)["trials"], 3)
        for field, value in (("config_matches", False), ("trajectory_sha256", "0"*64),
                             ("adapter_sha256", "0"*64), ("validation_loss", 0.),
                             ("elapsed_seconds", float("inf")), ("valid_tokens", 0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                qwen.verify([dict(rows[0], **{field: value}), *rows[1:]])
        with self.assertRaises(ValueError):
            qwen.verify(rows[:2])
