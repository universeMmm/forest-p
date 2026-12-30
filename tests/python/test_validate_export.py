"""Offline replay and subprocess boundaries for the installed export benchmark."""

from copy import deepcopy
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_export as exports
if __package__:
    from .test_validate_cli import fixture as cli_fixture, seal
else:
    from test_validate_cli import fixture as cli_fixture, seal


def fixture(hf=True):
    base = cli_fixture(hf)
    calls = {}
    for name in exports._schedule("cpu", hf):
        prefix = base["calls"][name + "_train"]
        resume = base["calls"][name + "_resume"]
        full = deepcopy(resume)
        full["result"].update(command="train", resumed_from_step=0, selection=prefix["result"]["selection"])
        reload = dict(max_state_difference=0., max_output_difference=0.)
        calls[name + "_prefix"] = prefix
        for label, row in (("full", full), ("resume", resume)):
            info = dict(bytes=4096, tensors=16, sha256=("a" if label == "full" else "b") * 64)
            row["result"]["export"] = dict(info, format="state_dict")
            row["result"]["export_seconds"] = .1
            seal(row["result"])
            calls[name + "_" + label] = row
            shape = [7, 2] if name == "forecast" else [5, 12, 64]
            reload[label] = dict(info, validation=row["result"]["validation"], output_shape=shape)
        calls[name + "_reload"] = dict(wall_s=1., result=reload)
    record = dict(protocol=exports.PROTOCOL, device="cpu", trainer_version=base["trainer_version"],
                  hf=hf, passed=True, calls=calls)
    record["summary"] = exports._summary(record)
    return seal(record)


class ExportTrialTests(unittest.TestCase):
    def test_standard_library_replay(self):
        for hf in (False, True):
            trial = fixture(hf)
            self.assertEqual(exports.check(exports._loads(json.dumps(trial))), trial)
            self.assertEqual(trial["summary"]["total_wall_s"], 8 if hf else 4)
            self.assertEqual(trial["summary"]["recipes"]["forecast"]["max_state_difference"], 0.)

    def test_reject_inconsistent_receipts_even_if_digest_recomputed(self):
        for label, delta in (
            ("forecast_full", dict(devices=["mps"])),
            ("forecast_full", dict(export_seconds=3.)),
            ("forecast_prefix", dict(quality_ok=False)),
            ("forecast_resume", dict(resumed_from_step=1)),
            ("masked_gpt_resume", dict(valid_tokens=123)),
            ("forecast_reload", dict(max_output_difference=.01)),
            ("forecast_reload", dict(max_state_difference=-.1)),
        ):
            with self.subTest(label=label, delta=delta):
                data = fixture()
                row = data["calls"][label]["result"]
                row.update(delta)
                if "sha256" in row:
                    seal(row)
                with self.assertRaises(ValueError):
                    exports.check(seal(data))
        for delta in (dict(validation=50.), dict(sha256="0" * 64), dict(bytes=1), dict(output_shape=[7])):
            data = fixture()
            data["calls"]["forecast_reload"]["result"]["resume"].update(delta)
            with self.assertRaises(ValueError):
                exports.check(seal(data))
        data = fixture()
        data["calls"]["forecast_full"]["wall_s"] += 1
        with self.assertRaises(ValueError):
            exports.check(seal(data))

    def test_inference_directory_contains_only_recipe_and_exports(self):
        data = fixture(False)
        sequence = iter(("full", "prefix", "resume", "reload"))
        with TemporaryDirectory() as tmp:
            binary = "forest-p.exe" if exports.os.name == "nt" else "forest-p"
            (Path(tmp) / binary).touch()

            def launch(args, *, cwd, env, **kwargs):
                key = next(sequence)
                self.assertFalse(cwd.is_relative_to(exports.ROOT))
                self.assertNotIn("PYTHONPATH", env)
                if key == "reload":
                    self.assertEqual(set(p.name for p in cwd.iterdir()), {"forecast.py", "full.pt", "resume.pt"})
                    self.assertEqual(args[-2:], ["--reload", "forecast"])
                elif key == "prefix":
                    self.assertIn("--checkpoint-dir", args)
                    (cwd / "run").mkdir()
                else:
                    self.assertEqual(args[args.index("--export-weights") + 1], key + ".pt")
                    self.assertEqual("--device" in args, key == "full")
                    (cwd / (key + ".pt")).touch()
                stdout = json.dumps(data["calls"]["forecast_" + key]["result"]).encode()
                return CompletedProcess(args, 0, stdout=stdout)

            with patch.object(exports.sysconfig, "get_path", return_value=tmp), \
                    patch.object(exports.metadata, "version", return_value=data["trainer_version"]), \
                    patch.object(exports.subprocess, "run", side_effect=launch), \
                    patch.object(exports, "perf_counter", side_effect=map(float, range(8))):
                self.assertEqual(exports.measure("cpu", False), data)
