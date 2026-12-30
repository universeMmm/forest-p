"""Offline platform coverage is derived from completed runs for one pinned wheel."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import check_platform_receipts as audit


WHEEL = dict(version="0.5.0.dev25", modules=103, sha256="a" * 64, extensions=[])


def receipt(os="darwin", device="mps", model="bert"):
    def run(target, steps=5, cursor=None, validation=1.):
        return dict(device=target, steps=steps, resumed_from_step=cursor, loss=1.2, validation=validation)
    data = dict(passed=True, stage="complete", device=device, tolerance=.0002,
                installation=dict(platform=os, torch="2.8.0", python="3.13.0", modules=WHEEL["modules"],
                                  forest_p=WHEEL["version"], wheel_sha256=WHEEL["sha256"]),
                runs=dict(cpu_reference=run("cpu"), target=run(device), checkpoint=run(device, 2, 0, 1.5),
                          resume=run(device, 5, 2)), max_abs_difference=dict(loss=0., validation=0.),
                checkpoint_preflight="passed", verified_checkpoint_steps=[2, 4, 5])
    if model:
        data["installation"]["transformers"] = "4.57.1"
        data["hf"] = dict(status="passed", model=model, steps=2, valid_targets=10 if model == "bert" else 38,
                          validation_loss=.5, device=device + ":0" if device == "mps" else device)
    else:
        data["hf"] = dict(status="skipped", reason="not_requested")
    if device.startswith("cuda:"):
        data["cuda"] = dict(available=True, device_count=2, compute_capability=[8, 9],
                            torch_cuda_version="12.8", extension_required=False, extension_loaded=False,
                            device_supported=False)
    return data


class PlatformReceiptTests(unittest.TestCase):
    def test_distinct_coverage_and_explicit_hf_skips(self):
        cpu, mps = receipt(device="cpu", model=None), receipt()
        data = [cpu, mps, deepcopy(mps)]
        before = deepcopy(data)
        result = audit.summarize(data, WHEEL, require=["darwin/cpu", "darwin/mps", "linux/cuda"], hf="bert")
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing_hf"], ["darwin/cpu"])
        self.assertEqual(result["missing_targets"], ["linux/cuda"])
        self.assertEqual(result["coverage"]["darwin/mps"]["receipts"], 2)
        self.assertEqual(result["coverage"]["darwin/mps"]["models"], ["bert"])
        self.assertEqual(len(result["coverage"]), 2)
        self.assertEqual(before, data)
        cpu["installation"]["transformers"] = None
        cpu["hf"].update(reason="transformers_not_installed", model="bert")
        self.assertTrue(audit.summarize(data, WHEEL)["passed"])
        self.assertFalse(audit.summarize(data, WHEEL, hf="bert")["passed"])
        self.assertTrue(audit.summarize(data, WHEEL, require=["darwin/mps"], hf="bert")["passed"])

    def test_missing_evidence_and_spoofed_tolerance_fail_closed(self):
        d = receipt()
        for obj, field, value in (
                (d, "passed", 1), (d, "stage", "resume"), (d, "tolerance", .01),
                (d["installation"], "wheel_sha256", "b" * 64), (d["installation"], "forest_p", "0.4.0"),
                (d["installation"], "modules", 5), (d["installation"], "platform", "win32"),
                (d["installation"], "torch", "2.8.0+tag"), (d["installation"], "python", "3.9.0"),
                (d["hf"], "reason", "transformers_not_installed"),
                (d["runs"]["cpu_reference"], "device", "mps"),
                (d["runs"]["resume"], "resumed_from_step", 2.0), (d["runs"]["resume"], "loss", 1.3),
                (d["runs"]["target"], "validation", float("nan")), (d["runs"]["checkpoint"], "validation", .8),
                (d["runs"]["checkpoint"], "resumed_from_step", False), (d["hf"], "valid_targets", 38),
                (d["hf"], "device", "cpu"), (d["hf"], "steps", 3), (d["hf"], "validation_loss", -1),
                (d, "verified_checkpoint_steps", [2, 5]), (d["max_abs_difference"], "validation", .0001)):
            with self.subTest(field=field), patch.dict(obj, {field: value}), self.assertRaises(ValueError):
                audit.summarize([d], WHEEL)
        del d["installation"]["wheel_sha256"]
        with self.assertRaisesRegex(ValueError, "digest"):
            audit.summarize([d], WHEEL)
        with self.assertRaises(ValueError):
            audit.summarize([], WHEEL)

    def test_synthetic_cuda_requires_a_valid_preflight_and_matching_extension(self):
        row = receipt("win32", "cuda:1", "qwen2")
        result = audit.summarize([row], WHEEL, require=["win32/cuda"], hf="qwen2")
        self.assertTrue(result["passed"])
        for key, bad in (("device_count", 1), ("available", False), ("compute_capability", [True, 0]),
                         ("torch_cuda_version", None), ("extension_required", True), ("device_supported", True)):
            with self.subTest(key=key), patch.dict(row["cuda"], {key: bad}), self.assertRaises(ValueError):
                audit.summarize([row], WHEEL)
        with patch.dict(row["cuda"], extension_loaded=True, device_supported=True), self.assertRaises(ValueError):
            audit.summarize([row], WHEEL)
        native = dict(WHEEL, extensions=["_C"], wheel="forest_p-0.5-cp313-cp313-win_amd64.whl",
                      cuda_build=dict(arch_list="8.0;8.6+PTX", torch_version="2.8.0+cu128", cuda_version="12.8"))
        with self.assertRaises(ValueError):
            audit.summarize([row], native)
        row["cuda"].update(extension_required=True, extension_loaded=True, device_supported=True)
        self.assertTrue(audit.summarize([row], native)["passed"])
        for key, bad in (("arch_list", "8.0;8.6"), ("cuda_version", "12.7"), ("torch_version", "2.7.0")):
            with patch.dict(native["cuda_build"], {key: bad}), self.assertRaises(ValueError):
                audit.summarize([row], native)
        for name in ("x-cp313-cp313-macosx_11_0_arm64.whl", "x-cp312-cp312-win_amd64.whl"):
            with patch.dict(native, wheel=name), self.assertRaises(ValueError):
                audit.summarize([row], native)

    def test_cli_exits_nonzero_for_missing_target_or_duplicate_json_keys(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "check_wheel", return_value=WHEEL):
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(receipt()))
            args = ["--wheel", "sample.whl", str(path)]
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(audit.main(args), 0)
            self.assertNotIn(tmp, out.getvalue())
            with redirect_stdout(StringIO()):
                self.assertEqual(audit.main([*args, "--require", "linux/cuda"]), 1)
            path.write_text('{"passed":false,"passed":true}')
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stopped:
                audit.main(args)
            self.assertEqual(stopped.exception.code, 2)
