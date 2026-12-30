"""Export boundaries for trusted local recipes and offline receipt verification."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.__main__ import main
from forest_p._cli_training import _digest, report
from forest_p.training import export_weights


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires PyTorch FileStore")
class ExportCliTests(unittest.TestCase):
    def cli(self, *args, fails=False):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(map(str, args)))
        self.assertEqual(code, int(fails), err.getvalue())
        if fails:
            self.assertEqual(out.getvalue(), "")
            return json.loads(err.getvalue().splitlines()[-1])["message"]
        return json.loads(out.getvalue())

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "custom.py"
        self.cli("init", self.script)
        self.weights = self.root / "weights.pt"
        self.output = self.root / "training.json"
        self.folder = self.root / "runs"

    def append(self, text):
        with self.script.open("a", encoding="utf-8") as f:
            f.write("\n" + text + "\n")

    def test_full_and_resumed_weights_are_reusable_without_optimizer(self):
        reference = self.root / "full.pt"
        self.cli("train", self.script, "--device", "cpu", "--export-weights", reference)
        args = ["--checkpoint-dir", self.folder, "--require-check"]
        self.cli("train", self.script, "--device", "cpu", *args, "--steps", 2)
        receipt = self.cli("resume", self.script, *args, "--steps", 4,
                           "--export-weights", self.weights, "--output", self.output)
        self.assertTrue(receipt["quality_ok"])
        self.assertEqual(receipt["resumed_from_step"], 2)
        self.assertEqual(receipt["export"], dict(format="state_dict", tensors=2,
                         bytes=self.weights.stat().st_size, sha256=sha256(self.weights.read_bytes()).hexdigest()))
        left = torch.load(reference, map_location="cpu", weights_only=True)
        right = torch.load(self.weights, map_location="cpu", weights_only=True)
        self.assertEqual(set(right), {"weight", "bias"})
        net = torch.nn.Linear(2, 1)
        net.load_state_dict(right, strict=True)
        for key in left:
            self.assertTrue(torch.equal(left[key], right[key]))
        second = self.root / "python.pt"
        self.assertEqual(export_weights(net, second)["tensors"], 2)
        self.append("raise AssertionError('report must not import the script')")
        with patch.object(torch, "load", side_effect=AssertionError("receipt verification must not load tensors")):
            self.assertIsNone(self.cli("report", self.output)["export_verified"])
            row = self.cli("report", self.output, "--verify-export", self.weights)
            self.assertIs(row["export_verified"], True)
            self.assertEqual(row["export"], receipt["export"])

    def test_corruption_and_inconsistent_metadata(self):
        row = self.cli("train", self.script, "--device", "cpu", "--export-weights", self.weights,
                       "--output", self.output)
        data = self.weights.read_bytes()
        self.weights.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        self.cli("report", self.output, "--verify-export", self.weights, fails=True)
        self.weights.write_bytes(data)
        for field, bad in (("format", "pickle"), ("tensors", False), ("bytes", 0), ("sha256", "abc")):
            wrong = dict(row, export=dict(row["export"], **{field: bad}))
            wrong.pop("sha256")
            self.output.write_text(json.dumps(dict(wrong, sha256=_digest(wrong))))
            with self.assertRaises(ValueError):
                report(self.output, verify_export=self.weights)

    def test_unchanged_plain_receipts_never_claim_export(self):
        self.cli("train", self.script, "--device", "cpu", "--output", self.output)
        self.assertNotIn("export", report(self.output))
        self.cli("report", self.output, "--verify-export", self.weights, fails=True)

    def test_failed_quality_check_publishes_neither_weights_nor_receipt(self):
        self.append("def compare(result, job): return {'quality_ok': False}")
        self.cli("train", self.script, "--device", "cpu", "--output", self.output,
                 "--export-weights", self.weights, fails=True)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.weights.exists())

    def test_preflight_rejects_conflicts_before_import(self):
        self.append("raise AssertionError('unexpected recipe import')")
        for args in (["--export-weights", self.script], ["--export-adapter", self.root],
                     ["--output", self.weights, "--export-weights", self.weights],
                     ["--checkpoint-dir", self.folder, "--export-adapter", self.folder],
                     ["--export-weights", self.folder / "weights.pt"], ["--omit-frozen"]):
            self.assertNotIn("unexpected recipe import", self.cli("train", self.script, *args, fails=True))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["train", str(self.script), "--export-weights", "a", "--export-adapter", "b"])

    def test_changed_external_data_revision_blocks_resume(self):
        data = self.root / "data.txt"
        data.write_text("A")
        self.append("from pathlib import Path\ndef workload_revision(job):\n"
                    "    return Path(__file__).with_name('data.txt').read_text()")
        args = ["--checkpoint-dir", self.folder]
        row = self.cli("train", self.script, "--device", "cpu", "--steps", 2, *args)
        self.assertEqual(row["revision_sha256"], sha256(b"A").hexdigest())
        data.write_text("B")
        self.cli("resume", self.script, *args, "--export-weights", self.weights, fails=True)
        self.assertFalse(self.weights.exists())
        data.write_text("A")
        resumed = self.cli("resume", self.script, *args, "--export-weights", self.weights)
        self.assertTrue(resumed["quality_ok"])

    def test_empty_revision_and_unfrozen_compact_mode_rejected(self):
        self.cli("train", self.script, "--checkpoint-dir", self.folder, "--omit-frozen", fails=True)
        self.assertFalse(self.folder.exists())
        self.append("def workload_revision(job): return ' '")
        self.cli("plan", self.script, fails=True)

