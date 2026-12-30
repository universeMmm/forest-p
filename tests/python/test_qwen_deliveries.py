"""Exercise delivery receipt and inference checks without a model or PyTorch."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.check_qwen_deliveries import CONFIG, WEIGHTS, _result, discover
from benchmarks.check_qwen_macs import DEFAULT, _load


class DeliveryChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trial = _load(DEFAULT)["trials"][0]
        self.seed = self.trial["seed"]
        self.folder = self.make_delivery("learn")

    def make_delivery(self, group, label="single_a", **extra):
        report = self.trial["runs"][label]["report"].copy()
        folder = self.root / group / f"seed-{self.seed}"
        adapter = folder / "adapter"
        adapter.mkdir(parents=True)
        config = dict(base_model_name_or_path=str(self.root / group), inference_mode=True, peft_type="LORA",
                      task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], **extra)
        content = json.dumps(config).encode()
        (adapter / CONFIG).write_bytes(content)
        (adapter / WEIGHTS).write_bytes(b"test")
        report["adapter_export"] = dict(parameter_count=540672, tensor_count=96, bytes=4,
                                        sha256=sha256(b"test").hexdigest(), config_sha256=sha256(content).hexdigest())
        (folder / "report.json").write_text(json.dumps(report))
        return folder

    def test_all_reports_checked_including_repeated_seeds(self):
        self.make_delivery("joint", "pair")
        self.make_delivery("remote", "single_b")
        self.assertEqual(len(discover(self.root, 3)), 3)
        with self.assertRaisesRegex(ValueError, "count"):
            discover(self.root, 4)

    def test_missing_directory_not_silently_skipped(self):
        (self.root / "controls" / "seed-1").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            discover(self.root)

    def test_wrong_seed(self):
        self.folder.rename(self.folder.with_name(f"seed-{self.seed+1}"))
        with self.assertRaisesRegex(ValueError, "seed"):
            discover(self.root)

    def test_changed_export_bytes(self):
        for file in (CONFIG, WEIGHTS):
            path = self.folder / "adapter" / file
            original = path.read_bytes()
            path.write_bytes(original[::-1])
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "receipt"):
                discover(self.root)
            path.write_bytes(original)

    def test_missing_weights_or_extra_files(self):
        adapter = self.folder / "adapter"
        (adapter / "unexpected.bin").touch()
        with self.assertRaisesRegex(ValueError, "files"):
            discover(self.root)
        (adapter / "unexpected.bin").unlink()
        (adapter / WEIGHTS).unlink()
        with self.assertRaisesRegex(ValueError, "files"):
            discover(self.root)

    def test_different_peft_settings(self):
        self.make_delivery("other", use_dora=True)
        with self.assertRaisesRegex(ValueError, "configurations"):
            discover(self.root)

    def test_reloaded_parameters_tokens_and_loss(self):
        (adapter, report, export, _), = discover(self.root)
        digest, loss = report["workers"][0]["adapter_sha256"], report["validation_loss"]
        result = _result(self.root, adapter, report, export, digest, loss + 1.e-6, 375)
        self.assertEqual(result["path"], f"learn/seed-{self.seed}/adapter")
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertAlmostEqual(result["gap"], 1.e-6)
        for fields in [(digest, loss, 374), (digest, loss + .00021, 375),
                       ("0" * 64, loss, 375), (digest, float("nan"), 375)]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                _result(self.root, adapter, report, export, *fields)
