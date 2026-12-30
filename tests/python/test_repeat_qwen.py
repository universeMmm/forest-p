"""Exercise the multi-seed example with a local random Qwen2 and word-level tokenizer."""

from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "peft", "transformers")), "needs forest-p[lora]")
class RepeatQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.model_dir = cls.root / "model"
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                             tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(123)
            Qwen2ForCausalLM(config).save_pretrained(cls.model_dir, safe_serialization=True)
        vocab = ["[PAD]", "[UNK]", "[EOS]", "elm", "ash", "oak"]
        backend = Tokenizer(WordLevel({v: i for i, v in enumerate(vocab)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                eos_token="[EOS]").save_pretrained(cls.model_dir)
        (cls.root / "train.txt").write_text("elm oak\nash\noak ash elm\nelm\nash ash ash\n", encoding="utf-8")
        (cls.root / "valid.txt").write_text("oak\nash elm\n", encoding="utf-8")

    def command(self, output, *seeds):
        return ["--model-dir", str(self.model_dir), "--device", "cpu", "--output", str(output),
                "--train", str(self.root / "train.txt"), "--validation", str(self.root / "valid.txt"),
                "--seeds", *map(str, seeds)]

    def test_two_fresh_jobs_replay_in_reverse_order_and_reload_both_exports(self):
        from examples import repeat_qwen
        from peft import PeftModel
        from transformers import Qwen2ForCausalLM

        out = self.root / "first"
        stream = StringIO()
        with redirect_stdout(stream):
            repeat_qwen.main(self.command(out, 51, 52) + ["--reuse-base"])
        report = json.loads(stream.getvalue())
        self.assertEqual(report, json.loads((out / "report.json").read_bytes()))
        self.assertEqual((report["base_loads"], report["tokenizer_loads"]), (1, 1))
        self.assertEqual(report["validation_tokens"], 3)
        runs = report["runs"]
        self.assertEqual([r["seed"] for r in runs], [51, 52])
        self.assertEqual(runs[0]["frozen_sha256"], runs[1]["frozen_sha256"])
        self.assertEqual(runs[0]["validation_before"], runs[1]["validation_before"])
        self.assertNotEqual(runs[0]["initial_adapter_sha256"], runs[1]["initial_adapter_sha256"])
        for run in runs:
            self.assertTrue(run["frozen_verified"])
            self.assertNotEqual(run["initial_adapter_sha256"], run["adapter_sha256"])
            self.assertEqual((run["optimizer_steps"], run["valid_tokens"]), (2, 7))
            self.assertTrue(math.isfinite(run["validation_before"]) and math.isfinite(run["validation_after"]))
            folder = out / run["adapter_dir"]
            self.assertEqual(folder.name, f"seed-{run['seed']}")
            weights = (folder / "adapter_model.safetensors").read_bytes()
            self.assertEqual(sha256(weights).hexdigest(), run["export"]["sha256"])
            base = Qwen2ForCausalLM.from_pretrained(self.model_dir, local_files_only=True, use_safetensors=True)
            model = PeftModel.from_pretrained(base, folder, local_files_only=True, is_trainable=True)
            self.assertEqual(model.peft_config["default"].r, 8)
            self.assertEqual(set(model.peft_config["default"].target_modules), {"q_proj", "v_proj"})
            self.assertEqual(repeat_qwen.parameter_digest(model, True), run["adapter_sha256"])
            self.assertEqual(repeat_qwen.parameter_digest(model, False), run["frozen_sha256"])
        reverse = repeat_qwen.train(repeat_qwen.parse_args(self.command(self.root / "reverse", 52, 51)))
        self.assertEqual((reverse["base_loads"], reverse["tokenizer_loads"]), (2, 1))
        self.assertTrue(report["reuse_base"])
        self.assertFalse(reverse["reuse_base"])
        for first, replay in zip(runs, reversed(reverse["runs"]), strict=True):
            for key in ("seed", "training_losses", "validation_after", "initial_adapter_sha256", "adapter_sha256"):
                self.assertEqual(first[key], replay[key])

    def test_reject_invalid_seeds_or_destination_before_loading(self):
        from examples import repeat_qwen

        out = self.root / "invalid"
        with patch.object(repeat_qwen, "QwenLoRAFactory") as factory:
            for seeds in ((1,), (1, 2, 1), (-1, 5), (1, 1 << 64), (1, (1 << 32) + 1)):
                with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                    repeat_qwen.train(repeat_qwen.parse_args(self.command(out, *seeds)))
            self.assertFalse(out.exists())
            out.mkdir()
            saved = out / "report.json"
            saved.write_bytes(b"previous result")
            with self.assertRaises(FileExistsError):
                repeat_qwen.train(repeat_qwen.parse_args(self.command(out, 3, 4)))
            self.assertEqual(saved.read_bytes(), b"previous result")
            factory.assert_not_called()

    def test_second_job_validation_failure_leaves_no_partial_result(self):
        from examples import repeat_qwen

        out = self.root / "failed"
        args = repeat_qwen.parse_args(["--model-dir", str(self.model_dir), "--output", str(out), "--steps", "1"])
        self.assertTrue(args.train.is_file() and args.validation.is_file())
        original = repeat_qwen.causal_lm_loss

        def fail_second(model, batch):
            loss, count = original(model, batch)
            if export.call_count and not model.training:
                loss = loss * float("nan")
            return loss, count

        with patch.object(repeat_qwen, "export_qv_adapter", wraps=repeat_qwen.export_qv_adapter) as export, \
                patch.object(repeat_qwen, "causal_lm_loss", fail_second), \
                self.assertRaisesRegex(ValueError, "non-finite validation"):
            repeat_qwen.train(args)
        export.assert_called_once()
        self.assertFalse(out.exists())
