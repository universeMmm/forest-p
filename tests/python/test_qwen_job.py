"""The CLI Qwen recipe must work with an offline miniature model and tokenizer."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "peft", "transformers")), "needs forest-p[lora]")
class QwenJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from examples import qwen_job

        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name) / "qwen"
        cls.recipe = qwen_job
        cfg = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=24,
                          tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(179)
            Qwen2ForCausalLM(cfg).save_pretrained(cls.base, safe_serialization=True)
        vocab = ["[PAD]", "[UNK]", "[EOS]", "An", "oak", "grows", "near", "the", "trees", "The", "stream", "."]
        backend = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                eos_token="[EOS]").save_pretrained(cls.base)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, FOREST_P_QWEN_DIR=str(self.base), HF_HUB_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)

    def test_resume_and_reload_on_new_base(self):
        from forest_p.hf import export_qv_adapter
        from forest_p.training import Checkpoints

        job = self.recipe.make_job()
        key = self.recipe.workload_revision(job)
        ckpt = Checkpoints(self.root / "run", key, omit_frozen=True)
        first = replace(job, steps=2, checkpoints=ckpt).run(device="cpu")
        prefix = self.recipe.compare(first, replace(job, steps=2))
        resumed = replace(job, checkpoints=replace(ckpt, resume=True)).run(device="cpu")
        self.assertEqual(resumed.report["resumed_from_step"], 2)
        final = self.recipe.compare(resumed, job)
        self.assertEqual(prefix["frozen_sha256"], final["frozen_sha256"])
        self.assertNotEqual(prefix["adapter_sha256"], final["adapter_sha256"])
        continuous = job.run(device="cpu")
        self.assertEqual(final, self.recipe.compare(continuous, job))
        self.assertEqual(resumed.validation, continuous.validation)
        folder = self.root / "adapter"
        output = export_qv_adapter(resumed.model, folder)
        self.assertEqual(output["parameter_count"], final["adapter_parameters"])
        self.assertEqual(output["tensor_count"], 4)
        loaded = self.recipe.reload_validation(folder)
        self.assertAlmostEqual(loaded.pop("validation"), resumed.validation, places=6)
        self.assertEqual(loaded, {k: final[k] for k in loaded})

    def test_reload_both_seeds_from_one_experiment_receipt(self):
        from examples.verify_qwen_experiments import verify
        from forest_p.__main__ import main

        models, receipt = self.root / "models", self.root / "pair.json"
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
            status = main(["experiments", str(self.recipe.__file__), "--seeds", "50501", "50502",
                           "--workload", "mini-v1", "--history-dir", str(self.root / "history"), "--run", "cpu",
                           "--export", "adapter", "--export-dir", str(models), "--output", str(receipt)])
        self.assertEqual(status, 0, err.getvalue())
        info = verify(receipt, models)
        first, second = info["tasks"]
        self.assertEqual(first["frozen_sha256"], second["frozen_sha256"])
        self.assertNotEqual(first["adapter_sha256"], second["adapter_sha256"])
        self.assertLessEqual(max(row["validation_difference"] for row in info["tasks"]), .0002)
        with patch.object(self.recipe, "VALID", ("The owl flies.",)):
            with self.assertRaisesRegex(ValueError, "revision"):
                verify(receipt, models)

    def test_cli_resume_and_recheck_portable_adapter(self):
        from forest_p.__main__ import main

        script = self.root / "qwen_job.py"
        shutil.copyfile(self.recipe.__file__, script)
        adapter, receipt = self.root / "adapter", self.root / "result.json"
        checkpoint = self.root / "checkpoints"
        common = [str(script), "--checkpoint-dir", str(checkpoint), "--omit-frozen", "--require-check"]

        def cli(*args):
            with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                status = main(list(args))
            self.assertEqual(status, 0, err.getvalue())
            return json.loads(out.getvalue())

        prefix = cli("train", *common, "--device", "cpu", "--steps", "2")
        result = cli("resume", *common, "--steps", "4", "--export-adapter", str(adapter),
                     "--output", str(receipt))
        self.assertTrue(prefix["omit_frozen"] and result["omit_frozen"])
        self.assertEqual(result["selection"]["source"], "checkpoint")
        self.assertEqual(result["resumed_from_step"], 2)
        self.assertEqual(result["export"]["format"], "peft_qv")
        self.assertEqual(result["export"]["parameter_count"], result["check"]["adapter_parameters"])
        self.assertEqual(prefix["revision_sha256"], result["revision_sha256"])
        self.assertEqual(prefix["check"]["frozen_sha256"], result["check"]["frozen_sha256"])
        config = adapter / "adapter_config.json"
        self.assertNotIn(str(self.base), config.read_text())
        self.assertNotIn(str(self.base), receipt.read_text())
        shutil.rmtree(checkpoint)
        args = [str(script), str(adapter), "--receipt", str(receipt)]
        with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
            self.recipe.main()
        replay = json.loads(out.getvalue())
        self.assertTrue(replay["passed"])
        self.assertEqual(replay["validation_difference"], 0)
        self.assertEqual(replay["adapter_sha256"], result["check"]["adapter_sha256"])
        for file in (config, adapter / "adapter_model.safetensors"):
            content = file.read_bytes()
            file.write_bytes(content + b" ")
            with patch("sys.argv", args), self.assertRaises(ValueError):
                self.recipe.main()
            file.write_bytes(content)

    def test_reject_changed_base_and_token_counts(self):
        import torch

        job = self.recipe.make_job()
        result = job.run(device="cpu")
        result.report["history"][0]["valid_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "token counts"):
            self.recipe.compare(result, job)
        result.report["history"][0]["valid_tokens"] -= 1
        with torch.no_grad():
            next(p for p in result.model.parameters() if not p.requires_grad).add_(1)
        with self.assertRaisesRegex(ValueError, "Frozen parameters"):
            self.recipe.compare(result, job)

    def test_reject_incomplete_adapter(self):
        from forest_p.hf import export_qv_adapter
        from safetensors.torch import load_file, save_file

        folder = self.root / "adapter"
        job = self.recipe.make_job()
        export_qv_adapter(job.run(device="cpu").model, folder)
        weights = folder / "adapter_model.safetensors"
        saved = {k: v.clone() for k, v in load_file(weights).items()}
        saved.popitem()
        save_file(saved, weights, metadata={"format": "pt"})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.recipe.reload_validation(folder)

    def test_revision_is_relocatable_but_changes_with_inputs_or_config(self):
        job = self.recipe.make_job()
        original = self.recipe.workload_revision(job)
        duplicate = self.root / "copy"
        shutil.copytree(self.base, duplicate)
        with patch.dict(os.environ, FOREST_P_QWEN_DIR=str(duplicate)):
            self.assertEqual(original, self.recipe.workload_revision(self.recipe.make_job()))
        with patch.object(self.recipe, "LR", .003):
            self.assertNotEqual(original, self.recipe.workload_revision(job))
        for part in (job.batch.train, job.batch.valid):
            part["input_ids"][0, 0] += 1
            self.assertNotEqual(original, self.recipe.workload_revision(job))
            part["input_ids"][0, 0] -= 1

    def test_missing_directory_or_safetensors_rejected(self):
        for folder in ("", str(self.root)):
            with patch.dict(os.environ, FOREST_P_QWEN_DIR=folder), self.assertRaises(ValueError):
                self.recipe.make_job()
