"""Verify that reusing a local Qwen2 checkpoint cannot carry a prior job into the next."""
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forest_p.hf import QwenLoRAFactory, causal_lm_loss
from forest_p.training import TrainingJob


class QwenFactoryInputTests(unittest.TestCase):
    def test_reject_implicit_peft_redirect_before_loading(self):
        with TemporaryDirectory() as tmp, QwenLoRAFactory(tmp) as factory:
            (Path(tmp) / "adapter_config.json").write_text('{"base_model_name_or_path":"other"}')
            for use in (factory, factory.tokenizer, lambda: factory.config):
                with self.assertRaisesRegex(ValueError, "adapter_config"):
                    use()
            self.assertEqual((factory.base_loads, factory.tokenizer_loads), (0, 0))

    def test_lazy_construction_and_local_directory_validation_without_extras(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with QwenLoRAFactory(root) as factory:
                self.assertEqual((factory.base_loads, factory.tokenizer_loads), (0, 0))
            factory.close()
            for use in (factory, factory.tokenizer, lambda: factory.config, factory.__enter__):
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    use()
            with self.assertRaises(ValueError):
                QwenLoRAFactory(root / "missing")
            for options in (dict(rank=0), dict(rank=True), dict(alpha=1.5), dict(alpha=-1), dict(cache_base=1)):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    QwenLoRAFactory(root, **options)

    @unittest.skipUnless(find_spec("transformers"), "needs forest-p[hf]")
    def test_reject_foreign_or_quantized_base_before_loading_weights(self):
        with TemporaryDirectory() as tmp:
            for config in (dict(model_type="gpt2"),
                           dict(model_type="qwen2", quantization_config={"quant_method": "test"})):
                (Path(tmp) / "config.json").write_text(json.dumps(config), encoding="utf-8")
                with self.subTest(config=config), QwenLoRAFactory(tmp) as factory:
                    with self.assertRaisesRegex(ValueError, "Qwen2"):
                        _ = factory.config
                    self.assertEqual(factory.base_loads, 0)


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "peft", "transformers")), "needs forest-p[lora]")
class QwenFactoryTrainingTests(unittest.TestCase):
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
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=16,
                             tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(546)
            Qwen2ForCausalLM(config).half().save_pretrained(cls.root, safe_serialization=True)
        vocab = ["[PAD]", "[UNK]", "[EOS]", "elm", "ash", "oak"]
        backend = Tokenizer(WordLevel({v: i for i, v in enumerate(vocab)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                eos_token="[EOS]").save_pretrained(cls.root)

    def test_config_tokenizer_and_model_are_copied_with_ties_preserved_within_each_replica(self):
        import torch
        from transformers import AutoTokenizer, Qwen2ForCausalLM

        with torch.random.fork_rng(devices=[]), QwenLoRAFactory(self.root, rank=4, alpha=7) as factory, \
                patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as tokens, \
                patch.object(Qwen2ForCausalLM, "from_pretrained", wraps=Qwen2ForCausalLM.from_pretrained) as weights:
            config = factory.config
            config.hidden_size = 99
            self.assertEqual(factory.config.hidden_size, 32)
            original = factory.tokenizer()
            original.add_tokens(["maple"])
            original.pad_token = "[EOS]"
            other = factory.tokenizer()
            self.assertNotIn("maple", other.get_vocab())
            self.assertEqual(other.pad_token, "[PAD]")
            self.assertEqual(other("elm oak")["input_ids"], [3, 5])
            self.assertEqual((factory.base_loads, factory.tokenizer_loads), (0, 1))
            weights.assert_not_called()
            tokens.assert_called_once()
            self.assertTrue(tokens.call_args.kwargs["local_files_only"])
            self.assertFalse(tokens.call_args.kwargs["trust_remote_code"])
            first, second = factory(), factory()
            weights.assert_called_once()
            self.assertTrue(weights.call_args.kwargs["local_files_only"])
            self.assertTrue(weights.call_args.kwargs["use_safetensors"])
            self.assertEqual(factory.base_loads, 1)
            self.assertEqual(first.peft_config["default"].r, 4)
            self.assertEqual(first.peft_config["default"].lora_alpha, 7)
            for model in (first, second):
                self.assertTrue(model.training)
                self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
                for name, p in model.named_parameters():
                    self.assertEqual((p.dtype, p.device.type), (torch.float32, "cpu"))
                    self.assertEqual(p.requires_grad, ".lora_" in name)
            for left, right in ((first.parameters(), second.parameters()), (first.buffers(), second.buffers())):
                for a, b in zip(left, right, strict=True):
                    if a.numel():
                        self.assertNotEqual(a.data_ptr(), b.data_ptr())
        # Closing the factory drops only its template.
        self.assertEqual(first.get_input_embeddings().weight.shape, (32, 32))

    def test_unfinished_loads_are_not_cached_or_counted(self):
        import torch
        from transformers import AutoTokenizer, Qwen2ForCausalLM

        with torch.random.fork_rng(devices=[]), QwenLoRAFactory(self.root) as factory:
            with patch.object(AutoTokenizer, "from_pretrained", side_effect=OSError("read failed")):
                with self.assertRaisesRegex(OSError, "read failed"):
                    factory.tokenizer()
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                with self.subTest(key=key), patch.object(Qwen2ForCausalLM, "from_pretrained",
                                                         return_value=(None, {key: ["bad"]})):
                    with self.assertRaisesRegex(ValueError, "weights"):
                        factory()
            self.assertEqual((factory.base_loads, factory.tokenizer_loads), (0, 0))
            factory.tokenizer()
            factory()
            self.assertEqual((factory.base_loads, factory.tokenizer_loads), (1, 1))

    def train(self, model_factory, seed, *, fail=False):
        import numpy as np
        import torch
        from examples.train_hf import BATCH_SIZE, batch, optimizer, validate

        trace, initial = [], {}

        def prepare(model):
            initial.update({n: p.detach().clone() for n, p in model.named_parameters()})
            opt = optimizer(model)
            self.assertFalse(opt.state)
            return opt

        def replay(step, start, stop, device):
            trace.append((step, start, stop, random.random(), np.random.random(), torch.rand(()).item()))
            return batch(step, start, stop, device, classifier=False)

        def check(model):
            if fail:
                # Simulate a bad downstream callback after two actual optimizer updates.
                for p in model.parameters():
                    p.fill_(-10)
                model.config.hidden_size = 17
                raise RuntimeError("validation failed")
            return validate(model, classifier=False)

        job = TrainingJob(model_factory, prepare, replay, causal_lm_loss, steps=2, seed=seed,
                          batch_size=BATCH_SIZE, microbatch_size=2, normalization="tokens",
                          frozen_base=True, validate=check)
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            result = job.run(device="cpu")
        finally:
            self.assertEqual(random.getstate(), rng[0])
            np.testing.assert_equal(np.random.get_state(), rng[1])
            self.assertTrue(torch.equal(torch.get_rng_state(), rng[2]))
        self.assertEqual(result.report["optimizer_steps"], 2)
        self.assertEqual(result.report["valid_tokens"], 38)
        self.assertEqual([entry[:3] for entry in trace],
                         [(i, a, b) for i in range(2) for a, b in ((0, 2), (2, 4), (4, 5))])
        changed = {n for n, p in result.model.named_parameters() if not torch.equal(p, initial[n])}
        self.assertTrue(changed)
        self.assertTrue(all(".lora_" in key for key in changed))
        return result, initial, trace

    def assert_matches_fresh(self, actual, expected):
        import torch

        a, first, trace = actual
        b, reference, expected_trace = expected
        self.assertEqual(trace, expected_trace)
        self.assertEqual(a.validation, b.validation)
        self.assertEqual([r["loss"] for r in a.report["history"]], [r["loss"] for r in b.report["history"]])
        self.assertIsNot(a.model, b.model)
        self.assertIsNot(a.optimizer, b.optimizer)
        for x, y in ((first, reference), (a.model.state_dict(), b.model.state_dict()),
                     (a.optimizer.state_dict(), b.optimizer.state_dict())):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_cold_warm_reordered_and_repeated_jobs_match_independent_from_pretrained(self):
        import torch
        from examples.train_hf import make_model

        fresh = partial(make_model, "qwen2", self.root, lora=True)
        with QwenLoRAFactory(self.root) as factory:
            a = self.train(factory, 331)
            saved = deepcopy(a[0].model.state_dict())
            b = self.train(factory, 332)
            repeated = self.train(factory, 331)
            self.assertEqual(factory.base_loads, 1)
            self.assertTrue(any(not torch.equal(a[1][n], b[1][n]) for n in a[1] if ".lora_A." in n))
            torch.testing.assert_close(a[0].model.state_dict(), saved, atol=0, rtol=0)
            self.assert_matches_fresh(b, self.train(fresh, 332))
            self.assert_matches_fresh(a, self.train(fresh, 331))
            self.assert_matches_fresh(repeated, a)

    def test_failing_validation_cannot_modify_next_job_or_its_optimizer(self):
        from examples.train_hf import make_model

        with QwenLoRAFactory(self.root) as factory:
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                self.train(factory, 911, fail=True)
            recovered = self.train(factory, 911)
            self.assertEqual(factory.base_loads, 1)
            self.assert_matches_fresh(recovered, self.train(partial(make_model, "qwen2", self.root, lora=True), 911))
